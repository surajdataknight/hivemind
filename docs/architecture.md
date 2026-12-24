# How HiveMind works

```mermaid
flowchart LR
    web["web (React, Vite)<br/>chat with live map,<br/>console, panel, evaluation"] --> agents["agents service<br/>FastAPI + LangGraph<br/>one graph run per customer message"]
    agents -->|model calls| models["Google AI Studio, Groq"]
    agents -->|OTLP traces| phoenix["Phoenix"]
    agents -->|"HTTP, case token"| backend["simulated backend<br/>FastAPI"]
    web -->|"sign-in, tickets"| backend
    agents --> pg[("Postgres")]
    backend --> pg
    backend -->|"outbox events"| relay["relay, every 2 s<br/>(in the agents service)"]
    relay -->|"resumes a paused case"| agents
```

HiveMind has 24 parts: 8 ask an LLM (input guard, intake, the store, delivery and photo checks, the reviewer, the
ticket and the reply), 16 are plain code. It runs two LangGraph graphs. The case graph runs once per customer message:
`agents/src/hivemind_agents/graph.py` is its picture, and `nodes/` holds its steps. The ticket graph
(`ticket_graph.py`) holds one paused case from its ticket until the executive decides.

```mermaid
flowchart TD
    msg([customer message]) --> guard[input_guard]
    guard --> intake["intake (LLM)<br/>+ injection check (LLM), side by side"]
    intake -->|"an executive's question is open"| passans["pass_answer<br/>the words go to their ticket"]
    passans -->|"the case was settled since"| intake
    passans -->|"something else to work"| triage
    passans --> done([end])
    intake -->|"about our open question, but no answer"| askagain[ask_again]
    intake -->|"out of scope, unclear, not English"| fixed["fixed_reply<br/>safety or legal: also a case for a person"]
    intake -->|"every model's daily quota used"| unread["unread<br/>a case for a person"]
    askagain --> done
    fixed --> done
    unread --> done
    intake --> triage["triage<br/>next issue of the message"]
    triage --> cm[case_manager]
    triage -->|"only a question to ask"| reply["reply<br/>the parts, then one question"]
    cm -->|"any update?, why?"| close["close_case"]
    cm -->|"where is my order"| status["order_status<br/>template, no model"]
    cm -->|"coupon"| promo[promotions_investigator] --> policy[policy_provider] --> comm1["communicator (LLM)<br/>+ reply check"]
    cm -->|"cancellation"| decide
    cm -->|"other case types"| plan["plan<br/>the checks of the case type"]
    cm -->|"delivery partner behaviour"| wait[waiting_for_person]
    plan -->|"a check cannot run"| wait
    plan --> schedule["schedule<br/>LangGraph Send"]
    schedule <-->|"read-only investigators, side by side"| inv[investigate]
    schedule -->|"every check decided"| recon["reconcile<br/>one fact sheet"]
    recon --> decide["decide<br/>eligibility rules, approval router,<br/>resolution planner"]
    decide -->|"allowed alone"| act["act<br/>action gateway, then<br/>communicator (LLM) + reply check"]
    decide -->|"gated"| review["review<br/>independent reviewer (LLM)"]
    decide -->|"needs a person"| toperson[to_person]
    decide -->|"nothing owed, or already done"| explain[explain]
    review -->|"agrees"| act
    review -->|"asks for a person"| toperson
    status --> close
    comm1 --> close
    act --> close
    toperson --> close
    explain --> close
    wait --> close
    close -->|"another issue"| triage
    close -->|"none left"| reply
    reply --> done
```

HiveMind keeps what each chat is about with its stored reply (`conversation.py`): at most five problems, each with its
order, items and case, how it stands and what the customer was told. Code writes it; the intake model is shown it and
answers with a problem's label, which code turns into the order and the case. So "why?", "any update?" or "leave it"
goes to the right case without the customer naming the order again. It says what a message is about and allows nothing:
every refund and cancel goes through the same checks, rules and limits.

An order is cancelled, a problem dropped, every item claimed or money sent to the wallet only when the customer's own
words say so; a message read as a cancellation without such words gets "Do you want me to cancel it?" first. One
question is asked at a time, and none is lost: an executive's question comes before HiveMind's own, which is asked
again after the answer, and it follows the customer into a new chat, since the ticket cannot be decided until it is
answered. A message sent while it is open is read for whether it answers the executive and for what else it says: a
safety or legal message becomes a case of its own at once, another request is worked and the question is asked again.
In doubt, or when no model answers, the message goes to the executive as the answer. What HiveMind writes later goes
to the chat the case was last raised in.

A case handed to a person is opened as a ticket by the chat service after the run:

```mermaid
flowchart TD
    start([case handed to a person]) --> write["write<br/>summary + risk explanation, by code"]
    write --> hand["hand_over<br/>case to a person, ticket opened"]
    hand --> wait["wait<br/>interrupt, checkpointed in Postgres"]
    wait -->|"outbox event: executive decided<br/>(relay resumes with Command)"| carry[carry]
    carry -->|"approved: action gateway, own key"| end1([paid or cancelled])
    carry -->|rejected| end2([closed])
    carry -->|"asked the customer, or the action was refused"| wait
```

The customer has the reply before a model puts the open ticket's summary and risk explanation in better words, so
nobody waits for it. The executive's decision is carried to the customer in fixed wording, which for a rejection names
what the customer asked for; the executive never chats with the customer. Each issue in a message gets its own case
and its own part of one reply. The eight case types are: where is my order, item missing or wrong, quality,
cancellation, refund, payment failed, delivery partner behaviour, offers and coupons. Photos are accepted on
wrong-item and quality cases.

## Where the LLMs stop

- **No model plans, and none weighs the evidence.** Each case type has a fixed list of checks, and code puts their
  findings together. In the earlier design, with 10 LLM agents, an LLM planner and an LLM reconciler did these two jobs.
  Over 162 saved cases the planner added one check in 159, always one that changed nothing, and the reconciler agreed
  with the code beside it on 130 of 131 items. The two used 53% of all tokens, so both were taken out.
- **Rules decide, models read.** Eligibility, approval limits, benefit of doubt (low risk, few past claims, caps per
  claim and per day, wallet only) and the who-wins order for conflicting records are plain code. Risk and fraud are
  rules plus signals shared across accounts (device, address, UPI ID); there is no trained model, and a high score
  goes to a person.
- **Free text is quarantined.** Delivery-partner and dark-store notes are read by a tool-less LLM that can only emit
  a label from a fixed list. A note labelled as giving instructions sends the case to a person.
- **The media analyst answers from a fixed list** (product visible, matches the order, damage visible, same photo as
  an earlier claim); "can't tell" never counts against the customer.
- **Replies the communicator writes are checked sentence by sentence** before they are shown: amounts, numbers and
  dates must be ones the facts hold; no promises beyond the facts, no internal ids or names, no private details, no
  copy of its prompt. A failed reply is retried once, then replaced by a template. The communicator writes only the
  coupon answers and the refund or wallet-credit answers; every other reply is a template.

## Trust boundaries

- **Case token.** The agents service mints an HS256 JWT per customer chat (issuer `hivemind`, audience
  `simulated-business`, at most 30 minutes, with scopes). The backend takes the customer from the token and never
  from a path or query, so an argument chosen by a model cannot reach another customer.
- **Session token.** The fake sign-in signs one for the chat screen (issuer `hivemart-app`, 12 hours); HiveMind
  checks it.
- **Database roles** (made by `hm-db migrate`): `hm_backend` cannot read the `agent` or `truth` schemas; `hm_agent`
  reads only its own `agent` schema (the business is reached through the API, not SQL); `hm_eval` reads everything,
  including the hidden `truth` schema. HiveMind cannot see what it will be graded against.
- **Input guard.** Private details (phone, email, UPI ID, also one typed with spaces, card and CVV, Aadhaar, PAN,
  bank details, birth dates, addresses, names after a cue or before a common surname, any other number of 9 digits or
  more, the customer's own details) are replaced by tokens by rules before any model sees the message. Two local models, run on the CPU of
  the machine the agents service runs on, find names and addresses the rules miss: NVIDIA
  [`gliner-PII`](https://huggingface.co/nvidia/gliner-PII) and
  [`LatentAILabs/chitragupta-pii-indic`](https://huggingface.co/LatentAILabs/chitragupta-pii-indic) (addresses
  only). What either the rules or the models find is hidden, except a find made only of words from the items and
  coupon codes of the customer's recent orders. Some names still get through. A model check beside intake flags
  messages that try to give the system orders; a flag sends the case to a person and the reply uses a template.
- **Limits.** Messages sent through the chat service's web API are limited over all customers: 3 running at once and
  300 model calls a day (`HM_RUNNING_AT_ONCE`, `HM_MODEL_CALLS_A_DAY`). Over a limit the message is refused with a 429
  before any work. There is no per-customer limit, since the sign-in is fake.
- **Retention.** A chat (its transcript, the token vault, its cases' checkpoints and its Phoenix traces) is deleted 90
  days after its last message, unless one of its cases is still running, waiting for an executive, or has an action
  the backend has not confirmed. Cases, findings and decision records are kept; they hold tokens, and once the vault
  is gone no token can be resolved. `hm-agents erase-customer <customer_id>` deletes a customer's chats at once, or
  nothing while one of their cases is still being worked. Phoenix deletes traces older than 90 days
  (`PHOENIX_DEFAULT_RETENTION_POLICY_DAYS`, read only when its volume is created).

## Actions, retries and crashes

- Every write goes through the action gateway. Keys are `<case>:remedy:<n>`, `<case>:cancel`, `<case>:outcome:<n>`
  and, for an executive's approval, `<case>:approval:<id>`; a key reused for a different request is refused. In one
  database transaction the backend writes the money (a refund, or a wallet credit with its ledger entries) and the
  outbox event.
- The relay carries outbox events ("executive decided", "refund settled") back to the case. There is no message broker.
- Paused cases (waiting for an executive) are the ticket graph's `interrupt`, checkpointed in Postgres
  (`langgraph-checkpoint-postgres`) and resumed with `Command` when the relay carries the decision.
- A sweep runs at start-up and every 30 s. It carries a paused case on from its last save, and runs a message that was
  cut off part-way again from the start, once, after the dead run's lease (2 minutes). A case cut off while paying
  pays again under the same key, so nothing is paid twice. Actions the backend did not confirm are sent again under
  the same key for up to a day. Once an hour it deletes the chats past their retention.
- An executive's decision that could not be carried out because the backend was down is carried out again by the same
  sweep, for a week; what was already done is not done or told twice. An approved payment that gets no answer for a day
  goes back to the executive.
- A backend call waits at most 3 s. Reads, opening or moving a case and the rules endpoint get up to 3 tries within
  8 s. There is no circuit breaker.

## Models

The names of the LLMs live in one file, `agents/src/hivemind_agents/models.toml`, one entry per job, with timeouts,
retry rules and a fallback chain.

| Job | Model |
|---|---|
| intake, injection check, quarantined readers, communicator, ticket summary, risk explanation | Google `gemini-3.5-flash-lite` (when busy or slow: `gemini-3.1-flash-lite`) |
| independent reviewer | Groq `openai/gpt-oss-120b` (when busy: Google `gemma-4-31b-it`) |
| media analyst | Google `gemini-3.6-flash` |
| simulated customer (evaluation only) | NVIDIA `nvidia/nemotron-3-ultra-550b-a55b` (when busy or slow: Groq `openai/gpt-oss-20b`) |
| tone judge (evaluation only) | NVIDIA `nvidia/nemotron-3-ultra-550b-a55b` |
| the single agent HiveMind is compared with (evaluation only) | Groq `openai/gpt-oss-120b` |

A busy model sends the call at once to the next model in the job's chain. When the quick Google model has not answered
after 2 or 3 seconds, the next one is asked beside it and the first good answer counts. A model that fails 5 tries in a
row is passed over for 60 s, and one that reports a per-minute limit is passed over until the time the provider states.
When every model for intake is used up for the day, the message becomes a case for a person. A later step goes on
without its model: a reply is a template, a ticket keeps the words code wrote, and a payment that needs the reviewer
goes to a person. Only free plans are used; NVIDIA's is a free trial, for testing and evaluation.

The input guard's two local models are not LLM jobs and are not in `models.toml`: they only mark words, and
`capabilities/pii_finder.py` pins their repositories and commits.

## Backend

`backend/` is the simulated business: Postgres schemas `identity`, `customer`, `catalog`, `store_inventory`, `orders`,
`payments`, `refunds_wallet`, `delivery`, `promotions`, `risk`, `support`, `actions`, `notifications`, `policy`, `agent`
and the hidden `truth`. SQL migrations are in `backend/src/hivemind_backend/sql/`, applied in order by `hm-db migrate`.

The API (`/v1/...`, 40 paths in `backend/openapi.json`; regenerate it with `hm-db export-openapi`): money is integer
paise, times are RFC 3339 UTC, errors are RFC 9457 problem details, and every read carries an `evidence_id` that
findings cite. It has read endpoints for orders, scans, delivery trips, proof of delivery, partner notes, payments,
refunds, support profile, risk signals, offers and policy sections; write endpoints for cases, attachments,
eligibility, refunds, wallet credits, cancellations, outcomes and tickets; the console's ticket endpoints; and
`/v1/events`, the outbox feed. `PUT/GET/DELETE /_faults` injects failures for the fault-injection tests and is off
unless `HM_FAULTS=on`.

`datagen/` builds the data from a seed. Seed 42 gives 300 customers, 2,074 orders and 101 planted faults: missing and
wrong items, damaged items (with generated photos), delays, duplicate captures, failed debits never reversed,
misapplied coupons, conflicting records, fraud rings and injected partner notes. Each fault has a record in `truth`
saying what really happened. The same seed gives the same data; `hm-seed --dry-run` prints its SHA-256.

## Layout

| Path | Contents |
|---|---|
| `backend/` | simulated business: migrations, FastAPI app, case-token auth, gateway, eligibility, tickets, OpenAPI |
| `datagen/` | seeded generator, planted faults, photo generator, `truth` loader |
| `agents/` | `graph.py` and `nodes/` (case graph), `ticket_graph.py` (paused cases), `capabilities/` (one module per part; `input_guard.py` with `pii_finder.py`), `chat.py`, `api.py`, `live_map.py` (the live map's steps, from the traces), `sweep.py`, `retention.py`, `relay.py`, `limits.py`, `llm.py` (provider chains), `models.toml` |
| `evals/` | scenarios, simulated customer, grader, baselines; the full suite (`suite.py`, `report.py`), the unseen set (`unseen.py`), tone judge, reviewer check, load run |
| `web/` | React 19, Vite 8, TypeScript: `SignIn`, `Chat`, `Hive` (the chat beside the live map; `map/`, three.js), `Console`, `Panel`, `Evals` (the evaluation screen; `evals/`) |
| `.github/workflows/` | the tests GitHub runs on every push |
| `docs/` | these pages, the recorded demo and two recordings of the evaluation screen |
| `Dockerfile`, `docker-compose.yml` | the two images and the whole stack |
| `pyproject.toml`, `uv.lock` | one uv workspace and one lock file; pytest markers `db`, `live_capable`, `l6`, `l7`, `pii_models` |

Everything is pinned to exact versions (LangGraph 1.2.20, Pydantic 2.14.3, FastAPI 0.162.4, psycopg 3.3.8).
