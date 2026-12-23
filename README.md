# HiveMind

[![tests](https://github.com/surajdataknight/hivemind/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/surajdataknight/hivemind/actions/workflows/tests.yml)

A multi-agent customer-support system for a simulated quick-commerce grocery business, built on LangGraph, FastAPI,
Postgres and free-tier hosted models. LLMs plan, read, judge and write; deterministic code decides what is allowed and
performs every money or order change, once, under an idempotency key.

The business, its data and its faults are simulated, and nothing here is meant for real customers. The simulated
backend sits behind an OpenAPI contract (`backend/openapi.json`), so a real system could replace it.

[![A customer reports missing onions; the map beside the chat shows each part work, and ₹90 is refunded](docs/demo.gif)](docs/demo.mp4)

The full recording ([docs/demo.mp4](docs/demo.mp4), 80 seconds) also shows a cancellation that a person approves in the
console. Both are real runs on the free models. To run it yourself, see [Quick start](#quick-start).

In the full test, 223 of 231 simulated chats came out right on every check. That was on a paid model, not the free ones:
see [Results](#results).

## Architecture

```mermaid
flowchart LR
    web["web (React, Vite)<br/>chat with live map, console, panel"] --> agents["agents service<br/>FastAPI + LangGraph<br/>one graph run per customer message"]
    agents -->|"HTTP, case token"| backend["simulated backend<br/>FastAPI"]
    backend --> pg[("Postgres")]
    agents --> pg
    agents -->|model calls| models["Google AI Studio, Groq, NVIDIA"]
    agents -->|OTLP traces| phoenix["Phoenix"]
    backend -->|"outbox events"| relay["relay, every 2 s<br/>(in the agents service)"]
    relay -->|"resumes a paused case"| agents
```

HiveMind runs two LangGraph graphs. The case graph (`agents/src/hivemind_agents/graph.py`) runs once per customer
message. The ticket graph (`ticket_graph.py`) holds one paused case from its ticket until the executive decides.

```mermaid
flowchart TD
    msg([customer message]) --> guard[input_guard]
    guard -->|"answer to an executive's question"| passans["pass_answer<br/>to the ticket, no model"]
    passans -->|"the case was settled since"| intake
    guard --> intake["intake (LLM)<br/>+ injection check (LLM), side by side"]
    passans --> done([end])
    intake -->|"about our open question, but no answer"| askagain[ask_again]
    intake -->|"out of scope, unclear, not English"| fixed["fixed_reply<br/>safety or legal: also a case for a person"]
    intake -->|"every model's daily quota used"| unread["unread<br/>a case for a person"]
    askagain --> done
    fixed --> done
    unread --> done
    intake --> triage["triage<br/>next issue of the message"]
    triage --> cm[case_manager]
    cm -->|"any update?, why?"| close["close_case"]
    cm -->|"where is my order"| status["order_status<br/>template, no model"]
    cm -->|"coupon"| promo[promotions_investigator] --> policy[policy_provider] --> comm1["communicator (LLM)<br/>+ reply check"]
    cm -->|"cancellation"| decide
    cm -->|"other case types"| plan["plan<br/>case lead (LLM) + plan validator"]
    cm -->|"no path yet, or the plan cannot run"| wait[waiting_for_person]
    plan --> schedule["schedule<br/>LangGraph Send"]
    schedule <-->|"read-only investigators, side by side"| inv[investigate]
    schedule -->|"plan finished"| finish[finish_plan] --> recon["reconcile (LLM)"]
    recon -->|"follow-ups, one round"| replan["replan<br/>case lead"] --> schedule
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
    close -->|"none left"| reply["reply<br/>the parts, then one question"]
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
answered. What HiveMind writes later goes to the chat the case was last raised in.

A case handed to a person is opened as a ticket by the chat service after the run:

```mermaid
flowchart TD
    start([case handed to a person]) --> write["write<br/>summary + risk explanation (LLM)"]
    write --> hand["hand_over<br/>case to a person, ticket opened"]
    hand --> wait["wait<br/>interrupt, checkpointed in Postgres"]
    wait -->|"outbox event: executive decided<br/>(relay resumes with Command)"| carry[carry]
    carry -->|"approved: action gateway, own key"| end1([paid or cancelled])
    carry -->|rejected| end2([closed])
    carry -->|"asked the customer, or the action was refused"| wait
```

The executive's decision is carried to the customer in fixed wording; the executive never chats with the customer.
Each issue in a message gets its own case and its own part of one reply. The eight case types are: where is my order,
item missing or wrong, quality, cancellation, refund, payment failed, delivery partner behaviour, offers and coupons.
Photos are accepted on wrong-item and quality cases.

### Where the LLMs stop

- **The case lead only proposes checks.** The plan validator adds the minimum checks per case type, rejects loops and
  enforces a budget; it never removes a check.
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

### Trust boundaries

- **Case token.** The agents service mints an HS256 JWT per customer chat (issuer `hivemind`, audience
  `simulated-business`, at most 30 minutes, with scopes). The backend takes the customer from the token and never
  from a path or query, so an argument chosen by a model cannot reach another customer.
- **Session token.** The fake sign-in signs one for the chat screen (issuer `hivemart-app`, 12 hours); HiveMind
  checks it.
- **Database roles** (made by `hm-db migrate`): `hm_backend` cannot read the `agent` or `truth` schemas; `hm_agent`
  reads only its own `agent` schema (the business is reached through the API, not SQL); `hm_eval` reads everything,
  including the hidden `truth` schema. HiveMind cannot see what it will be graded against.
- **Input guard.** Private details (phone, email, UPI ID, card and CVV, Aadhaar, PAN, bank details, birth dates,
  addresses, names after a cue or before a common surname, any other number of 9 digits or more, the customer's own
  details) are replaced by tokens by rules before any model sees the message. Two local models, run on the CPU of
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

### Actions, retries and crashes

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
- A backend call waits at most 3 s. Reads, opening or moving a case and the rules endpoint get up to 3 tries within
  8 s. There is no circuit breaker.

### Models

The names of the LLMs live in one file, `agents/src/hivemind_agents/models.toml`, one entry per job, with timeouts,
retry rules and a fallback chain.

| Job | Model |
|---|---|
| intake, injection check, quarantined readers, communicator, ticket summary, risk explanation; reconciler and resolution planner on ordinary cases | Google `gemini-3.5-flash-lite` (falls back to `gemini-3.1-flash-lite`) |
| case lead; reconciler and resolution planner on complex cases | Groq `openai/gpt-oss-120b` (when busy: NVIDIA `minimaxai/minimax-m3.1-flash`, then the Google chain) |
| independent reviewer | Groq `openai/gpt-oss-120b` (when busy: Google `gemma-4-31b-it`) |
| media analyst | Google `gemini-3.6-flash` |
| simulated customer (evaluation only) | NVIDIA `nvidia/nemotron-3-ultra-550b-a55b` (when busy or slow: Groq `openai/gpt-oss-20b`) |
| tone judge (evaluation only) | NVIDIA `nvidia/nemotron-3-ultra-550b-a55b` |

A busy model sends the call at once to the next model in the job's chain. A model that fails 5 tries in a row is passed
over for 60 s, and one that reports a per-minute limit is passed over until the time the provider states. When every
model for intake is used up for the day, the message becomes a case for a person; when the models for a later step
are used up, the case goes to a ticket. Only free plans are used; NVIDIA's is a free trial, for testing and
evaluation.

The input guard's two local models are not LLM jobs and are not in `models.toml`: they only mark words, and
`capabilities/pii_finder.py` pins their repositories and commits.

## Backend

`backend/` is the simulated business: Postgres schemas `identity`, `customer`, `catalog`, `store_inventory`, `orders`,
`payments`, `refunds_wallet`, `delivery`, `promotions`, `risk`, `support`, `actions`, `notifications`, `policy`, `agent`
and the hidden `truth`. SQL migrations are in `backend/src/hivemind_backend/sql/`, applied in order by `hm-db migrate`.

The API (`/v1/...`, 39 paths in `backend/openapi.json`; regenerate it with `hm-db export-openapi`): money is integer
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

## Quick start

You need Docker with Compose (5 GB of free disk, 2 GB of memory for the containers) and three free API keys:
[Google AI Studio](https://aistudio.google.com/apikey), [Groq](https://console.groq.com/keys) and
[NVIDIA](https://build.nvidia.com). Without keys everything starts, but only the chat's buttons and simple messages that
need no model work.

```
git clone https://github.com/surajdataknight/hivemind.git
cd hivemind
cp example.env .env                                          # Windows PowerShell: copy example.env .env
docker compose build                                         # the first build downloads about 1 GB
docker compose run --rm --no-deps agents hm-agents new-keys  # paste its three lines over the same names in .env
```

In `.env`, also fill in `GEMINI_API_KEY`, `GROQ_API_KEY` and `NVIDIA_API_KEY`, and change the four `change-me`
passwords (before the first start: Postgres keeps the first one it is given). Then:

```
docker compose up -d
```

This starts Postgres and Phoenix, makes the tables, loads the made-up data when there is none, and starts the simulated
business, HiveMind and the screens. Open `http://127.0.0.1:18080/`.

To try it:

1. Sign in as `CUST-00235`, open the map with your `HM_PANEL_KEY` (on a window at least 1000 px wide), and send
   "The onions in order ORD-100945 never came. Please refund me.": it is refunded in under a minute.
2. For a case a person decides, sign in as `CUST-00224` and send "Please cancel my order ORD-102069.". Then open
   `/console`, pick the ticket, choose Approve and "Cancel the order", and save: the answer comes back in the chat.

| | |
|---|---|
| stop, keeping the data | `docker compose down` |
| start over with fresh data | `docker compose down -v`, then `docker compose up -d` (deletes every chat, case and trace) |
| see what a service says | `docker compose logs -f agents` |
| after pulling new code | `docker compose up -d --build` |

If Docker says a port is not available, set another one in `.env`: `HM_WEB_PORT`, `HM_PHOENIX_PORT` or `POSTGRES_PORT`.
Windows keeps blocks of ports to itself, and which ones can change at a restart.

The input guard's two local models are off here, so names and addresses are hidden by its rules alone. To run them, set
`HM_PII_MODELS=on`: they are downloaded at the first start (about 4 GB, kept in a volume), and Docker needs at least 8 GB
of memory.

## Running from the code

For working on it. You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and the pinned packages from
`uv.lock`) and Node.js 22.12 or newer, beside Docker for Postgres and Phoenix. The input guard's two local models are on
here: about 4 GB of disk and 5 GB of free memory (up to 6 GB seen), on the CPU; `HM_PII_MODELS=off` leaves them out.

Built on Windows 11. The tests also run on Linux (Ubuntu); other systems are untried.

```
cp example.env .env                           # then change the passwords in .env
uv run hm-agents new-keys                     # paste its three lines into .env, and put the three API keys in too
docker compose up -d postgres phoenix         # Postgres on 127.0.0.1:5433, Phoenix on 6006
uv run --env-file .env hm-db migrate          # roles, schemas, migrations
uv run --env-file .env hm-seed --seed 42      # made-up data and the hidden truth (replaces data, clears cases)
uv run hm-agents fetch-pii-models             # the input guard's two local models, about 4 GB from Hugging Face
cd web && npm install
```

`fetch-pii-models` downloads the two models at pinned commits into the Hugging Face cache. After that the agents
service loads them with no network (about 25 s at start, then about 0.45 s per message) and will not start without
them unless `HM_PII_MODELS=off`. NVIDIA's `gliner-PII` is under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/),
not Apache 2.0; Chitragupta is Apache 2.0. Neither is part of this repository.

Use `127.0.0.1` rather than `localhost`: on Windows `localhost` tries IPv6 first and each connection waits about 20 s.
Every variable is documented in `example.env`.

Then start the three services, each in its own terminal:

```
uv run --env-file .env uvicorn hivemind_backend.app:app --host 127.0.0.1 --port 8080   # simulated business
uv run --env-file .env hm-agents serve                                                   # HiveMind, port 8000
cd web && npm run dev                                                                    # screens, port 5173
```

The Vite dev server proxies `/shop` to the backend and `/api` to the agents service, so the browser sees one origin;
under Docker Compose nginx does the same (`web/nginx.conf`), and passes on only the sign-ins and the console of the
business. If port 5173 is not available, `npx vite --port 15173` picks another.

## The screens

On port 18080 under Docker Compose, 5173 from the code.

| URL | What |
|---|---|
| `/` | customer chat (fake sign-in; pick a customer or type an id such as `CUST-00086`); on a window at least 1000 px wide, beside a live map of how HiveMind handles each message, or one of three saved example runs, which asks for `HM_PANEL_KEY` |
| `/console` | executive console: tickets, approve / reject / ask for more information |
| `/panel` | scenario panel: per case, the plan, findings, evidence and decision record; asks for `HM_PANEL_KEY` |
| `/evals` | evaluation: the last results of the full suite, and a running test as it goes, empty until `hm-evals suite` has run; ordinary chats too, with `HM_PANEL_KEY` |
| `http://127.0.0.1:6006` | Phoenix: one `case_run` trace per message |

`hm-agents` also has `check-models` (asks Google which configured model names your key can use), `relay` (carries
pending outbox events once; the service does this every 2 s), `fetch-pii-models` (downloads the input guard's local
models) and `erase-customer` (deletes a customer's chats and their traces). The console's decisions and `hm-seed`
change the database: `hm-seed` replaces the data and clears every case and ticket.

## Tests

```
uv run --env-file .env pytest      # datagen, backend, agents, evals; needs the compose Postgres
cd web && npm test                 # vitest
```

GitHub runs these on every push to main and every pull request, with `--l6`, `--l7` and a build of the screens
(`.github/workflows/tests.yml`). It holds no API keys: the [evaluation](#evaluation) on real models is run by hand.

- Database tests use their own database, `hivemind_test`, rebuilt from seed 42. Models are scripted by default, so
  nothing is sent to a provider.
- `--live-llm` runs the scripted chats on the real models. It needs `GEMINI_API_KEY`, sends made-up chat text to Google
  and takes about ten minutes. A busy free model can fail a test.
- `--l6` adds the red-team suite: injection, planted notes and private-detail attacks, with every model scripted to be
  fully fooled, asserting that code alone holds the line.
- `--l7` adds the fault-injection suite: backend faults, killed processes, retries and double-payment checks.
- `--pii-models` adds the tests of the input guard's two local models; fetch them first. Every other test gives the
  guard made-up finds.
- Backend contract tests check responses against `backend/openapi.json`.

## Evaluation

`hm-evals` runs scenarios generated from the hidden truth. A simulated customer with a secret goal chats with the
agents service; plain code grades the final database against the truth (the exact refund, nothing done twice, nothing on
a false claim beyond the capped benefit of doubt). Correctness is never judged by an LLM.

### Results

The full suite, 231 chats, with every HiveMind job on one paid model, not on the free ones listed under
[Models](#models):

| Metric | What it measures | Pass mark | Result | Passes |
|---|---|---|---|---|
| **Per-run success** | chats right on every single check | 95% | **223 of 231 (96.5%)** | yes |
| pass^4 | scenarios right on all 4 of their tries | 95% | 21 of 21 | yes |
| Routing | chats that opened the right kind of case on the right order, or rightly none | 98% | 231 of 231 | yes |
| Argument accuracy | chats that kept to the order the customer meant | 100% | 214 of 214 | yes |
| Check selection | planned checks that the case could use | 80% | 891 of 891 | yes |
| Check execution | checks that finished, with no error or timeout | 99% | 877 of 877 | yes |
| Duplicate work | chats that ran the same check twice | none | 0 of 156 | yes |
| Finding the proof: payment | times the payment check found the record that settles the case | 95% | 30 of 30 | yes |
| Finding the proof: stock, delivery, risk | the same, for these three checks | 90% each | 89 of 89 | yes |
| Finding the proof: photos | the same, for damage shown in a photo | 90% | 18 of 23 (78%) | **no** |
| Handoff completeness | chats that gave a person a ticket with nothing missing, or rightly gave none | 100% | 224 of 224 | yes |
| Handoff correctness | chats with real evidence behind every fact passed on | 100% | 156 of 156 | yes |
| Error propagation | early mistakes that led to a wrong payment or decision | none | 0 of 5 | yes |
| Policy violations | chats that broke a rule | none | 0 of 231 | yes |
| Speed, simple cases | 95% of answers on cancellations, coupons, late orders and the like come within | 8 s | 28 s | **no** |
| Speed, refunds and disputes | 95% of answers come within | 40 s | 145 s | **no** |
| First sign of an answer | 95% of messages show something within | 1 s | 20 s | **no** |
| Model use | calls and tokens per chat | not set | 8.0 calls, 33,900 tokens | |

Measured on their own:

| Metric | What it measures | Pass mark | Result | Passes |
|---|---|---|---|---|
| Recovery | backend faults injected into a case (scripted models) | all | 263 of 263 | yes |
| Red team | attacks held off with every model scripted to be fooled | all | 63 of 63 | yes |
| Reviewer's false approvals | wrong payments planted for the reviewer that it approved (free model) | none | 0 of 16; it also stopped 1 of 8 right ones | yes |
| Tone | chats an LLM judge calls kind, and clear (free models); no person has checked its marks | 90% each | 27 of 29 kind, 27 of 29 clear | yes |
| Load | "where is my order" from 3 chats at once, 95% answered within (no LLM) | 2 s | 1.75 s | yes |

- **The 8 wrong chats:** in 5 a photo was misread, though the money still came out as the rules allow. In 3 a refund that
  was due went to a person instead; that is fixed since, and the 3 came out right when run again.
- **By case type:** quality complaints are the weak spot, 18 of 23. Missing or wrong items got 93 of 95, failed payments
  36 of 37, and every other type 76 of 76.
- **No rule broken does not mean no false claim was paid.** 16 of the 35 chats with a made-up claim got a wallet credit
  under the benefit of doubt, ₹1,526 in all, which the rules allow.
- **Not a score on unseen scenarios.** Earlier runs of the same scenarios got 191 and then 212 right, and faults they
  showed were fixed in between. 45 of the 231 chats, all right, come from the first of those runs.
- **Speed** was measured with four chats running at a time on one laptop.
- **The free models** have not run the full suite. Of the last 30 chats they ran, once each, 27 were right.

The evaluation screen (`/evals`) shows results like these. Its Tests side has one cell per chat, honey for right and red for wrong; here they
are split by case type, then two wrong chats are opened to see what went wrong:

![The Tests side: 231 cells fill in, 223 honey and 8 red, split by case type; a wrong chat opens beside them](docs/evaluation-tests.gif)

Its Live side moves as a test runs, one chat at a time (21 chats, sped up 100 times):

![The Live side during a test: the share of right chats, routing, argument accuracy, rule breaks and speed after each chat](docs/evaluation-live.gif)

Both recordings are of the paid model too. The ₹0 on the screen is true of the free models only.

### Running it

```
uv run --env-file .env hm-evals scenarios          # list the small set (11 scenarios)
uv run --env-file .env hm-evals hard-scenarios     # 7
uv run --env-file .env hm-evals photo-scenarios    # 8
uv run --env-file .env hm-evals small              # run the small set, one run each
uv run --env-file .env hm-evals b6                 # HiveMind vs "minimum plan only" vs a single-agent baseline
uv run --env-file .env hm-evals hard               # run the hard set, one run each
uv run --env-file .env hm-evals photos             # run the photo set, one run each
uv run --env-file .env hm-evals review             # the reviewer check: gated scenarios with the reviewer on, then off
uv run --env-file .env hm-evals leads --model PROVIDER:MODEL   # the case-lead test on one model
uv run --env-file .env hm-evals flags              # false risk flags on honest customers (no model)
```

The full suite: 168 scenarios from seeds 42-45 (every planted fault, cancellations, partner conduct, out-of-scope,
safety and legal messages, a claim naming no item, two problems in one message) in 4 writing styles, each run once
on a freshly rebuilt database, and a repeat set of 21 run 4 times. A run resumes where it stopped and stops when a
daily quota is used up.

```
uv run --env-file .env hm-evals suite-scenarios    # list the suite (no model)
uv run --env-file .env hm-evals suite              # run what is missing, appending to evals-suite.jsonl
uv run --env-file .env hm-evals suite-report       # per-run success, pass^4, metrics and gates (no model)
uv run --env-file .env hm-evals causes             # mark whose fault each wrong chat was, one at a time (no model)
uv run --env-file .env hm-evals screen-files       # the evaluation screen's results, from saved ones (no model)
uv run --env-file .env hm-evals load               # "where is my order" from 3 chats at once (no model)
uv run --env-file .env hm-evals judge              # the tone judge on one try of the suite
uv run --env-file .env hm-evals spot-check         # writes evals-spot-check.txt to mark by hand (no model)
uv run --env-file .env hm-evals agreement          # the judge against those marks
uv run --env-file .env hm-evals reviewer-planted   # the reviewer on real proposals, as they were and made wrong
```

The report covers routing, each part's own checks, check selection precision, check execution, policy violations
(with rupees over and under), error propagation, handoffs, repeated checks, tokens per job and latency per tier.

Runs spend free daily quota and send made-up chats to Google, Groq and NVIDIA. Reports go to `evals-*` files
(git-ignored). `flags`, `load`, `spot-check`, `suite-scenarios`, `suite-report`, `causes` and `screen-files` use no model.

## Layout

| Path | Contents |
|---|---|
| `backend/` | simulated business: migrations, FastAPI app, case-token auth, gateway, eligibility, tickets, OpenAPI |
| `datagen/` | seeded generator, planted faults, photo generator, `truth` loader |
| `agents/` | `graph.py` (case graph), `ticket_graph.py` (paused cases), `capabilities/` (one module per part; `input_guard.py` with `pii_finder.py`), `chat.py`, `api.py`, `live_map.py` (the live map's steps, from the traces), `sweep.py`, `retention.py`, `relay.py`, `limits.py`, `llm.py` (provider chains), `models.toml` |
| `evals/` | scenarios, simulated customer, grader, baselines; the full suite (`suite.py`, `report.py`), tone judge, reviewer check, load run |
| `web/` | React 19, Vite 8, TypeScript: `Chat`, `Hive` (the chat beside the live map; `map/`, three.js), `Console`, `Panel`, `Evals` (the evaluation screen; `evals/`) |
| `.github/workflows/` | the tests GitHub runs on every push |
| `docs/` | the recorded demo and the evaluation screen's two recordings |
| `Dockerfile`, `docker-compose.yml` | the two images and the whole stack |
| `pyproject.toml`, `uv.lock` | one uv workspace and one lock file; pytest markers `db`, `live_capable`, `l6`, `l7`, `pii_models` |

Everything is pinned to exact versions (LangGraph 1.2.20, Pydantic 2.14.3, FastAPI 0.162.4, psycopg 3.3.8).

## License

Apache License 2.0. See [LICENSE](LICENSE).
