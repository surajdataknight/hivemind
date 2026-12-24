# Running HiveMind

The [README](../README.md#quick-start) starts everything with Docker. This page is the rest: day-to-day
commands, working on the code, the screens and the tests.

## With Docker

| | |
|---|---|
| stop, keeping the data | `docker compose down` |
| start over with fresh data | `docker compose down -v`, then `docker compose up -d` (deletes every chat, case and trace) |
| see what a service says | `docker compose logs -f agents` |
| after pulling new code | `docker compose up -d --build` |

Without API keys everything starts, but only the chat's buttons and simple messages that need no model work.

Without API keys everything starts, but only the chat's buttons and simple messages that need no model work.

Without API keys everything starts, but only the chat's buttons and simple messages that need no model work.

If Docker says a port is not available, set another one in `.env`: `HM_WEB_PORT`, `HM_PHOENIX_PORT` or `POSTGRES_PORT`.
Windows keeps blocks of ports to itself, and which ones can change at a restart.

The input guard's two local models are off here, so names and addresses are hidden by its rules alone. To run them, set
`HM_PII_MODELS=on`: they are downloaded at the first start (about 4 GB, kept in a volume), and Docker needs at least 8 GB
of memory.

## From the code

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
Chitragupta under Apache 2.0. Neither is part of this repository.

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
uv run ruff check                  # linter
uv run mypy                        # type checker
cd web && npm test                 # vitest
```

GitHub runs these on every push to main and every pull request, with `--l6`, `--l7` and a build of the screens
(`.github/workflows/tests.yml`). It holds no API keys: the [evaluation](evaluation.md) on real models
is run by hand.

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
