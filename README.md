# HiveMind

HiveMind is an AI customer-support agent: a fixed workflow of 24 parts, 8 of which use an LLM. It serves a simulated
quick-commerce grocery business and is built on LangGraph, FastAPI, Postgres and free-tier hosted models. LLMs read,
judge and write. Plain code plans the checks, decides what is allowed and makes every money or order change, once,
under an idempotency key.

The business, its data and its faults are made up, and nothing here is meant for real customers.

[![A customer reports missing onions; the map beside the chat shows each part work, and ₹90 is refunded](docs/demo.gif)](docs/demo.mp4)

A real run on the free models. The [full recording](docs/demo.mp4) (70 seconds) also shows a cancellation that a
person approves.

## How it works

```mermaid
flowchart LR
    msg([customer message]) --> read["read<br/>input guard, intake (LLM)"]
    read --> check["check, side by side<br/>order, store, delivery, payment,<br/>photo, history, risk"]
    check --> facts["one fact sheet<br/>(code)"] --> rules["rules and limits<br/>(code)"]
    rules -->|"allowed alone"| act["pay or cancel, once<br/>(code)"] --> reply["reply (LLM),<br/>checked by code"]
    rules -->|"risky"| review["independent reviewer<br/>(LLM)"] --> act
    rules -->|"not allowed alone"| person["a person decides<br/>in the console"] --> reply
    review -->|"doubts it"| person
```

There are 24 parts: 8 use an LLM, 16 are plain code. It handles eight kinds of case: where is my order, item missing or
wrong, quality (with photos), cancellation, refund, failed payment, delivery partner behaviour, and offers and coupons.
A case waiting for a person is saved in Postgres and goes on after a restart. The backend is reached only through an
OpenAPI contract (`backend/openapi.json`), so a real system could take its place.

## Results

98 chats HiveMind had never met (new customers, orders and ways of writing), run once by each of two designs:

| | 8 LLM parts (current design) | 10 LLM parts (earlier design) |
|---|---|---|
| Chats right on every check | **95 of 98** | 94 of 98 |
| Payments right | 74 of 74 | 72 of 74 |
| Tokens per chat | 15,270 | 34,960 |
| 95% of replies within (20 other chats, on the free models) | 10 s | 34 s |

In the 3 wrong chats a photo was misread. In the full suite of 231 chats the current design got 228 right; its scenarios
had been used to fix faults while HiveMind was being built. Both tests ran on a paid model, with another paid model as
the customer; the free models have not run them. Five fixes made since are covered by the automated tests, not by these
chats.
[Every number, and what the tests leave out](docs/evaluation.md).

## Quick start

You need Docker with Compose (5 GB of free disk, 2 GB of memory) and two free API keys:
[Google AI Studio](https://aistudio.google.com/apikey) and [Groq](https://console.groq.com/keys). A third,
[NVIDIA](https://build.nvidia.com), is only for running the evaluation.

```
git clone https://github.com/surajdataknight/hivemind.git
cd hivemind
cp example.env .env                                          # Windows PowerShell: copy example.env .env
docker compose build                                         # the first build downloads about 1 GB
docker compose run --rm --no-deps agents hm-agents new-keys  # paste its three lines over the same names in .env
```

In `.env`, also fill in the API keys and change the four `change-me` passwords (Postgres keeps the first ones it
is given). Then run `docker compose up -d` and open `http://127.0.0.1:18080/`.

1. Sign in as `CUST-00235`, open the map with your `HM_PANEL_KEY` (in a window at least 1000 px wide) and send
   "The onions in order ORD-100945 never came. Please refund me."
2. For a case a person decides, sign in as `CUST-00224` and send "Please cancel my order ORD-102069." Then open
   `/console` and pick a name: the ticket is on top, under "Waiting for you". Choose Approve and "Cancel the order", and
   save. The answer comes back in the chat.

To stop it and keep the data: `docker compose down`. To start over with fresh data: `docker compose down -v`, then
`docker compose up -d` (deletes every chat, case and trace). If Docker says a port is not available, set another one
in `.env`: `HM_WEB_PORT`, `HM_PHOENIX_PORT` or `POSTGRES_PORT`.

## More

- [How it works](docs/architecture.md): both graphs, where the LLMs stop, trust boundaries, retries and crashes, models,
  the simulated backend, and what is in each folder
- [Running it](docs/running.md): daily commands, working on the code, the screens, the tests
- [Evaluation](docs/evaluation.md): how it is tested, every number, the wrong chats

Copyright (c) 2026 surajdataknight. Licensed under the [GNU Affero General Public License v3.0](LICENSE): if you share
a changed version, or run one as a service for others, you must give them its source under the same license.
