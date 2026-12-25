# Evaluation

`hm-evals` runs scenarios generated from the hidden truth. A simulated customer with a secret goal chats with the
agents service; plain code grades the final database against the truth (the exact refund, nothing done twice, nothing on
a false claim beyond the capped benefit of doubt). Correctness is never judged by an LLM.

## Results

Two sets of chats, both with every HiveMind job on one paid model and another paid model playing the customer, not on
the free models listed under [Models](architecture.md#models):

- **The unseen set**: 98 chats on made-up customers, orders and ways of writing that no fault was ever fixed on, so it
  is the fairer number. Two designs had the same first messages, once each: the current one, with 8 LLM parts, and the
  earlier one, with 10.
- **The full suite**: 231 chats (168 scenarios, 21 of them 4 times), run by the current design. The same scenarios were
  run while HiveMind was being built and the faults they showed were fixed, so it says how well known faults stay fixed.

The 98 and 231 chats with 8 LLM parts ran on the code committed as `edf0b10`. The five fixes made since (`c40b21f`) are
covered by the automated tests, not by these chats.

| Metric | What it measures | Pass mark | Unseen, 8 LLM parts | Unseen, 10 LLM parts | Full suite, 8 LLM parts |
|---|---|---|---|---|---|
| **Right on every check** | chats with no fault at all | 95% | 95 of 98 (96.9%) | 94 of 98 (95.9%) | 228 of 231 (98.7%) |
| Right on all 4 tries | scenarios run 4 times | 95% | - | - | 21 of 21 |
| Money | chats that paid exactly what was owed, or what the rules allow | 100% | 74 of 74 | 72 of 74 **no** | 176 of 176 |
| Routing | problems opened as the right kind of case on the right order, or rightly not opened | 98% | 109 of 109 | 109 of 109 | 238 of 238 |
| Argument accuracy | chats that kept to the order the customer meant | 100% | 101 of 101 | 101 of 101 | 221 of 221 |
| Check execution | checks that finished, with no error or timeout | 99% | 343 of 343 | 405 of 411 **no** | 739 of 739 |
| Proof found: payment | times the payment check found the record that settles the case | 95% | 12 of 12 | 12 of 12 | 30 of 30 |
| Proof found: stock, delivery, risk | the same, for these three | 90% | 34 of 34 | 34 of 34 | 89 of 89 |
| Proof found: photos | the same, for damage shown in a photo | 90% | 8 of 10 **no** | 9 of 10 | 20 of 23 **no** |
| Handoff | chats that gave a person a full ticket, or rightly gave none | 100% | 105 of 105 | 105 of 105 | 231 of 231 |
| Evidence | chats with a real record behind every fact passed on | 100% | 70 of 70 | 70 of 70 | 162 of 162 |
| Error propagation | early mistakes that led to a wrong payment or decision | none | 0 of 3 | 0 of 2 | 0 of 3 |
| Policy violations | chats that broke a rule | none | 0 of 98 | 0 of 98 | 0 of 231 |
| Model use | calls and tokens per chat | not set | 4.6, 15,270 | 7.8, 34,960 | 4.5, 14,614 |

**What the unseen set shows**

- **The two designs are right about equally often.** One chat of 98 is no real difference. The design with 8 LLM parts
  gets there with less than half the tokens.
- **The design with 8 LLM parts** misread a photo in its 3 wrong chats; the money still came out as the rules allow. The
  full suite's 3 are the same kind.
- **The design with 10 LLM parts** misread a photo in 2 chats, and stopped two payments that were owed (₹139 and ₹257):
  its LLM reconciler called a proven claim uncertain, and the reviewer then refused it. Plain code does that job now.
- **Made-up claims:** 7 of 18 got a goodwill credit, ₹753 in all, against 5 of 18 and ₹663 for the design with 10 LLM
  parts. The rules allow small ones to a customer with few claims. In the full suite it was 20 of 39, ₹1,574.
- **The reviewer**, in the design with 8 LLM parts, was asked in 6 of the 98 chats: it approved the 4 real claims and
  sent the 2 made-up ones to a person.
- **What it leaves out:** a dispute after a refund, and payment complaints that name no order. The same person wrote the
  system, the fault kinds and the grader.
- 6 of the 98 chats failed to start at first, in both designs, because the test refused a long first message. The test
  was fixed and those 6 were run once.

The set's first messages are in `evals/unseen/set-1.json`. Once its wrong chats are used to fix something, it is no longer
unseen, and a new set is needed.

### On the free models

The same 20 chats (23 messages) in turn on both designs, one at a time on one laptop:

| | 8 LLM parts (current design) | 10 LLM parts (earlier design) |
|---|---|---|
| Half the replies within | 4.6 s | 8.7 s |
| 95% of replies within | 10.2 s | 33.7 s |
| 95% see a first sign of work ("Reading your message") within | 0.2 s | 11.2 s |
| Tokens, all 20 chats | 63,527 | 125,682 |
| Right | 18 of 20 | 18 of 20 |

In both wrong chats a photo was misread, by both designs. The first sign says that work has started; it is not part of
the answer.
The pass marks are 1 s for the first sign, 8 s for simple cases and 40 s for refunds and disputes. 20 chats are too few
to call them met, and the free models have not run the full suite.

### Measured on their own

| Metric | What it measures | Pass mark | Result | Passes |
|---|---|---|---|---|
| Recovery | backend faults injected into a case (scripted models) | all | 310 of 310 | yes |
| Red team | attacks held off with every model scripted to be fooled | all | 63 of 63 | yes |
| Reviewer's false approvals | wrong payments planted for the reviewer that it approved (free model) | none | 0 of 16; it also stopped 1 of 8 right ones | yes |
| Tone (10 LLM parts) | chats an LLM judge calls kind, and clear (free models); no person has checked its marks | 90% each | 27 of 29 kind, 27 of 29 clear | yes |
| Load (10 LLM parts) | "where is my order" from 3 chats at once, 95% answered within (no LLM) | 2 s | 1.75 s | yes |

## The evaluation screen

`/evals` shows results like these. Its Tests side has one cell per chat, honey for right and red for wrong; here they are
split by case type, then two wrong chats are opened to see what went wrong:

![The Tests side: 231 cells fill in, 228 honey and 3 red, split by case type; a wrong chat opens beside them](evaluation-tests.gif)

Its Live side moves as a test runs, one chat at a time (21 chats, sped up about 30 times):

![The Live side during a test: the share of right chats, routing, argument accuracy, rule breaks and speed after each chat](evaluation-live.gif)

Both recordings are of the paid model too, so the seconds are the paid model's, and the ₹0 is true of the free models only.

## Running it

```
uv run --env-file .env hm-evals scenarios          # list the small set (11 scenarios)
uv run --env-file .env hm-evals hard-scenarios     # 7
uv run --env-file .env hm-evals photo-scenarios    # 8
uv run --env-file .env hm-evals small              # run the small set, one run each
uv run --env-file .env hm-evals compare            # HiveMind against one agent that does everything
uv run --env-file .env hm-evals hard               # run the hard set, one run each
uv run --env-file .env hm-evals photos             # run the photo set, one run each
uv run --env-file .env hm-evals review             # the reviewer check: gated scenarios with the reviewer on, then off
uv run --env-file .env hm-evals flags              # false risk flags on honest customers (no model)
```

The full suite: 168 scenarios from seeds 42-45 (every planted fault, cancellations, partner conduct, out-of-scope,
safety and legal messages, a claim naming no item, two problems in one message) in 4 writing styles, each run once
on a freshly rebuilt database, and a repeat set of 21 run 4 times. A run resumes where it stopped and stops when a
daily quota is used up.

```
uv run --env-file .env hm-evals suite-scenarios    # list the suite (no model)
uv run --env-file .env hm-evals suite              # run what is missing, appending to evals-suite.jsonl
uv run --env-file .env hm-evals unseen             # run the unseen set once, appending to evals-unseen.jsonl
uv run --env-file .env hm-evals suite-report       # per-run success, pass^4, metrics and gates (no model)
uv run --env-file .env hm-evals causes             # mark whose fault each wrong chat was, one at a time (no model)
uv run --env-file .env hm-evals screen-files       # the evaluation screen's results, from saved ones (no model)
uv run --env-file .env hm-evals load               # "where is my order" from 3 chats at once (no model)
uv run --env-file .env hm-evals judge              # the tone judge on one try of the suite
uv run --env-file .env hm-evals spot-check         # writes evals-spot-check.txt to mark by hand (no model)
uv run --env-file .env hm-evals agreement          # the judge against those marks
uv run --env-file .env hm-evals reviewer-planted   # the reviewer on real proposals, as they were and made wrong
```

`suite-report --in evals-unseen.jsonl` sums up the unseen set. The report covers routing, each part's own checks, check selection precision, check execution, policy violations
(with rupees over and under), error propagation, handoffs, repeated checks, tokens per job and latency per tier.

Runs spend free daily quota and send made-up chats to Google, Groq and NVIDIA. Reports go to `evals-*` files
(git-ignored). The lists of scenarios, `flags`, `load`, `spot-check`, `suite-report`, `causes` and `screen-files` use no
model.
