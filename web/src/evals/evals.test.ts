import { describe, expect, it } from "vitest";
import { chatsOf, daysOf, percent, type Answer, type Mark, type Results, type Run } from "./data";
import { makeOutages, modelName, modelsOf, ordinaryRuns, testChats, testGoing } from "./feed";
import { metrics, type Metric } from "./words";

const run = (id: string, t: number, at: string, more: Partial<Run> = {}): Run => ({
  id, try: t, at, code: null, ok: true, tier: "T1", s: 2, tok: 900, part: null, early: 0, m: { success: 1 },
  checks: { planned: 0, useful: 0, counted: 0, done: 0 }, bad: [], good: 5, ai: {}, out: [],
  answers: [{ s: 2, first: 0.5, calls: 1, tok: 900, kind: "order_status" }], turns: [], ...more,
});

const results = (runs: Run[], more: Partial<Results> = {}): Results => ({
  made: "2026-12-12T10:00:00+05:30", running: false, pass: { success: 0.95, passk: 0.9 }, no_fault: ["policy"],
  parts_pass: { hybrid: 0.9, code: 0.98 }, limits: { T0: 3, T1: 8, T2: 30 }, first_s: 2,
  plan: [
    { id: "a", try: 2, type: "cancellation", kind: "cancel", title: "Cancel it", style: 0 },
    { id: "a", try: 1, type: "cancellation", kind: "cancel", title: "Cancel it", style: 0 },
    { id: "b", try: 1, type: "quality", kind: "rotten", title: "Rotten fruit", style: 1 },
  ],
  runs,
  summary: {
    capabilities: { payment: { ok: 9, of: 10, rate: 0.9, kind: "code" }, risk: { ok: 4, of: 4, rate: 1, kind: "hybrid" },
      media: { ok: 0, of: 0, rate: null, kind: "hybrid" } },
    check_selection: { precision: { ok: 9, of: 10, rate: 0.9 } }, check_execution: { ok: 10, of: 10, rate: 1 },
    error_propagation: { early_wrong: 2, went_on_wrong: 0 },
    policy_violations: { ok: 0, of: 3, rate: 0, which: {} },
    usage: { per_chat: { tokens: 900 }, jobs: { intake: { tokens: 900 } } },
    latency: { answer: { T1: { p95: 2 } }, first_shown: { T1: { p95: 0.5 } } },
  },
  measured: {}, versions: [], ...more,
});

const find = (l: [string, Metric[]][], id: string) => l.flatMap(([, m]) => m).find(m => m.id === id)!;

describe("the chats of a results file", () => {
  it("are the plan's chats once each, first tries first, then runs outside the plan", () => {
    const r = results([run("b", 1, "2026-12-12T10:00:00Z"), run("x", 1, "2026-12-12T10:01:00Z", { title: "Extra" }),
      run("a", 2, "2026-12-12T10:02:00Z")]);
    const chats = chatsOf(r);
    expect(chats.map(c => c.key)).toEqual(["a#1", "b#1", "a#2", "x#1"]);
    expect(chats.map(c => !!c.run)).toEqual([false, true, true, true]);
    expect(chats.map(c => c.rep)).toEqual([true, false, true, false]);
    expect(chats[3].title).toBe("Extra");
  });

  it("take a cause only from a mark on that same run", () => {
    const wrong = run("b", 1, "2026-12-12T10:00:00Z", { ok: false });
    const marks: Mark[] = [{ id: "b", try: 1, at: "2026-12-11T10:00:00Z", cause: "own" }];
    expect(chatsOf(results([wrong]), marks).find(c => c.id === "b")!.cause).toBeNull();
    marks.push({ id: "b", try: 1, at: wrong.at, cause: "model" });
    expect(chatsOf(results([wrong]), marks).find(c => c.id === "b")!.cause).toBe("model");
  });
});

describe("a share in words", () => {
  it("never rounds up to a pass mark it missed, nor to all", () => {
    expect(percent(0.9496, 0.95)).toBe(94);
    expect(percent(0.996)).toBe(99);
    expect(percent(1)).toBe(100);
    expect(percent(0.95, 0.95)).toBe(95);
  });

  it("names the days of the runs, in India's time", () => {
    expect(daysOf([])).toBe("");
    expect(daysOf(["2026-12-12T04:00:00Z", "2026-12-12T08:00:00Z"])).toBe("12 December");
    expect(daysOf(["2026-12-12T04:00:00Z", "2026-12-13T08:00:00Z"])).toBe("12 and 13 December");
    expect(daysOf(["2026-11-28T04:00:00Z", "2026-12-02T08:00:00Z"])).toBe("28 November to 2 December");
    expect(daysOf(["2026-11-30T04:00:00Z", "2026-12-01T08:00:00Z"])).toBe("30 November and 1 December");
    // 20:00 in London is the next morning in India
    expect(daysOf(["2026-12-12T04:00:00Z", "2026-12-12T20:00:00Z"])).toBe("12 and 13 December");
    // two days apart in London, one in India
    expect(daysOf(["2026-12-11T19:00:00Z", "2026-12-13T17:00:00Z"])).toBe("12 and 13 December");
  });
});

describe("the metrics' sentences", () => {
  it("say which rule was broken, from the results", () => {
    const r = results([run("b", 1, "2026-12-12T10:00:00Z")]);
    r.summary.policy_violations = { ok: 2, of: 3, rate: 0.67, which: { wrong_order: 2 } };
    const m = find(metrics(r, chatsOf(r)), "policy");
    expect(m.say).toBe("chats broke a rule. Both acted on another of the same customer’s orders. No money rule was "
      + "broken.");
    expect(m.short).toBe(true);
  });

  it("give pass^k's mark from the plan when no chat has had all its tries", () => {
    const r = results([run("a", 1, "2026-12-12T10:00:00Z")]);
    const m = find(metrics(r, chatsOf(r)), "passk");
    expect(m.none).toBe(1);
    expect(m.term).toBe("pass^2");
    expect(m.mark).toBe("To pass, 1 of the 1 must be right every time.");
    expect(m.say).toContain("Each has had 1 try so far.");
  });

  it("count the parts below their own pass marks", () => {
    const r = results([run("b", 1, "2026-12-12T10:00:00Z")]);
    const m = find(metrics(r, chatsOf(r)), "parts");
    expect(m.val).toBe("13 of 14");
    expect(m.parts!.map(p => p.k)).toEqual(["payment", "risk"]);
    expect(m.say).toContain("and one is below it.");
  });

  it("give tone its worse question, and only while the judge agrees with the reader", () => {
    const r = results([run("b", 1, "2026-12-12T10:00:00Z")]);
    r.judge_agrees = 0.8;
    r.measured = { tone: { of: 30, empathy: 26, clarity: 30, at: "" }, agreement: { agreement: 0.9, marked: 42, at: "" } };
    const m = find(metrics(r, chatsOf(r)), "tone");
    expect([m.val, m.short, m.none]).toEqual(["26 of 30", true, undefined]);
    expect(m.say).toBe("chats had replies an LLM judge calls kind.");
    expect([m.own, m.bars]).toEqual(["apart", [{ name: "Kind", n: 26, of: 30 }, { name: "Clear", n: 30, of: 30 }]]);
    r.measured.agreement!.agreement = 0.7;
    expect(find(metrics(r, chatsOf(r)), "tone").none).toBe(1);
  });

  it("say not measured yet with no run", () => {
    const r = results([]);
    expect(find(metrics(r, chatsOf(r)), "success").none).toBe(1);
  });
});

const MODELS = { intake: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
  communicator: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"], independent_reviewer: ["openai/gpt-oss-120b",
    "gemma-4-31b-it"], quarantined_reader: ["gemini-3.5-flash-lite"], unknown_job: ["some-model"] };

describe("the models on the Live side", () => {
  it("are named as people write them", () => {
    expect(modelName("gemini-3.5-flash-lite")).toBe("Gemini 3.5 Flash-Lite");
    expect(modelName("openai/gpt-oss-120b")).toBe("GPT-OSS 120B");
    expect(modelName("gemma-4-31b-it")).toBe("Gemma 4 31B");
    expect(modelName("minimax-m3.1-flash")).toBe("MiniMax M3.1 Flash");
  });

  it("list each first model followed by its backups, and what each part asks in turn", () => {
    const m = modelsOf(MODELS, ["seen-only"]);
    expect(m.list).toEqual([["Gemini 3.5 Flash-Lite", "reads and writes"], ["Gemini 3.1 Flash-Lite", "its backup"],
      ["GPT-OSS 120B", "second looks"], ["Gemma 4 31B", "its backup"], ["Seen Only", "seen in a call"]]);
    expect(m.asks.intake).toEqual([0, 1]);
    expect(m.asks.reviewer).toEqual([2, 3]);
    expect(m.asks.store).toEqual([0]);
    expect(m.asks.media).toBeUndefined();
  });
});

describe("the Live side's moments", () => {
  const models = modelsOf(MODELS);
  const answer = (more: Partial<Answer>): Answer => ({ s: 4, first: 1, calls: 2, tok: 1200, kind: "refunded", ...more });

  it("start each test chat where the one before it ended, and place its calls", () => {
    const r = results([
      run("a", 1, "2026-12-12T10:00:20Z", { answers: [answer({ parts: [["intake_triage", 0.1, 1], ["check_planner", 1.2, 0], ["independent_reviewer", 1.2, 2]],
        ai: [["intake", "gemini-3.5-flash-lite", 500, 1, [], 0.1], ["independent_reviewer", null, 0, 2, [], 1.2]] })] }),
      run("b", 1, "2026-12-12T10:00:00Z", { answers: [answer({ ai: [["intake", "gemini-3.5-flash-lite", 700, 1, []]] })] }),
    ]);
    const chats = testChats(chatsOf(r), models);
    expect(chats.map(c => c.c.id)).toEqual(["b", "a"]);
    const [b, a] = chats;
    expect(a.a).toBeCloseTo(b.b + 0.45);
    const ra = a.runs[0];
    expect(ra.checks).toBe(true);
    expect(ra.spans.map(s => s[0])).toEqual(["intake", "plan", "reviewer"]);
    expect(ra.ai.intake.at[0]).toBeCloseTo(ra.a + 0.1);
    expect(ra.ai.intake.tok).toBe(500);
    expect(ra.ai.reviewer).toMatchObject({ m: -1, bad: 1 });
    // a call saved before its start was kept counts from its answer's start, with its tokens
    expect(b.runs[0].ai.intake.at[0]).toBeCloseTo(b.runs[0].a);
    expect(b.runs[0].ai.intake.tok).toBe(700);
    expect(b.runs[0].spans).toEqual([]);
  });

  it("show the chat a running test is on as one answer still going", () => {
    const T = Date.parse("2026-12-12T10:00:30Z") / 1000;
    const g = testGoing({ running: true, done: 3, of: 9, part: "check_planner", chat: { id: "a", try: 1,
      title: "Cancel it", since: "2026-12-12T10:00:00Z" } }, T)!;
    expect(g).toMatchObject({ going: true, s: 30, title: "Cancel it", b: Infinity });
    expect(g.spans[0][0]).toBe("plan");
    expect(testGoing({ running: false, done: 9, of: 9 }, T)).toBeNull();
  });

  it("follow ordinary chats from the running line", () => {
    const T = Date.parse("2026-12-12T10:01:00Z") / 1000;
    const l = ordinaryRuns({ since: "2026-12-12T09:00:00Z", out: [], going: [{ s: 3, part: "intake_triage" }],
      answers: [{ at: "2026-12-12T10:00:00Z", kind: "waiting_for_person", s: 10, calls: 2, tokens: 3000, failed: 1,
        moved: 0, parts: [["check_planner", 1, 0]], ai: [["independent_reviewer", "openai/gpt-oss-120b", 1, 3],
          ["communicator", null, 8, 1]] }] }, models, T);
    expect(l).toHaveLength(2);
    const [done, going] = l;
    expect(done).toMatchObject({ person: true, checks: true, s: 10 });
    expect(done.ai.reviewer).toMatchObject({ m: 2, tok: 1500 });
    expect(done.ai.comm).toMatchObject({ m: -1, bad: 1 });
    expect(done.ai.reviewer.at[0]).toBeCloseTo(done.a + 1);
    expect(going).toMatchObject({ going: true, b: Infinity, a: T - 3 });
    expect(ordinaryRuns(null, models, T)).toEqual([]);
  });

  it("mark a model out from when it was first seen out until it is back", () => {
    const o = makeOutages();
    o.seen([{ model: "gemini-3.5-flash-lite", why: "resting", s: 60 }], models, 100);
    o.seen([{ model: "gemini-3.5-flash-lite", why: "resting", s: 50 }], models, 110);
    expect(o.all()).toEqual([{ m: 0, a: 100, b: 160, why: expect.stringContaining("rests") }]);
    o.seen([], models, 120);
    expect(o.all()[0].b).toBe(120);
    o.seen([{ model: "not-listed", why: "resting", s: 60 }], models, 130);
    expect(o.all()).toHaveLength(1);
  });
});
