// the Live side's moments, from what was really saved: the chats of a test as the results file has them, the chat a
// running test is on (evals-now.json), and ordinary chats from the agents service. times are seconds since 1970.
// a part's time inside an answer is as the run notes kept it; an answer saved before they were kept has none.

import type { CallRan, Chat, Now, Out, PartRan, Run, Running } from "./data";

/** the ai calls of one part in one answer. m: the model that answered (its place in Models.list), -1 none did */
export type AiUse = { m: number; n: number; tok: number; bad: number; asked: number; at: number[] };
/** one answer, of a test chat or of an ordinary chat */
export type LRun = {
  id: number; a: number; b: number; s: number; kind: string; checks: boolean; person: boolean; failed: boolean;
  calls: number; tok: number; ai: Record<string, AiUse>; spans: [string, number, number][];
  parts: [string, number, number][]; ch: TChat | null; turn: number; last: boolean; going: boolean;
  ticks?: [number, number][]; fails?: number[]; was?: string; title?: string;
};
/** a test chat: its run, when it started and ended, its answers, and the counts the graphs need */
export type TChat = { i: number; c: Chat; run: Run; a: number; b: number; runs: LRun[]; tok: number; calls: number;
  bad: number; n: [planned: number, useful: number, counted: number, done: number] };
export type Outage = { m: number; a: number; b: number; why: string };
/** the models HiveMind's jobs ask: each one's name and what it does, and the models each part asks in turn */
export type Models = { list: [string, string][]; asks: Record<string, number[]>; index: Map<string, number> };

// the parts of the map (map/parts.ts) a span of the run notes stands for
const SPAN_PART: Record<string, string> = {
  session_identity_verifier: "identity", input_guard: "guard", intake_triage: "intake", triage: "intake",
  case_manager: "manager", order_status: "order", promotions_investigator: "promo", policy_knowledge_provider: "policy",
  customer_communicator: "comm", fixed_reply: "comm", reply: "comm", case_lead: "lead", scheduler: "scheduler",
  evidence_reconciler: "reconciler", policy_eligibility_engine: "rules", approval_router: "router",
  resolution_planner: "planner", independent_reviewer: "reviewer", action_gateway: "gateway",
  escalation_ticketing: "ticket", "check order": "order", "check payment": "payment",
  "check inventory_store": "store", "check delivery": "delivery", "check media": "media",
  "check customer_history": "history", "check risk": "risk",
};
export const partOfSpan = (name: string) => SPAN_PART[name] || null;
// the part each ai job belongs to (models.toml)
const JOB_PART: Record<string, string> = {
  injection_check: "guard", intake: "intake", case_lead: "lead", reconciler: "reconciler", reconciler_complex: "reconciler",
  communicator: "comm", ticket_summary: "ticket", risk_explanation: "ticket", quarantined_reader: "store",
  media_analyst: "media", independent_reviewer: "reviewer", resolution_planner: "planner",
  resolution_planner_complex: "planner",
};
// the job whose models a part asks, in turn
export const PART_JOB: Record<string, string> = {
  guard: "injection_check", intake: "intake", lead: "case_lead", reconciler: "reconciler", comm: "communicator",
  ticket: "ticket_summary", store: "quarantined_reader", delivery: "quarantined_reader", media: "media_analyst",
  reviewer: "independent_reviewer",
};
// what each job does, in a word or two, for the list of models
const JOB_WORD: Record<string, string> = {
  injection_check: "reads", intake: "reads", reconciler: "reads", reconciler_complex: "reads", communicator: "writes",
  ticket_summary: "writes", risk_explanation: "writes", quarantined_reader: "reads", case_lead: "plans",
  independent_reviewer: "second looks", media_analyst: "photos", resolution_planner: "plans",
  resolution_planner_complex: "plans",
};
const PERSON = new Set(["waiting_for_person", "already_with_person", "legal", "safety"]);
export const WHY: Record<string, string> = {
  resting: "gave no answer 5 times in a row, so it rests for a minute",
  "used up": "has used up its free calls for the day", full: "has reached its limit for this minute",
};

/** a model's name as people write it: "gemini-3.5-flash-lite" → "Gemini 3.5 Flash-Lite" */
export function modelName(id: string): string {
  const words: string[] = [];
  for (const w of (id.split("/").pop() || id).replace(/-it$/, "").split("-")) {
    if (w === "lite" && words.length) words[words.length - 1] += "-Lite";
    else if (/^(gpt|oss)$/i.test(w) || /^\d+b$/i.test(w)) words.push(w.toUpperCase());
    else if (w === "minimax") words.push("MiniMax");
    else if (/^[a-z]/i.test(w)) words.push(w[0].toUpperCase() + w.slice(1));
    else words.push(w);
  }
  return words.join(" ").replace("GPT OSS", "GPT-OSS");
}

/** the models of HiveMind's jobs, from what the router says it asks in turn, and any model seen in a call: each model
 * that is first for a job, followed by its backups */
export function modelsOf(inTurn: Record<string, string[]> | undefined, seen: string[] = []): Models {
  const jobs = Object.entries(inTurn || {}).filter(([j]) => j in JOB_PART);
  const order: string[] = [];
  const add = (m: string) => { if (!order.includes(m)) order.push(m); };
  const firsts = [...new Set(jobs.map(([, l]) => l[0]).filter(Boolean))];
  for (const f of firsts) {
    add(f);
    jobs.filter(([, l]) => l[0] === f).forEach(([, l]) => l.slice(1).forEach(add));
  }
  seen.forEach(add);
  const index = new Map(order.map((m, i) => [m, i]));
  const words = (l: string[]) => [...new Set(l.map(j => JOB_WORD[j] || j))];
  const say = (w: string[]) => (w.includes("reads") && w.includes("writes") ? ["reads and writes",
    ...w.filter(x => x !== "reads" && x !== "writes")] : w).join(", ");
  let lastFirst: string[] = [];
  const list = order.map((m): [string, string] => {
    const first = words(jobs.filter(([, l]) => l[0] === m).map(([j]) => j)),
      backup = words(jobs.filter(([, l]) => l.indexOf(m) > 0).map(([j]) => j));
    if (first.length) {
      lastFirst = first;
      return [modelName(m), say(first)];
    }
    if (!backup.length) return [modelName(m), "seen in a call"];
    return [modelName(m), say(backup) === say(lastFirst) ? "its backup" : `backup for ${say(backup)}`];
  });
  const asks: Record<string, number[]> = {};
  for (const [part, job] of Object.entries(PART_JOB)) {
    const l = (inTurn || {})[job];
    if (l && l.length) asks[part] = l.map(m => index.get(m)!).filter(i => i != null);
  }
  return { list, asks, index };
}

/** every model named in the test's calls and in what is out now */
export function modelsSeen(runs: Run[], out: Out[] = []): string[] {
  const seen = new Set<string>();
  runs.forEach(r => r.answers.forEach(a => (a.ai || []).forEach(c => { if (c[1]) seen.add(c[1]); })));
  out.forEach(o => seen.add(o.model));
  return [...seen];
}

let next = 0;
type OrdinaryCall = [job: string | null, model: string | null, at: number | null, seconds: number | null];
// a test's call is [job, model, tokens, seconds, moves, at?] (at: not saved before the run notes kept it, then the
// call counts from its answer's start); an ordinary chat's is [job, model, at, seconds]
function aiOf(calls: { test: CallRan[] } | { ordinary: OrdinaryCall[] }, start: number, models: Models,
  note: string): Record<string, AiUse> {
  const ai: Record<string, AiUse> = {};
  const list: [string | null, string | null, number, number][] = "test" in calls
    ? calls.test.map(c => [c[0], c[1], c[5] ?? 0, c[2] || 0])
    : calls.ordinary.map(c => [c[0], c[1], c[2] ?? 0, 0]);
  for (const [job0, model, at, tok] of list) {
    const job = job0 || "";
    let part = JOB_PART[job] || job;
    if (job === "quarantined_reader") part = note;
    const o = (ai[part] ||= { m: -1, n: 0, tok: 0, bad: 0, asked: 0, at: [] });
    o.n += 1;
    o.asked += 1;
    o.at.push(start + at);
    o.tok += tok;
    if (model == null) o.bad += 1;
    else o.m = models.index.get(model) ?? -1;
  }
  return ai;
}
// a note is read by the store's check or the delivery's, whichever ran
const noteOf = (parts: PartRan[]) => (parts.some(p => p[0] === "check delivery")
  && !parts.some(p => p[0] === "check inventory_store") ? "delivery" : "store");
function spansOf(parts: PartRan[] | null | undefined, a: number, b: number): [string, number, number][] {
  return (parts || []).flatMap(([name, start, s]): [string, number, number][] => {
    const p = partOfSpan(name);
    return p ? [[p, a + start, s == null ? b : a + start + s]] : [];
  });
}

/** the test's chats in the order they ended. a chat starts where the one before it ended (a test runs them one after
 * another), or, after a long pause, its answers' seconds and a few for each message before its end; what the
 * customer took to write is spread evenly between its messages */
export function testChats(chats: Chat[], models: Models): TChat[] {
  const ran = chats.filter(c => c.run).sort((x, y) => (x.run!.at < y.run!.at ? -1 : 1));
  let before = -Infinity;
  return ran.map((c, i) => {
    const run = c.run!, b = Date.parse(run.at) / 1000, answers = run.answers, said = answers.reduce((s, x) => s + x.s, 0);
    const a = b - before > 0 && b - before < 600 ? before : b - said - 5 * Math.max(1, answers.length);
    const wait = Math.max(0, b - a - said) / Math.max(1, answers.length);
    const ch: TChat = { i, c, run, a, b, runs: [], tok: run.tok, calls: answers.reduce((s, x) => s + x.calls, 0),
      bad: Object.values(run.ai).reduce((s, x) => s + x[2], 0), n: [run.checks.planned, run.checks.useful,
        run.checks.counted, run.checks.done] };
    let t = a;
    answers.forEach((x, k) => {
      t += wait;
      const end = Math.min(b, t + x.s), note = noteOf(x.parts || []);
      ch.runs.push({ id: next++, a: t, b: end, s: x.s, kind: x.kind || "", ch, turn: x.turn ?? -1,
        checks: (x.parts || []).some(p => p[0] === "case_lead") || (run.tier === "T2" && k === answers.length - 1),
        person: PERSON.has(x.kind || ""), failed: x.kind === "trouble", calls: x.calls, tok: x.tok,
        ai: aiOf({ test: x.ai || [] }, t, models, note), spans: spansOf(x.parts, t, end),
        parts: (x.parts || []).flatMap(([n, st, s]): [string, number, number][] => {
          const p = partOfSpan(n);
          return p ? [[p, st, st + (s ?? 0)]] : [];
        }), last: k === answers.length - 1, going: false });
      t = end;
    });
    before = b + 0.45; // scored a moment after its last answer
    return ch;
  });
}

/** the chat a running test is on now, as one answer still going */
export function testGoing(now: Now | null, T: number): LRun | null {
  if (!now?.running || !now.chat) return null;
  const a = Date.parse(now.chat.since) / 1000, part = now.part ? partOfSpan(now.part) : null;
  return { id: -1, a, b: Infinity, s: T - a, kind: "", checks: false, person: false, failed: false, calls: 0, tok: 0,
    ai: {}, spans: part ? [[part, a, Infinity]] : [], parts: [], ch: null, turn: -1, last: false, going: true,
    title: now.chat.title };
}

/** ordinary chats: the last answers, and the messages being answered now */
export function ordinaryRuns(running: Running | null, models: Models, T: number): LRun[] {
  if (!running) return [];
  const out = running.answers.map((x): LRun => {
    const b = Date.parse(x.at) / 1000, a = b - x.s, parts = x.parts || [], note = noteOf(parts);
    return { id: next++, a, b, s: x.s, kind: x.kind || "", checks: parts.some(p => p[0] === "case_lead"),
      person: PERSON.has(x.kind || ""), failed: x.kind === "trouble", calls: x.calls, tok: x.tokens,
      ai: aiOf({ ordinary: x.ai || [] }, a, models, note), spans: spansOf(parts, a, b),
      parts: parts.flatMap(([n, st, s]): [string, number, number][] => {
        const p = partOfSpan(n);
        return p ? [[p, st, st + (s ?? 0)]] : [];
      }), ch: null, turn: -1, last: true, going: false };
  });
  out.forEach(r => {
    const tok = Object.values(r.ai).reduce((s, u) => s + u.n, 0);
    if (tok) Object.values(r.ai).forEach(u => { u.tok = Math.round((r.tok * u.n) / tok); });
  });
  for (const g of running.going) {
    const a = T - g.s, part = g.part ? partOfSpan(g.part) : null;
    out.push({ id: next++, a, b: Infinity, s: g.s, kind: "", checks: false, person: false, failed: false, calls: 0,
      tok: 0, ai: {}, spans: part ? [[part, a, Infinity]] : [], parts: [], ch: null, turn: -1, last: false,
      going: true });
  }
  return out.sort((x, y) => x.a - y.a || x.id - y.id);
}

/** the models out, as seen from when this page first saw each one out; a model back again ends its stretch. calls
 * that moved off a model because it was used up, resting or full mark it out from then too */
export function makeOutages() {
  const past: Outage[] = [];
  const open = new Map<string, Outage>();
  return {
    seen(out: Out[], models: Models, T: number) {
      const now = new Set<string>();
      for (const o of out) {
        const m = models.index.get(o.model);
        if (m == null || !WHY[o.why]) continue;
        const k = `${m}|${o.why}`;
        now.add(k);
        const was = open.get(k);
        if (was) was.b = T + o.s;
        else {
          const x = { m, a: T, b: T + o.s, why: WHY[o.why] };
          open.set(k, x);
          past.push(x);
        }
      }
      for (const [k, x] of open) if (!now.has(k)) {
        x.b = Math.min(x.b, T);
        open.delete(k);
      }
    },
    fromCalls(chats: TChat[], models: Models) {
      const out: Outage[] = [];
      for (const ch of chats) for (const [i, x] of ch.run.answers.entries()) for (const c of x.ai || []) {
        for (const [model, why] of c[4] || []) {
          const m = models.index.get(model), r = ch.runs[i];
          if (m == null || !WHY[why] || !r) continue;
          const at = r.a + (c[5] ?? 0);
          out.push({ m, a: at, b: why === "resting" ? at + 60 : why === "full" ? at + 10 : ch.b, why: WHY[why] });
        }
      }
      return out;
    },
    all: () => past,
  };
}
