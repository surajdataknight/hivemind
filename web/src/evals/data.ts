// what the evaluation screen reads: the files the test program writes into public/ (evals-results.json after each
// chat, evals-now.json while a test runs, evals-causes.json from `hm-evals causes`), and how ordinary chats run, from
// the agents service. nothing here draws.

/** what a run says about one metric: 0 nothing, 1 right, 2 wrong */
export type Flag = 0 | 1 | 2;
export type Tier = "T0" | "T1" | "T2";
export type Turn = { who: "c" | "a"; text: string; photo?: 1 };
/** a part of one answer: its name, when it started and how long it took (seconds from the message; null: unfinished) */
export type PartRan = [name: string, start: number, seconds: number | null];
/** one ai call: its job, the model that answered (null: none did), tokens, seconds, every move to another model with
 * why, and when it started (seconds from the message) */
export type CallRan = [job: string | null, model: string | null, tokens: number, seconds: number,
  moves: [string, string][], at?: number];
export type Answer = { s: number; first: number | null; calls: number; tok: number; kind: string | null; turn?: number;
  parts?: PartRan[]; ai?: CallRan[] };
export type Wrong = { group: string; fall: string; say: [string, string][] };
export type Checks = { planned: number; useful: number; counted: number; done: number };

/** one run of one chat */
export type Run = {
  id: string; try: number; at: string; code: string | null; ok: boolean; tier: Tier; s: number | null; tok: number;
  part: string | null; early: Flag; m: Record<string, Flag>; checks: Checks; bad: string[]; good: number;
  ai: Record<string, [calls: number, tokens: number, failed: number]>; out: string[]; answers: Answer[];
  turns: Turn[]; broke?: string[]; wrong?: Wrong; type?: string; style?: number | null; title?: string;
};
/** a chat the test will run, saved when it starts */
export type Planned = { id: string; try: number; type: string; kind: string; title: string; style: number | null };
export type Version = { code: string | null; chats: number; right: number; first: string; last: string };
export type Rate = { ok: number; of: number; rate: number | null };

export type Summary = {
  capabilities: Record<string, Rate & { kind: string }>;
  check_selection: { precision: Rate };
  check_execution: Rate;
  error_propagation: { early_wrong: number; went_on_wrong: number };
  policy_violations: Rate & { which: Record<string, number> };
  usage: { per_chat: { tokens: number }; jobs: Record<string, { tokens: number }> };
  latency: { answer: Partial<Record<Tier, { p95: number }>>; first_shown: Partial<Record<Tier, { p95: number }>> };
  pass_k?: Rate & { k: number; scenarios_with_all_tries: number };
};
export type Measured = {
  approvals?: { approved: number; of: number; right_stopped: number; right_of: number; at: string };
  agreement?: { agreement: number; marked: number | null; at: string };
  load?: { p50: number; p95: number; at: string };
  tone?: { of: number; empathy: number; clarity: number; at: string };
};

export type Results = {
  made: string; running: boolean; code?: string; pass: Record<string, number>; no_fault: string[];
  parts_pass: Record<string, number>; limits: Record<Tier, number>; first_s: number; judge_agrees?: number;
  plan: Planned[]; runs: Run[];
  summary: Summary; measured: Measured; versions: Version[];
};
/** a model passed over now: why in fixed words ("used up", "resting", "full"), for s seconds more */
export type Out = { model: string; why: string; s: number };
export type Now = {
  running: boolean; at?: string; started?: string; ended?: string; stopped?: string | null; done: number; of: number;
  chat?: { id: string; try: number; title: string; since: string } | null; part?: string | null; out?: Out[];
  models?: Record<string, string[]>;
};
export type Cause = "own" | "model" | "test";
export type Mark = { id: string; try: number; at: string; cause: Cause };

/** one cell of the comb: a planned chat (or one that ran outside the plan) with its latest run, if it ran */
export type Chat = {
  key: string; id: string; t: number; type: string; style: number | null; title: string; rep: boolean;
  run: Run | null; cause: Cause | null;
};

export const keyOf = (id: string, t: number) => `${id}#${t}`;

/** every planned chat once, first tries first, each with its latest run and its cause; a run outside the plan joins
 * at the end. `rep`: the chat is planned more than once (pass^k). */
export function chatsOf(r: Results, marks: Mark[] = []): Chat[] {
  const runs = new Map(r.runs.map(x => [keyOf(x.id, x.try), x]));
  const cause = new Map(marks.map(m => [`${keyOf(m.id, m.try)}@${m.at}`, m.cause]));
  const tries = new Map<string, number>();
  for (const p of r.plan) tries.set(p.id, Math.max(tries.get(p.id) || 0, p.try));
  for (const x of r.runs) tries.set(x.id, Math.max(tries.get(x.id) || 0, x.try));
  const seen = new Set<string>();
  const out: Chat[] = [];
  const add = (id: string, t: number, type: string, style: number | null, title: string) => {
    const key = keyOf(id, t), run = runs.get(key) || null;
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ key, id, t, type, style, title, rep: (tries.get(id) || 1) > 1, run,
      cause: run && !run.ok ? cause.get(`${key}@${run.at}`) || null : null });
  };
  const plan = [...r.plan].sort((a, b) => a.try - b.try);
  for (const p of plan) add(p.id, p.try, p.type, p.style, p.title);
  for (const x of r.runs) add(x.id, x.try, x.type || "", x.style ?? null, x.title || x.id);
  return out;
}

/** a share as a whole percent that never rounds up to a mark it has missed */
export const percent = (v: number, need?: number) => {
  const p = Math.round(v * 100);
  return need && v < need ? Math.min(p, Math.round(need * 100) - 1) : v < 1 ? Math.min(99, p) : p;
};

const DAY = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "long", timeZone: "Asia/Kolkata" });
const MONTH = new Intl.DateTimeFormat("en-IN", { month: "long", timeZone: "Asia/Kolkata" });
const DATE = new Intl.DateTimeFormat("en-IN", { day: "numeric", timeZone: "Asia/Kolkata" });
const IST_MS = 5.5 * 3600e3;

/** the days some runs were on, in words: "12 December", "12 and 13 December", "28 November to 2 December" */
export function daysOf(times: string[]): string {
  if (!times.length) return "";
  const t = times.map(x => Date.parse(x)).filter(x => !Number.isNaN(x)).sort((a, b) => a - b);
  if (!t.length) return "";
  const a = new Date(t[0]), b = new Date(t[t.length - 1]);
  const [da, db] = [DAY.format(a), DAY.format(b)];
  if (da === db) return da;
  const sameMonth = MONTH.format(a) === MONTH.format(b);
  // India keeps one offset all year, so a day there is a fixed stretch of the clock
  const day = (x: Date) => Math.floor((x.getTime() + IST_MS) / 864e5);
  const next = day(b) - day(a) <= 1;
  if (sameMonth) return `${DATE.format(a)} ${next ? "and" : "to"} ${db}`;
  return `${da} ${next ? "and" : "to"} ${db}`;
}

/** reads a json file of public/; null when it is not there yet or was cut short (the last good one is kept) */
export async function readFile<T>(name: string, signal?: AbortSignal): Promise<T | null> {
  try {
    const res = await fetch(`/${name}?t=${Date.now()}`, { cache: "no-store", signal });
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

// how ordinary chats run now, from the agents service (GET /v1/panel/running, the panel key)
export type RunningAnswer = { at: string; kind: string | null; s: number; calls: number; tokens: number;
  failed: number; moved: number; parts: PartRan[] | null; ai?: [job: string | null, model: string | null,
    at: number | null, seconds: number | null][] };
export type Going = { s: number; part: string | null };
export type Running = { answers: RunningAnswer[]; going: Going[]; out: Out[]; since: string;
  models?: Record<string, string[]>; calls_today?: [calls: number, cap: number] };
