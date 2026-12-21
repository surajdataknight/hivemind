// what the hive looks like at any moment of a story, worked out from one number: t. t = 3 means step 3 has fully
// arrived; t = 3.4 is 40% of the way into step 4. no dom and no webgl here, so the same t always gives the same
// picture: a story can be played, scrubbed and run backwards, and grow at the end while it runs.

import { P, isAgent } from "./parts";
import type { Step } from "./types";

export type Point = [number, number];

export const H = 1.5 / Math.sqrt(3); // one row down, when one column is 1
export const BOARD: Point[] = [[0, 0], [-1, 0], [1, 0], [-0.5, -H], [0.5, -H], [-0.5, H], [0.5, H]];
export const MAN: Point = [5.1, -2 * H - 0.08];
export const IDS = Object.keys(P);
export const MAX_DROPS = 28;

export const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const ss = (a: number, b: number, x: number) => {
  const u = clamp((x - a) / (b - a));
  return u * u * (3 - 2 * u);
};
export const mix = (a: number, b: number, u: number) => a + (b - a) * u;
const ease = (u: number) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);

export const place = (id: string): Point => (id === "board" ? [0, 0] : id === "man" ? MAN : [P[id][0], P[id][1] * H]);

type Flow = { from: string; to: string; a: number; b: number; r: number; to2?: Point; hop?: boolean; honey: boolean };
type Visit = { in: number; out: number; ai: boolean };

export type Built = {
  steps: Step[];
  flows: Flow[][];
  visits: Record<string, Visit[]>;
  focus: [number, number, number][];
  n: number;
  dur: number[];
  fills: number; // the first step that puts lines on the case board
  pays: number;
  waits: number;
  says: number[]; // the steps whose reply lands in the chat
};

// one journey of the drop inside a step: from a to b, as fractions of the step's moving time
const go = (from: string, to: string, a: number, b: number, more: Partial<Flow> = {}): Flow => ({
  from, to, a, b, r: 0.27, honey: false, ...more,
});

const WAVE = ["order", "payment", "store", "delivery", "media", "history"];
const SLOT = [3, 0, 4, 2, 5, 6]; // where each check's findings land on the board
const isWave = (s: Step) => s.also.includes("progress");
const cellsOf = (s: Step) => (s.person ? ["man"] : s.at.filter((id) => id in P));

function flowsOf(steps: Step[], i: number): Flow[] {
  const s = steps[i], before = i ? steps[i - 1] : null;
  const prev = !before ? ["chat"] : cellsOf(before).length ? cellsOf(before) : ["man"];
  const at = cellsOf(s);
  if (!at.length) return [];
  if (isWave(s) && at.length === 1 && at[0] === "risk")
    return [go("board", "risk", 0, 0.42), go("risk", "board", 0.6, 0.95, { r: 0.22 })];
  if (isWave(s)) {  // checks side by side: out like a hand from the scheduler, findings back to the board
    const order = [...WAVE.filter((x) => at.includes(x)), ...at.filter((x) => !WAVE.includes(x))];
    return [
      ...order.map((id, k) => go("scheduler", id, 0.025 * k, 0.34 + 0.03 * k, { r: 0.18 })),
      ...order.map((id, k) => go(id, "board", 0.5 + 0.06 * k, 0.7 + 0.06 * k,
        { r: 0.2, to2: BOARD[SLOT[k % SLOT.length]], honey: s.ai.includes(id) })),
    ];
  }
  if (at[0] === "reconciler")
    return [go("board", "reconciler", 0, 0.42), go("reconciler", "board", 0.6, 0.95,
      { r: 0.24, honey: s.ai.includes("reconciler") })];
  const end = s.answers ? 0.34 : 0.82;
  const list = at.flatMap((to) => prev.map((f) => go(f, to, f === "chat" ? 0.08 : 0,
    f === "chat" ? 0.9 : s.person ? 0.34 : end, { honey: !!before?.ai.includes(f) })));
  if (s.answers) list.push(go(at[0], "chat", 0.42, 0.97, { r: 0.33, hop: true, honey: s.ai.includes(at[0]) }));
  return list;
}

const DUR = (s: Step) =>
  s.person ? 5.2 : isWave(s) ? 3.6 : s.answers ? 2.6 : ["risk", "reconciler"].includes(s.at[0]) ? 2.2 : s.pays ? 2 : 1.15;

export function build(steps: Step[]): Built {
  const flows = steps.map((_, i) => flowsOf(steps, i));
  const visits: Record<string, Visit[]> = {};
  const visit = (id: string, v: Visit) => (visits[id] ||= []).push(v);
  steps.forEach((s, i) => {
    for (const id of cellsOf(s)) {
      const lands = flows[i].filter((f) => f.to === id).map((f) => f.b);
      visit(id, { in: i + (lands.length ? Math.max(...lands) : 0.5), out: i === steps.length - 1 ? 1e9 : i + 1.04,
        ai: isAgent(id) && s.ai.includes(id) });
    }
    for (const id of s.also) if (P[id]) visit(id, { in: i + 0.3, out: i + 1.04, ai: false });
  });
  const focus = steps.map((s, i): [number, number, number] => {  // where the camera leans, and how close
    if (isWave(s) || i === steps.length - 1) return [0, 0, 1];
    if (s.person) return [MAN[0] - 0.6, MAN[1] + 0.5, 1.3];
    const xy = cellsOf(s).map(place);
    if (!xy.length) return [0, 0, 1];
    return [xy.reduce((a, p) => a + p[0], 0) / xy.length, xy.reduce((a, p) => a + p[1], 0) / xy.length, 1.04];
  });
  return {
    steps, flows, visits, focus, n: steps.length, dur: steps.map(DUR),
    fills: steps.findIndex((s) => s.board.length > 0), pays: steps.findIndex((s) => s.pays),
    waits: steps.findIndex((s) => s.person), says: steps.flatMap((s, i) => (s.answers ? [i] : [])),
  };
}

const bump = (x: number, w: number) => Math.exp(-(x * x) / (w * w));

export type Drop = { x: number; z: number; r: number; tint: number; lift: number };
export type Cell = { on: number; done: number; ai: boolean; dip: number };
export type Chat = (which: "out" | "in", step: number) => Point;

/** the drops in the air at t. `chat(which, i)` gives the point on the chat's edge where step i leaves or lands. */
function dropsAt(k: Built, t: number, chat: Chat): Drop[] {
  const i = Math.min(k.n - 1, Math.floor(t)), u = t - i, out: Drop[] = [];
  if (u <= 0 || t >= k.n || i < 0) return out;
  for (const f of k.flows[i]) {
    if (u <= f.a || u >= f.b) continue;
    const e = (u - f.a) / (f.b - f.a);
    const A = f.from === "chat" ? chat("out", i) : place(f.from);
    const B = f.to === "chat" ? chat("in", i) : f.to2 || place(f.to);
    const grow = f.from === "chat" ? 1 : ss(0, 0.16, e);
    const sink = f.to === "chat" ? 1 : 1 - ss(0.86, 1, e);
    const len = Math.hypot(B[0] - A[0], B[1] - A[1]);
    const bend = f.hop ? -2.55 : -0.06 * len;
    const at = (q: number): Point => {
      const s = ease(clamp(q));
      return [mix(A[0], B[0], s), mix(A[1], B[1], s) + bend * Math.sin(Math.PI * s)];
    };
    const tint = f.honey ? 1 - ss(0.1, 0.55, e) : 0;
    const lift = f.hop ? Math.sin(Math.PI * ease(e)) : 0.12;
    const lag = Math.min(0.05, 0.16 / Math.max(len, 1));
    for (let j = 0; j < 4; j++) {
      const [x, z] = at(e - j * lag);
      out.push({ x, z, r: f.r * grow * sink * (1 - 0.2 * j) * (1 + 0.35 * (f.hop ? lift : 0)), tint, lift });
    }
  }
  return out.slice(0, MAX_DROPS);
}

export function cellAt(k: Built, id: string, t: number): Cell {
  let on = 0, done = 0, ai = false, dip = 0;
  for (const v of k.visits[id] || []) {
    if (t < v.in - 0.2) break;
    on = Math.max(on, ss(v.in - 0.07, v.in + 0.09, t) * (1 - ss(v.out, v.out + 0.22, t)));
    done = Math.max(done, ss(v.in - 0.02, v.in + 0.08, t));
    dip = Math.max(dip, bump(t - v.in, 0.07));
    ai = v.ai;
  }
  return { on, done, ai, dip };
}

export type Picture = {
  cells: Record<string, Cell>;
  man: Cell;
  drops: Drop[];
  board: number[];
  ring: { at: Point; q: number } | null;
  quiet: number;
  sun: number;
  focus: [number, number, number];
  end: number;
};

const LATE = [0.04, 0, 0.1, 0, 0.05, 0.14, 0.16]; // the board's pools fill one after another

export function storyAt(k: Built, t: number, chat: Chat): Picture {
  const N = k.n;
  const cells = Object.fromEntries(IDS.map((id) => [id, cellAt(k, id, t)]));
  const f = k.fills;
  const board = BOARD.map((_, j) => (f < 0 ? 0 : ss(f + 0.6 + LATE[j], f + 0.8 + LATE[j], t)));
  // the money: a ring runs out through the whole comb
  const ring = k.pays >= 0 && t > k.pays + 0.4 && t <= k.pays + 1 ? { at: place("gateway"), q: (t - k.pays - 0.4) / 0.6 }
    : null;
  // a person takes as long as they take: the light goes once around, like a day
  const w = k.waits, quiet = w < 0 ? 0 : ss(w + 0.2, w + 0.42, t) * (1 - ss(w + 1.02, w + 1.25, t));
  const sun = w < 0 ? 0 : ss(w + 0.36, w + 0.98, t);
  const i = clamp(Math.floor(t), 0, Math.max(0, N - 1)), u = ss(0.05, 0.85, t - i);
  const rest: [number, number, number] = [-3.6, 0, 1.04];
  const a = !N ? rest : t >= N ? k.focus[N - 1] : i ? k.focus[i - 1] : rest, b = N ? k.focus[i] : rest;
  const focus = [0, 1, 2].map((j) => mix(a[j], b[j], t >= N ? 1 : u)) as [number, number, number];
  return { cells, man: cellAt(k, "man", t), drops: N ? dropsAt(k, t, chat) : [], board, ring, quiet, sun, focus,
    end: N ? ss(N - 0.7, N, t) : 0 };
}

/** the step whose words are on screen: they change as the drop sets off, so you read while it travels. */
export const stepAt = (k: Built, t: number) => (t <= 0 || !k.n ? 0 : clamp(Math.floor(t + 0.7), 1, k.n));

/** how many of a step's board lines have arrived: findings land one by one, never all at once. */
export function linesAt(k: Built, t: number): { step: number; shown: number } | null {
  let from = -1;
  k.steps.forEach((s, i) => {
    const late = i === k.fills ? 0.84 : ["risk", "reconciler"].includes(s.at[0]) ? 0.86 : 0.3;
    if (s.board.length && t > i + late) from = i;
  });
  if (from < 0) return null;
  const n = k.steps[from].board.length, fresh = from === k.fills;
  return { step: from, shown: fresh ? clamp(Math.ceil(((t - from - 0.84) / 0.16) * n), 0, n) : n };
}
