// the Live side: five graphs. the other metrics are one click away, under "All metrics", and how the system runs is
// one line on the paper, red when something is wrong. while a test runs, its results move chat by chat; with no test
// running the results stay as the last test left them, and the rest follows ordinary chats. nothing here looks past
// the moment T.

import { nameOf, P } from "../map/parts";
import { daysOf, percent, type Results, type Run, type Tier } from "./data";
import { makeOutages, modelsOf, modelsSeen, ordinaryRuns, testChats, testGoing, type LRun, type Models,
  type Outage, type TChat } from "./feed";
import type { Shared } from "./page";
import { faultWords, passWords, styleOf, typeOf } from "./words";

export type LiveSide = {
  readonly on: boolean; step: (dt: number) => void; enter: (h?: string[]) => void; leave: () => void;
  back: () => void; size: () => void; toggleList: () => void; update: () => void; stop: () => void;
};

type Box = { x0: number; x1: number; y0: number; y1: number };
type Res = [number, number];
type Sub = [string, string][];
type Look = { a: number; b: number; at: number; name: string; u0?: number; u1?: number; chat?: TChat; old?: boolean };
type Card = { p?: string; r?: LRun; ch?: TChat; look?: Look; key?: string; at?: number; done?: boolean };
type Graph = {
  id: string; res?: 1; name: string | (() => string); term: string; n: (ch: TChat) => Res | null; live?: number;
  val: () => string; big: () => (string | number)[]; sub: Sub | (() => Sub); say: () => string; need?: number;
  late?: () => boolean | number; draw: (g: Graph) => void; faults?: 1; per?: () => Record<string, number>;
  hive?: string; text?: (v: number) => string; red?: 1; items?: () => [number, number, number][]; words?: 1;
  al: number; p: Box; to: Box; on?: boolean; card: HTMLElement; b: HTMLButtonElement; s: HTMLElement;
  why?: HTMLElement & { key?: string }; box: [number, number, number, number]; w: number; head?: number;
  key?: string | null; over?: boolean; hits?: [number, number, LRun | undefined][]; Y?: (v: number) => number;
};
type Numbers = {
  done: TChat[]; res: Record<string, Res>; all: LRun[]; hour: LRun[]; win: LRun[]; quick: LRun[]; full: LRun[];
  calls: number; running: LRun[]; failed: LRun[]; person: LRun[]; bad: Record<string, number>; asked: number;
  handed: number; answered: number; out: (Outage | undefined)[]; today: boolean;
};
type Slot = { b: HTMLButtonElement; t: HTMLElement; p: HTMLElement; s: HTMLElement; r: LRun | null;
  ch?: TChat | null };

const FONT = '500 12.5px "Mona Sans Variable"';
const num = (n: number) => Math.round(n).toLocaleString("en-IN");
const sec = (s: number) => (s < 9.95 ? s.toFixed(1) : String(Math.round(s))) + "\u00a0s";
const clock = (t: number, s = 1) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit",
  minute: "2-digit", ...(s ? { second: "2-digit" } : {}), hour12: false });
const many = (n: number, w: string) => `${num(n)} ${w}${n === 1 ? "" : "s"}`;
const total = <T>(l: T[], f: (x: T) => number) => l.reduce((a, x) => a + f(x), 0);
const and = (l: string[]) => (l.length > 1 ? l.slice(0, -1).join(", ") + " and " + l[l.length - 1] : l[0] || "");
const middle = (l: number[]) => {
  if (!l.length) return 0;
  const s = [...l].sort((a, b) => a - b);
  return s[Math.floor((s.length - 1) / 2)];
};
const partName = (p: string) => nameOf(p);
const cap1 = (s: string) => s[0].toUpperCase() + s.slice(1);
const SETTLED_NOT = new Set(["trouble"]);
// the stretch of time every graph shows, and how long one column of it is
const RANGES: [string, number, number, string][] = [["Last 10 minutes", 600, 60, "in the last 10 minutes"],
  ["Last hour", 3600, 300, "in the last hour"], ["Today", 0, 900, "today"]];
// what HiveMind does when none of a part's models answers (models.toml)
const WITHOUT: Record<string, string> = { guard: "plain patterns check the message",
  intake: "the customer is asked to try again", lead: "a fixed, smallest plan runs",
  reconciler: "code lists the facts and the case goes to a person", comm: "a ready-made reply is sent",
  ticket: "code writes the summary", store: "the note stays unread", delivery: "the note stays unread",
  media: "the photo counts neither way", reviewer: "a person decides" };
const LINE = "#245c4d", MIST = "#a9c8ba", MILK = "#fffdf7", GOLD = "#f7b52c", MINT = "#7fc4a8", RED1 = "#f2553d",
  DARK = "#10392d";
const FIVE = 5;

export function makeLive(sh: Shared): LiveSide {
  const { $, el, hex, calm, gl, paper, HONEY, RED } = sh;
  let on = false, T = Date.now() / 1000, sel = "", range = 0, testing = false, card: Card | null = null;
  let focus: { r: LRun | null; at?: number } | null = null, S: Numbers | null = null;
  let cv: (HTMLCanvasElement & { texts?: () => unknown }) | null = null, cx = null as unknown as CanvasRenderingContext2D;
  let F: DOMRect | null = null, W = 1, H = 1, lastTick = 0, texts: [string, number, number, number, number][] = [];
  let asList = false;
  // the moment pointed at: `at` where the line stands, `a` to `b` the stretch the words are about (one chat, one
  // column, or a second). u0, u1: the chats it covers, when the graph runs by chats. old: a chat of the last test
  let look: Look | null = null, whole = false;
  const marked = () => look || (card && card.ch ? card.look || null : null);

  // ---- what is shown, from the feed
  let R: Results = sh.feed().results, LIMIT: Record<Tier, number> = R.limits;
  let tests: TChat[] = [], runs: LRun[] = [], outages: Outage[] = [], models: Models = modelsOf({});
  const seenOut = makeOutages();
  let DAY = 0;
  function read() {
    const f = sh.feed();
    R = f.results;
    LIMIT = R.limits;
    T = Date.now() / 1000;
    const day = new Date();
    day.setHours(0, 0, 0, 0);
    DAY = day.getTime() / 1000;
    const fresh = !!f.now?.running && (!f.now.at || T - Date.parse(f.now.at) / 1000 < 600);
    const runsOf = sh.chats().map(c => c.run).filter((r): r is Run => !!r);
    const out = (fresh ? f.now?.out : f.running?.out) || [];
    models = modelsOf(fresh ? f.now?.models : f.running?.models || f.now?.models, modelsSeen(runsOf, out));
    tests = testChats(sh.chats(), models);
    seenOut.seen(out, models, T);
    const going = fresh ? testGoing(f.now, T) : null;
    runs = fresh ? [...tests.flatMap(ch => ch.runs), ...(going ? [going] : [])]
      : ordinaryRuns(f.running, models, T);
    outages = [...(fresh ? seenOut.fromCalls(tests, models) : []), ...seenOut.all()];
    return fresh;
  }
  const MODELS = () => models.list, ASKS = () => models.asks;
  const short = (m: number) => MODELS()[m]?.[0] ?? "A model";
  const outOf = (m: number, t: number) => outages.find(o => o.m === m && o.a <= t && t < o.b);
  const outagesOf = (m: number) => outages.filter(o => o.m === m);
  const begun = (t: number) => runs.filter(r => r.a <= t), ended = (t: number) => runs.filter(r => r.b <= t),
    working = (t: number) => runs.filter(r => r.a <= t && t < r.b);
  const limitOf = (r: LRun) => (r.checks ? LIMIT.T2 : LIMIT.T1);

  // ---- the results. each one says what a scored chat adds to it: [right, counted], or nothing when it says nothing
  // about that chat
  const TESTS = () => tests,
    scored = () => (testing ? tests.filter(ch => ch.b <= T) : tests),
    flag = (k: string) => (ch: TChat): Res | null => (ch.run.m[k] ? [ch.run.m[k] === 1 ? 1 : 0, 1] : null),
    tally = (l: TChat[], f: (ch: TChat) => Res | null) => l.reduce<Res>((a, ch) => {
      const q = f(ch);
      return q ? [a[0] + q[0], a[1] + q[1]] : a;
    }, [0, 0]),
    sofar = () => (testing ? "so far" : "in the last test");
  const p95 = (l: number[]) => {
    const s = [...l].sort((a, b) => a - b);
    return s.length ? s[Math.min(s.length - 1, Math.floor(0.95 * s.length))] : 0;
  };
  const share1 = (ch: TChat) => (ch.run.s ?? 0) / LIMIT[ch.run.tier], late1 = (ch: TChat) => share1(ch) > 1;
  const PARTS5: [string, string][] = [["payment", "payment"], ["inventory_store", "store"], ["risk", "risk"],
    ["delivery", "delivery"], ["media", "media"]];
  const needOf = (k: string) => R.parts_pass[R.summary.capabilities[k]?.kind || "hybrid"] ?? 0.9;
  const partScore = () => PARTS5.map(([k, p]) => {
    const q = tally(S!.done, ch => (ch.run.part === k ? [ch.run.bad.includes("signal") ? 0 : 1, 1] : null)),
      need = needOf(k);
    return { p, need, ok: q[0], of: q[1], low: q[1] > 0 && q[0] / q[1] < need };
  });
  // a result in its two forms: a share that should stay high, or a count of faults that should stay at none
  const termOf = (id: string) => sh.metric(id)?.term || id;
  const wrongAt = (id: string) => S!.done.map((ch, i) => {
    const q = G[id].n(ch);
    return q && q[0] < q[1] ? i + 1 : 0;
  }).filter(Boolean);
  const missed = (id: string) => {
    const l = wrongAt(id);
    return !l.length ? "none wrong" : l.length < 3 ? `${l.length > 1 ? "chats" : "chat"} ${and(l.map(String))}`
      : `${l.length} wrong, the last was chat ${l[l.length - 1]}`;
  };
  type Spec = Partial<Graph> & Pick<Graph, "id">;
  const base = { al: 0, p: { x0: 0, x1: 1, y0: 0, y1: 1 }, to: { x0: 0, x1: 1, y0: 0, y1: 1 }, box: [0, 0, 1, 1],
    w: 1 } as Pick<Graph, "al" | "p" | "to" | "box" | "w">;
  const rate = (id: string, sub: string, say: string, more: Partial<Graph> = {}): Spec => ({
    id, res: 1, name: termOf(id), term: termOf(id), n: flag(id), live: 1,
    val: () => {
      const [a, b] = S!.res[id];
      return b ? `${num(a)} of ${num(b)}` : "none yet";
    },
    big: () => {
      const [a, b] = S!.res[id];
      return b ? [num(a), `of ${num(b)}`] : ["None", "yet"];
    },
    sub: () => (sel ? [] : [["", sub], ["", missed(id)]]),
    say: () => [say.replace("…", sofar()), passWords(R, id)].filter(Boolean).join(" "), need: R.pass[id],
    late: () => {
      const [a, b] = S!.res[id];
      return !!R.pass[id] && b > 0 && a / b < R.pass[id];
    },
    draw: shares, ...more,
  });
  const count = (id: string, sub: string, say: string, more: Partial<Graph> = {}) => rate(id, sub, say, {
    faults: 1, late: () => S!.res[id][0] < S!.res[id][1],
    val: () => {
      const [a, b] = S!.res[id];
      return b - a ? `${num(b - a)} of ${num(b)}` : "none";
    },
    big: () => {
      const [a, b] = S!.res[id];
      return b - a ? [num(b - a), `of ${num(b)}`] : ["None", b ? `of ${num(b)}` : ""];
    },
    draw: stairs, ...more,
  });

  // ---- the numbers at the moment T. `win`: only what ended in the stretch of time the graphs show
  const outNow = (m: number) => outOf(m, T),
    stateAt = (p: string, t: number) => {
      const a = ASKS()[p];
      if (!a || !a.length || !outOf(a[0], t)) return 0;
      return a.some(m => !outOf(m, t)) ? 1 : 2;
    },
    state = (p: string) => stateAt(p, T); // 0 fine, 1 on a backup, 2 no model left
  const since = (p: string) => Math.min(...ASKS()[p].map(outNow).filter((o): o is Outage => !!o).map(o => o.a));
  const spent = (l: LRun[]) => {
    const m: Record<string, Map<LRun, number>> = {};
    l.forEach(r => r.parts.forEach(([p, a, b]) => { (m[p] ||= new Map()).set(r, (m[p].get(r) || 0) + b - a); }));
    return m;
  };
  // seconds a part adds to an average message
  const adds = (l: LRun[]) => {
    const m = spent(l), o: Record<string, number> = {};
    for (const p in m) o[p] = total([...m[p].values()], x => x) / l.length;
    return o;
  };
  const through = (l: LRun[]) => {
    const o: Record<string, number> = {};
    l.forEach(r => new Set(r.parts.map(x => x[0])).forEach(p => { o[p] = (o[p] || 0) + 1; }));
    return o;
  };
  const byAi = (l: LRun[], k: "bad" | "n") => {
    const o: Record<string, number> = {};
    l.forEach(r => Object.entries(r.ai).forEach(([p, a]) => { if (a[k]) o[p] = (o[p] || 0) + a[k]; }));
    return o;
  };
  const from = () => (testing ? (tests.length ? tests[0].a - 1 : T - 600) : range === 2 ? DAY
    : T - RANGES[range][1]);
  function numbers(): Numbers {
    const all = ended(T), hour = testing ? all : all.filter(r => r.b > T - 3600), done1 = scored(),
      win = all.filter(r => r.b > from()), fine = win.filter(r => !r.failed), today = all.filter(r => r.b > DAY);
    return {
      done: done1, res: Object.fromEntries(RESULTS.map(g => [g.id, tally(done1, g.n)])), all, hour, win,
      quick: fine.filter(r => !r.checks), full: fine.filter(r => r.checks),
      calls: testing ? total(done1, ch => ch.calls) : total(today, r => r.calls), running: working(T),
      failed: win.filter(r => r.failed), person: win.filter(r => r.person && !r.failed), bad: byAi(win, "bad"),
      asked: total(win, r => total(Object.values(r.ai), a => a.n)),
      handed: today.filter(r => r.person && !r.failed).length,
      answered: today.filter(r => !r.person && !SETTLED_NOT.has(r.kind) && !r.failed).length,
      out: MODELS().map((_, m) => outNow(m)), today: !!sh.feed().running,
    };
  }
  const usual = (l: LRun[]) => middle(l.map(r => r.s)), badSum = () => total(Object.values(S!.bad), x => x),
    outs = () => S!.out.map((x, m) => (x ? ([m, x] as [number, Outage]) : null)).filter((x): x is [number, Outage] => !!x),
    when = () => (testing ? "in this test" : RANGES[range][3]),
    itself = () => S!.win.length - S!.failed.length - S!.person.length;

  // ---- the graphs: each one's name, its number, the line under it, its sentence when it is big, what is shared out
  const overLimit = () => {
    const n = testing ? S!.done.filter(late1).length : answers().filter(r => r.s > limitOf(r)).length,
      of = testing ? S!.done.length : answers().length;
    return `${n || "none"} of ${of} went over the limit`;
  };
  const speedNow = () => p95(S!.done.filter(ch => ch.run.tier === "T1").map(ch => ch.run.s ?? 0)),
    answers = () => [...S!.quick, ...S!.full],
    every = () => ["five chats", "minute", "5 minutes", "15 minutes"][testing ? 0 : range + 1];
  const RESULTS: Graph[] = ([
    rate("success", "", "chats … had every single check right. One wrong check makes the whole chat count as wrong.",
      { sub: () => (sel ? [] : [["", "chats with every check right"]]) }),
    rate("routing", "the right kind of problem", "chats … opened one case, of the right kind, on the right order."),
    rate("args", "the order the customer meant", "chats … kept to the order the customer meant."),
    count("policy", "chats that broke a rule",
      "chats … broke a rule: about money, about cancelling, or by acting on another order."),
    rate("parts", "found the proof it should", "times …, the part that should find the proof found it. The white marks "
      + "are the pass marks.", { n: ch => (ch.run.part ? [ch.run.bad.includes("signal") ? 0 : 1, 1] : null),
      late: () => partScore().some(p => p.low), draw: bars, live: 0,
      per: () => Object.fromEntries(partScore().filter(p => p.of).map(p => [p.p, p.ok / p.of])),
      hive: "Times each part found its proof", text: v => `${Math.round(v * 100)}%` }),
    rate("selection", "checks the case could use", "checks it planned … were ones the case could use. A red chat had "
      + "one too many: that costs time, and makes no answer wrong.", { n: ch => (ch.n[0] ? [ch.n[1], ch.n[0]] : null) }),
    rate("execution", "checks that ran to the end", "checks … ran to the end, with no error and no timeout.",
      { n: ch => (ch.n[2] ? [ch.n[3], ch.n[2]] : null) }),
    count("duplicate", "chats that ran a check twice", "chats … ran the same check twice."),
    rate("ticket", "tickets with nothing missing", "chats … gave a person a ticket with nothing missing, or rightly "
      + "gave none."),
    rate("evidence", "facts with real proof", "chats … had real proof behind every fact that was passed on."),
    count("early", "early mistakes that reached the end", "early mistakes … went on to a wrong payment or a wrong "
      + "decision. The others were caught on the way.",
      { n: ch => (ch.run.early ? [ch.run.early === 2 ? 0 : 1, 1] : null) }),
    rate("tokens", "text the AI read and wrote, chat by chat", "is how much text the AI models read and write for one "
      + "chat …, on average.", { n: ch => [ch.tok, 1],
      val: () => num(S!.res.tokens[0] / Math.max(1, S!.res.tokens[1])),
      big: () => [num(S!.res.tokens[0] / Math.max(1, S!.res.tokens[1])), "a chat"], draw: heights }),
  ] as Spec[]).map(g => ({ ...base, ...g } as Graph));
  const GRAPHS: Graph[] = [...RESULTS, ...([
    { id: "speed", name: () => (testing ? "Speed (p95)" : "Answers usually take"), term: "Speed",
      val: () => (testing ? `${speedNow().toFixed(1)}\u00a0s` : answers().length ? sec(usual(answers())) : "none yet"),
      late: () => testing && speedNow() > LIMIT.T1,
      sub: () => (sel ? [["dot", testing ? "a chat" : "a message"], ["line", "the most it may take"]]
        : [["", testing ? "1 in 20 quick answers is slower" : when()], ["", overLimit()]]),
      big: () => (testing ? [speedNow().toFixed(1), "seconds"] : answers().length
        ? [usual(answers()).toFixed(1), "seconds"] : ["None", "yet"]),
      say: () => {
        const l = testing ? S!.done : answers(),
          rest = `${cap1(overLimit())}: ${LIMIT.T1} s for a quick answer, ${LIMIT.T2} s for an investigation.`;
        return testing ? `19 of 20 quick answers were faster than this; it has to be ${LIMIT.T1} or less. ${rest}`
          : l.length ? `is the usual time of an answer ${when()}. ${rest}` : `No answer ${when()}.`;
      },
      per: () => adds(S!.win), hive: "Seconds each part adds, on average", text: sec, draw: speeds, n: () => null },
    { id: "msgs", name: "Messages", term: "Messages", val: () => num(S!.win.length),
      sub: () => [["a", `${itself()} answered`], ["p", `${S!.person.length} to a person`],
        ["r", `${S!.failed.length} ${sel ? "no answer" : "none"}`]],
      big: () => [num(S!.win.length)],
      say: () => `${S!.win.length === 1 ? "message" : "messages"} ${when()}. HiveMind answered ${itself()} itself, `
        + `${S!.person.length} went to a person, and ${S!.failed.length || "none"} got no answer.`,
      per: () => through(S!.win), hive: "Messages each part worked on", text: num, draw: columns, n: () => null,
      items: () => S!.win.map((r): [number, number, number] => [r.b, r.failed ? 2 : r.person ? 1 : 0, 1]) },
    { id: "errors", name: "AI calls that failed", term: "AI calls that failed", val: () => num(badSum()),
      late: () => badSum(), sub: () => [["", `every ${every()}`]],
      big: () => [num(badSum()), testing ? "" : `of ${num(S!.asked)}`],
      say: () => (badSum() ? `AI calls got no answer from any model ${when()}. Then plain code or a person takes over, `
        + "or the customer is asked to try again." : `Every AI call got its answer ${when()}. A call that a backup `
        + "model saves does not count as failed."),
      per: () => S!.bad, hive: "Failed calls by part", red: 1, text: num, draw: columns, n: () => null,
      items: () => S!.win.flatMap(r => failsOf(r).map((t): [number, number, number] => [t, 2, 1])) },
    { id: "models", name: "AI models", term: "AI models",
      val: () => (outs().length ? `${outs().length} of ${MODELS().length} out` : "all answering"),
      late: () => outs().length, words: 1,
      sub: () => {
        const o = outs().sort((a, b) => a[1].b - b[1].b)[0];
        return o ? [["", testing || !Number.isFinite(o[1].b) ? `${short(o[0])} is out`
          : `${short(o[0])} is back in ${Math.max(1, Math.ceil(o[1].b - T))} s`]] : sel ? [["tick", "at work"],
          ["r", "out"]] : [];
      },
      big: () => [outs().length ? `${outs().length} of ${MODELS().length} out` : "All answering"],
      say: () => (outs().length ? outs().map(([m, x]) => `${short(m)} ${x.why}.`).join(" ")
        : "No model is resting or at its free limit. When one is, the next in line takes its work."),
      live: 1, draw: lanes, n: () => null },
  ] as Spec[]).map(g => ({ ...base, ...g } as Graph))];
  const WALL = ["routing", "args", "policy", "speed"];
  // a small graph of the wall: no strip of chats under it, the big one has it
  const bare = (g: Graph) => !sel && g.id !== "success" && byChat(g);
  GRAPHS.forEach(g => { g.p = { x0: 0, x1: 1, y0: 0, y1: 1 }; g.to = { ...g.p }; });
  const G: Record<string, Graph> = Object.fromEntries(GRAPHS.map(g => [g.id, g])), row = () => G[sel];
  // when each failed call was: when it started, or one after the other from its part's place in the message
  const failsOf = (r: LRun) => (r.fails ||= Object.entries(r.ai).flatMap(([p, a]) => {
    const s = r.spans.find(x => x[0] === p) || [p, r.a, r.b];
    return Array.from({ length: a.bad }, (_, i) => Math.min(r.b, a.at[i] ?? s[1] + i * 0.4));
  }));
  // the message in focus: pointed at, or open on the paper
  const one = () => (focus ? focus.r : card && card.r) || null;
  let split: (HTMLElement & { key?: string }) | null = null; // under a big graph's words: its number, shared out
  function build() {
    const f = $("field");
    f.replaceChildren();
    cv = el("canvas");
    cv.id = "chart";
    cv.texts = () => texts;
    cx = cv.getContext("2d")!;
    f.tabIndex = -1;
    f.setAttribute("role", "group");
    f.setAttribute("aria-label", "The graphs");
    f.append(cv);
    split = el("div");
    split.id = "split";
    $("head").append(split);
    GRAPHS.forEach(g => {
      const c = (g.card = el("section", "card")), b = (g.b = el("button", "name"));
      c.dataset.id = g.id;
      b.append(el("span", "", typeof g.name === "function" ? g.name() : g.name), el("b"));
      (b.lastChild as HTMLElement).append(document.createTextNode(""), el("i"));
      g.s = el("p", "sub");
      c.append(b, g.s);
      b.onclick = () => pick(g.id);
      b.title = "Make it big";
      // the same moment with the keyboard: left and right step through the columns
      if (g.draw !== bars)
        b.onkeydown = e => {
          const d = ({ ArrowLeft: -1, ArrowRight: 1 } as Record<string, number>)[e.key];
          if (!d) return;
          e.preventDefault();
          stepKey(g, d);
        };
      b.onblur = () => {
        if (look) {
          look = null;
          $("tip").hidden = true;
        }
      };
      if (g.id === "success") {
        g.why = el("div", "split");
        c.append(g.why);
      }
      g.key = null;
      f.append(c);
    });
    cv.onpointermove = point;
    cv.onpointerleave = () => {
      look = focus = null;
      $("tip").hidden = true;
    };
    cv.onclick = e => {
      const h = under(e);
      if (!h) return;
      if (look && look.chat) openChat(look.chat, e.clientX, e.clientY);
      else if (h.r) openRun(h.r, e.clientX, e.clientY);
      else if (!sel) pick(h.g.id);
    };
  }
  // ---- where everything goes: the first result over the whole width, four small ones under it; or one graph big.
  // the words stand on the left
  let x2 = 0;
  function layout(first?: boolean | "glide") {
    if (!on || !cv) return;
    F = $("field").getBoundingClientRect();
    W = F.width;
    H = F.height;
    const narrow = W < 820, g4 = narrow ? 18 : 40, w = (W - 3 * g4) / 4, left = Math.max(w, narrow ? 212 : 236),
      at: Record<string, [number, number, number, number]> = {};
    x2 = left + g4;
    if (!sel) {
      const h0 = H * 0.55, y = h0 + (innerHeight < 780 ? 28 : 44);
      at.success = [0, 0, W, h0];
      WALL.forEach((id, i) => { at[id] = [i * (w + g4), y, w, H - y]; });
    } else {
      const s = $("head").style, st = $("stage").getBoundingClientRect();
      at[sel] = [x2, 0, W - x2, H];
      s.left = F.left - st.left + "px";
      s.top = F.top - st.top + "px";
      s.width = left + "px";
      s.height = H + "px";
    }
    const r = Math.min(devicePixelRatio || 1, 2), wide = W + 20;
    cv.style.width = wide + "px";
    if (cv.width !== Math.round(wide * r) || cv.height !== Math.round(H * r)) {
      cv.width = Math.round(wide * r);
      cv.height = Math.round(H * r);
    }
    cx.setTransform(r, 0, 0, r, 0, 0);
    GRAPHS.forEach(g => {
      const q = at[g.id];
      g.on = !!q;
      g.card.classList.toggle("off", !q);
      g.card.classList.toggle("big", !!q && !!sel);
      g.card.classList.toggle("res", !!g.res);
      if (!q) return;
      const st = g.card.style, lead = g.id === "success" && !sel;
      st.left = q[0] + "px";
      st.top = q[1] + "px";
      st.width = (lead ? left : q[2]) + "px";
      st.height = q[3] + "px";
      g.box = q;
      g.w = q[2];
      g.card.classList.toggle("thin", q[2] < 330);
      g.card.classList.toggle("slim", q[2] < 200);
      g.card.classList.toggle("lead", lead);
    });
    words(true);
    GRAPHS.forEach(g => { if (g.on) plot(g, first === "glide"); });
  }
  // the room inside a graph's card that is left for drawing, under its words
  const LEFT = (g: Graph) => (g.draw === shares ? 42 : g.draw === heights ? 48 : g.draw === speeds ? 36 : 24),
    names = (g: Graph, h: number) => ((g.over = g.w < 290 && h / Math.max(1, MODELS().length) > 21) || g.w < 200 ? 0
      : g.w < 520 ? 136 : 300); // in a narrow graph a model's name stands over its line, when there is room for that
  const headOf = (g: Graph) => (sel ? 0 : g.b.offsetHeight) + g.s.offsetHeight;
  function plot(g: Graph, glide: boolean) {
    const [x, y, w, h] = g.box, own = headOf(g), lead = !sel && g.id === "success",
      head = lead ? 0 : !sel ? Math.max(...WALL.map(id => headOf(G[id]))) : own, was = g.al > 0.5,
      stripped = g.draw === shares || g.draw === stairs;
    g.head = own;
    g.to = { x0: (lead ? x2 : x) + (g.draw === bars ? 0 : g.id === "models" ? names(g, h - head - 29) : LEFT(g)),
      x1: x + w - (g.id === "models" && w > 520 ? 92 : 5), y0: y + head + (sel || lead ? 24 : 18),
      y1: y + h - (g.draw === bars ? 0 : stripped && !bare(g) ? 27 : 20) };
    if (!glide || calm || !was) g.p = { ...g.to };
  }

  // ---- a graph runs by chats while a test runs, each chat one step wide, so a long wait takes no room; and by the
  // clock with ordinary chats
  const byChat = (g: Graph) => testing || !!g.res;
  function stepAt(t: number) {
    const l = TESTS();
    let lo = 0, hi = l.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (l[m].b <= t) lo = m + 1;
      else hi = m;
    }
    if (lo === l.length) return lo;
    const a = Math.max(lo ? l[lo - 1].b : 0, l[lo].a - 2);
    return lo + Math.max(0, Math.min(1, (t - a) / (l[lo].b - a)));
  }
  const spanOf = (g: Graph): [number, number] => (byChat(g) ? [0, Math.max(1, testing ? stepAt(T) : TESTS().length)]
    : [from(), T]);
  const XU = (g: Graph, u: number) => {
      const [a, b] = spanOf(g);
      return g.p.x1 - ((b - u) / (b - a)) * (g.p.x1 - g.p.x0);
    },
    X = (g: Graph, t: number) => XU(g, byChat(g) ? stepAt(t) : t),
    unitAt = (g: Graph, x: number) => {
      const [a, b] = spanOf(g);
      return b - ((g.p.x1 - x) / (g.p.x1 - g.p.x0)) * (b - a);
    };
  const chatLook = (i: number): Look => {
    const ch = TESTS()[i];
    return { a: ch.a, b: ch.b, at: ch.b, chat: ch, u0: i, u1: i + 1, name: `chat ${i + 1}`, old: !testing };
  };
  // a column's whole stretch: five chats, or minutes
  function column(t: number): Look {
    if (testing) {
      const l = TESTS(), top = l.length - 1, i = Math.floor(Math.min(top, Math.floor(stepAt(t))) / FIVE) * FIVE,
        j = Math.min(i + FIVE - 1, top, Math.floor(stepAt(T)));
      return { a: l[i].a, b: Math.min(T, l[j].b), at: t, u0: i, u1: j + 1,
        name: i === j ? `chat ${i + 1}` : `chats ${i + 1} to ${j + 1}` };
    }
    const w = RANGES[range][2], a = Math.floor(t / w) * w, b = Math.min(T, a + w - 0.01);
    return { a, b, at: t, name: range ? `${clock(a, 0)} to ${clock(Math.min(T, b + 0.02), 0)}` : clock(a, 0) };
  }
  // the same moments with the keyboard: left and right step from chat to chat, or from column to column
  function stepKey(g: Graph, d: number) {
    const none = () => {
      look = null;
      $("tip").hidden = true;
    };
    if (byChat(g)) {
      const n = scored().length, k = g.draw === columns ? FIVE : 1, top = Math.floor((n - 1) / k),
        i = look && look.u0 != null ? Math.floor(look.u0 / k) + d : d < 0 ? top : top + 1;
      if (!n || i > top) return none();
      if (k > 1) {
        look = column(TESTS()[Math.max(0, i) * k].a + 0.5);
        momentTip(g);
      } else {
        look = chatLook(Math.max(0, i));
        chatTip(g);
      }
      return;
    }
    const w = RANGES[range][2], m = Math.floor((look ? look.a : T) / w) * w + (look || d < 0 ? d * w : 0);
    if (m > T || (!look && d > 0)) return none();
    look = column(Math.max(m, Math.floor(from() / w) * w));
    momentTip(g);
  }

  // ---- the paper: how it is now, in words; the messages being answered; today's plain numbers
  const pace = () => {
    const l = S!.done.slice(-20), d = l.slice(1).map((ch, i) => ch.b - l[i].b);
    return d.length ? Math.round(middle(d)) : 0;
  };
  // how the system runs, in one line. red when a model is out, or when calls fail close together
  const lately = () => {
    const l = TESTS(), a = testing ? (l.length ? l[Math.max(0, S!.done.length - 5)].a : T) : T - 120;
    return total(begun(T), r => failsOf(r).filter(t => t >= a && t <= T).length);
  };
  function health(): { red?: 1; to: string; big: string; say: string } {
    const o = outs(), out0 = S!.out[0], out1 = S!.out[1], n = lately(), before = total(S!.all, r => failsOf(r).length),
      span1 = testing ? "the last 5 chats" : "the last 2 minutes",
      wait = (x: Outage) => (testing || !Number.isFinite(x.b) ? "" : ` ${o.length > 1 && out0 && out1 ? "The first"
        : "It"} is asked again in ${Math.max(1, Math.ceil(x.b - T))}\u00a0s.`);
    if (!testing && !sh.feed().running) return { to: "models", big: "Not followed now", say: "" };
    const reads = ASKS().intake || [];
    const both = reads.length > 1 && reads.slice(0, 2).every(m => S!.out[m]);
    if (both && out0 && out1) return { red: 1, to: "models", big: "Can’t answer", say: "Both AI models that read "
      + `messages have stopped, so customers are asked to try again.${wait(out0.b < out1.b ? out0 : out1)}` };
    if (o.length) return { red: 1, to: "models", big: "An AI model has stopped",
      say: `${short(o[0][0])} ${o[0][1].why}. Its backup does the work.${wait(o[0][1])}` };
    if (n > 2) return { red: 1, to: "errors", big: "AI calls are failing", say: `${n} got no answer in ${span1}.` };
    return { to: before ? "errors" : "models", big: "Running well", say: `No AI model has stopped. ${n
      ? `${many(n, "AI call")} failed in ${span1}.` : before ? `${many(before, "AI call")} failed earlier `
        + `${testing ? "in this test" : "today"}.` : ""}` };
  }
  function status() {
    const f = sh.feed(), days = daysOf(tests.map(ch => ch.run.at));
    if (testing) return { big: "Testing", say: f.now && f.now.done >= f.now.of ? "That was the last chat of this test."
      : pace() ? `A new result comes about every ${pace()} seconds.` : "The first result comes after the first chat." };
    const lastTest = days ? `The results are from the last test, ${days}.` : "No test has run yet.";
    return { big: "No test running", say: f.running ? `${lastTest} The speed is from now.` : lastTest };
  }
  const set = (e: Node | null, t: string | number) => {
    if (e && e.textContent !== String(t)) e.textContent = String(t);
  };
  let slots: Slot[] = [], facts1: Record<string, HTMLElement> = {};
  const RIGHT = ["success", "routing", "args", "policy", "parts", "selection", "execution", "duplicate", "ticket",
    "evidence", "early"], RUNS = ["speed", "tokens", "msgs", "errors", "models"];
  // the ordinary chats need the panel key, as the live map does; a wrong or missing one says so here
  function keyLine() {
    const f = sh.feed();
    if (testing || f.running || !f.why) return null;
    const box = el("form", "keyline"), i = el("input"), b = el("button", "link", "Show ordinary chats");
    i.type = "password";
    i.autocomplete = "off";
    i.placeholder = "Panel key";
    i.setAttribute("aria-label", "The panel key");
    box.append(el("p", "", f.why === "unreachable" ? "HiveMind’s service does not answer, so ordinary chats are not "
      + "shown." : `${f.why === "wrong key" ? "That panel key was refused. " : ""}Ordinary chats need the panel key `
      + "(HM_PANEL_KEY in .env)."));
    if (f.why !== "unreachable") box.append(i, b);
    box.onsubmit = e => {
      e.preventDefault();
      if (!i.value.trim()) return;
      sh.setKey(i.value.trim());
      i.value = "";
    };
    return box;
  }
  function paperIn() {
    const n = $("now");
    n.hidden = false;
    n.replaceChildren();
    facts1 = {};
    slots = [];
    const links = el("div"), all = el("button", "link", whole ? "Back to now" : "All metrics"),
      lst = el("button", "link", asList ? "Back to the graphs" : "See as a list");
    links.id = "links";
    all.onclick = () => {
      whole = !whole;
      paperIn();
      words();
      ($("links").firstChild as HTMLElement).focus({ preventScroll: true });
    };
    lst.onclick = () => {
      toggleList();
      ($("links").lastChild as HTMLElement).focus({ preventScroll: true });
    };
    lst.id = "list2";
    links.append(all, lst);
    $("rest").hidden = whole;
    if (whole) {
      n.append(links, ...every1());
      return;
    }
    const st = el("div"), h = el("button"), l = el("ol"), hw = el("span");
    st.id = "state";
    st.append(el("p", "state"));
    if (testing) {
      const p = el("div"), u = el("u");
      p.id = "prog";
      u.append(el("i"));
      p.append(el("span"), u);
      st.append(p);
    }
    st.append(el("p"));
    l.id = "runs";
    h.id = "health";
    hw.append(el("strong"), el("small"));
    h.append(hex(""), hw);
    h.onclick = () => pick(health().to);
    slots = Array.from({ length: 3 }, () => {
      const li = el("li"), b = el("button"), w = el("span"), s = el("b");
      w.append(el("strong"), el("small"));
      b.append(hex(""), w, s);
      li.append(b);
      l.append(li);
      const o: Slot = { b, t: w.firstChild as HTMLElement, p: w.lastChild as HTMLElement, s, r: null };
      b.onclick = () => {
        const c = b.getBoundingClientRect();
        if (o.ch) openChat(o.ch, c.left + 8, c.top + 14);
        else if (o.r) openRun(o.r, c.left + 8, c.top + 14);
      };
      b.onpointerenter = b.onfocus = () => { focus = o.r && { r: o.r }; };
      b.onpointerleave = b.onblur = () => { focus = null; };
      return o;
    });
    const key = keyLine();
    // with no test running and no ordinary chats to follow, nothing is being answered that this page can see
    const seen = testing || !!sh.feed().running;
    n.append(st, h, ...(key ? [key] : []), ...(seen ? [el("h3", "", testing ? "Chat by chat" : "Being answered now"), l]
      : []), links);
  }
  // every metric by name with its number; each opens its own graph. one that goes wrong turns red
  function every1() {
    const box1 = (name: string, ids: string[], plain: [string, string][]) => {
      const d = el("div", "others");
      ids.forEach(id => {
        const b = el("button");
        b.append(el("span", "", G[id].term), hex(""), el("b"));
        b.onclick = () => pick(id);
        facts1[id] = b;
        d.append(b);
      });
      plain.forEach(([id, t]) => {
        const b = el("div");
        b.append(el("span", "", t), hex(""), el("b"));
        facts1[id] = b;
        d.append(b);
      });
      return [el("h3", "", name), d];
    };
    const notYet = ["passk", "approvals", "recovery", "tone"].filter(id => sh.metric(id)?.none).map(termOf);
    const note = el("p", "later", notYet.length ? `Not measured yet: ${and(notYet.map((t, i) => (i
      ? t[0].toLowerCase() + t.slice(1) : t)))}.` : "");
    const today = !testing && S!.today;
    return [...box1(testing ? "Is it right?" : "Is it right? From the last test", testing ? RIGHT : [...RIGHT, "tokens"],
      []), ...box1(testing ? "Is it running well?" : "Is it running well? Now", testing ? RUNS
      : RUNS.filter(x => x !== "tokens"), [...(today ? [["answered", "Answered by HiveMind today"], ["handed",
      "Handed to a person today"]] as [string, string][] : []), ...(testing || today ? [["calls", testing
      ? "AI calls" : "AI calls today"]] as [string, string][] : []), ["cost", "Cost"]]), note];
  }
  const spoilt = (id: string) => !!(G[id].late && G[id].late!());
  const where = (r: LRun) => {
    const p = [...new Set(r.spans.filter(s => s[1] <= T && T < s[2]).map(s => s[0]))];
    if (p.length) r.was = p.length > 1 ? `in ${p.length} parts at once` : partName(p[0]);
    return r.was || (r.going ? "starting" : partName("identity"));
  };
  function sheetNow() {
    if (whole) {
      [...RIGHT, ...RUNS].forEach(id => {
        const b = facts1[id];
        if (!b) return;
        set(b.lastChild, G[id].val());
        b.classList.toggle("bad", spoilt(id));
        b.setAttribute("aria-current", String(sel === id));
      });
      if (facts1.answered) {
        set(facts1.answered.lastChild, num(S!.answered));
        set(facts1.handed.lastChild, num(S!.handed));
      }
      // the day's calls as the service's limit counts them (a restart clears it), else as the answers add up
      const cap = !testing && sh.feed().running?.calls_today;
      if (facts1.calls) {
        set(facts1.calls.lastChild, cap ? `${num(cap[0])} of ${num(cap[1])}` : num(S!.calls));
        facts1.calls.classList.toggle("bad", !!cap && cap[0] >= cap[1]);
      }
      if (facts1.cost) set(facts1.cost.lastChild, "₹0");
      return;
    }
    const s = status(), e = root("state"), h = root("health"), w = health();
    if (!e || !h) return;
    set(e.firstChild, s.big);
    set(e.lastChild, s.say);
    h.classList.toggle("red", !!w.red);
    set(h.lastChild!.firstChild, w.big);
    set(h.lastChild!.lastChild, w.say);
    if (testing) {
      const bar = root("prog"), f = sh.feed(), of = f.now?.of || R.plan.length || TESTS().length;
      if (bar) {
        set(bar.firstChild, `Chat ${Math.min(of, (f.now?.done ?? S!.done.length) + 1)} of ${of}`);
        (bar.lastChild!.firstChild as HTMLElement).style.width = (S!.done.length / Math.max(1, of)) * 100 + "%";
      }
      const r = S!.running[0], l = S!.done.slice(-2).reverse(),
        put = (o: Slot, t: string, p: string, s1?: string) => {
          set(o.t, t);
          set(o.p, p);
          set(o.s, s1 || "");
        };
      slots.forEach((o, i) => {
        const ch = i ? l[i - 1] : null;
        o.r = i ? null : r || null;
        o.ch = ch || null;
        const any = o.r || o.ch;
        o.b.disabled = !any || (!!o.r && !o.ch && o.r.going);
        o.b.classList.toggle("free", !any);
        o.b.classList.toggle("wrong", !!ch && !ch.run.ok);
        if (ch) put(o, ch.c.title, ch.run.ok ? "Right" : `Wrong: ${ch.run.wrong?.fall || "wrong"}`);
        else if (i) put(o, "", "");
        else if (r) put(o, r.title || "A message", where(r), `${Math.floor(T - r.a)} s`);
        else put(o, "Next message", f.now && f.now.done >= f.now.of ? "none left in this test"
          : "the customer is writing");
      });
      return;
    }
    slots.forEach((o, i) => {
      const r = S!.running[i] || null;
      if (o.r !== r) {
        if (focus && focus.r === o.r) focus = null;
        o.r = r;
        o.b.disabled = !r || r.going;
        o.b.classList.toggle("free", !r);
      }
      set(o.t, r ? "A message" : i || S!.running.length ? "" : sh.feed().running ? "Waiting for a message" : "");
      set(o.p, r ? where(r) : "");
      set(o.s, r ? `${Math.floor(T - r.a)} s` : "");
    });
  }
  const root = (id: string) => document.getElementById(id);
  // each wrong chat once, under its most serious failed check; five lines at most, the rest together
  const reasons = () => {
    const n = new Map<string, number>();
    S!.done.forEach(ch => {
      if (!ch.run.ok) {
        const k = ch.run.wrong?.group || "Other problems";
        n.set(k, (n.get(k) || 0) + 1);
      }
    });
    const l = [...n].map(([k, c]): [number, string] => [c, k]).sort((a, b) => b[0] - a[0]);
    return l.length > 5 ? [...l.slice(0, 4), [l.slice(4).reduce((a, x) => a + x[0], 0), "Other problems"]] as
      [number, string][] : l;
  };
  function shareOut(e: (HTMLElement & { key?: string }) | null | undefined, m: Graph) {
    if (!e) return;
    if (m.id === "success") {
      const l = reasons(), k = JSON.stringify(l);
      if (e.key === k) return;
      e.key = k;
      e.replaceChildren(el("h3", "", l.length ? "What went wrong" : "No chat was wrong"));
      l.forEach(([n, a]) => {
        const d = el("div", "cause");
        d.append(el("b", "", n), el("span", "", a));
        e.append(d);
      });
      return;
    }
    if (!m.per || m.draw === bars || m.id === "msgs") {
      if (e.key) {
        e.key = "";
        e.replaceChildren();
      }
      return;
    }
    const v = m.per(), text = m.text || num, l = Object.keys(v).filter(p => v[p] > 0).sort((a, b) => v[b] - v[a])
      .slice(0, text === num ? 9 : 6), k = m.id + l.map(p => p + text(v[p])).join();
    if (e.key === k) return;
    e.key = k;
    e.replaceChildren();
    if (!l.length) return;
    e.append(el("h3", "", m.hive || ""));
    l.forEach(p => {
      const b = el("button"), u = el("u"), i = el("i");
      i.style.width = (v[p] / v[l[0]]) * 100 + "%";
      if (m.red) i.className = "red";
      u.append(i);
      b.append(el("span", "", partName(p)), el("b", "", text(v[p])), u);
      b.onclick = c => openPart(p, false, c.clientX, c.clientY);
      e.append(b);
    });
  }
  // the words of one graph when it is big, and the name and number over each graph
  function head(fresh?: boolean) {
    const m = row(), h = $("head");
    h.hidden = !m;
    $("back").hidden = !m;
    if (!m) return;
    const b = m.big(), big = $("big"), said = $("said");
    if (said.className) said.className = "";
    big.className = m.words ? "words" : "";
    big.classList.toggle("long", String(b[0]).length > 6 && !m.words);
    if (big.childNodes.length !== (b[1] ? 2 : 1)) {
      big.replaceChildren(document.createTextNode(""));
      if (b[1]) big.append(el("span"));
    }
    if (big.firstChild!.nodeValue !== String(b[0])) big.firstChild!.nodeValue = String(b[0]);
    if (b[1]) set(big.lastChild, b[1]);
    set($("say"), m.say());
    set($("term"), m.term);
    shareOut(split, m);
    if (fresh) {
      said.style.animation = "none";
      void said.offsetWidth;
      said.style.animation = "";
    }
  }
  function titles() {
    let moved1 = false;
    if (!sel) shareOut(G.success.why, G.success);
    GRAPHS.forEach(g => {
      if (!g.on) return;
      if (typeof g.name === "function") set(g.b.firstChild, g.name());
      const v = g.val(), k = v.match(/^(.+?)( of .+)$/), n = g.b.lastChild as HTMLElement;
      if (n.textContent !== v) {
        n.firstChild!.nodeValue = k ? k[1] : v;
        (n.lastChild as HTMLElement).textContent = k ? k[2] : "";
      }
      g.card.classList.toggle("late", !!(g.late && g.late()));
      const l = typeof g.sub === "function" ? g.sub() : g.sub, key = l.length + l.map(x => x[0]).join();
      if (g.key !== key) {
        g.key = key;
        g.s.replaceChildren(...l.map(([i, t]) => {
          const e = el("span");
          if (i) e.append(el("i", "key " + i));
          e.append(document.createTextNode(t));
          return e;
        }));
      } else l.forEach(([, t], i) => {
        const n1 = g.s.children[i].lastChild!;
        if (n1.nodeValue !== t) n1.nodeValue = t;
      });
      if (g.box && g.head != null && headOf(g) !== g.head) moved1 = true;
    });
    // the words took a line more or less: the drawing makes room
    if (moved1) GRAPHS.forEach(g => { if (g.on && g.box) plot(g, true); });
  }

  // ---- the graphs, drawn on one canvas so they can grow and move together
  const txt = (s: string, x: number, y: number, al: CanvasTextAlign = "left", c = MIST) => {
    cx.font = FONT;
    cx.textAlign = al;
    cx.textBaseline = "middle";
    cx.fillStyle = c;
    cx.fillText(s, x, y);
    if (cx.globalAlpha > 0.6) {
      const w = cx.measureText(s).width, l = al === "left" ? x : al === "right" ? x - w : x - w / 2;
      texts.push([s, l, l + w, y - 6, y + 6]);
    }
  };
  const rr = (x: number, y: number, w: number, h: number, r: number | number[]) => {
    cx.beginPath();
    cx.roundRect(x, y, w, h, r);
    cx.fill();
  };
  const line = (x0: number, x1: number, y: number, c: string, w = 1) => {
    cx.fillStyle = c;
    cx.fillRect(x0, Math.round(y) - (w > 1 ? w / 2 : 0), x1 - x0, w);
  };
  const eased = new Map<string, number>();
  let DT = 0.016, grown = 0; // grown: the columns stand; from then on a new one rises from nothing
  const ez = (k: string, v: number) => {
    let x = eased.get(k);
    if (x === undefined || calm) x = calm || k.startsWith("top") || !grown ? v : 0;
    x += (v - x) * Math.min(1, DT * 9);
    if (Math.abs(v - x) < 0.002) x = v;
    eased.set(k, x);
    return x;
  };
  function times(g: Graph, dy = 12) {
    if (byChat(g)) {
      const { x0, x1, y1 } = g.p, end = spanOf(g)[1], w = x1 - x0;
      if (dy === 12) line(x0, x1, y1, LINE);
      txt("chat 1", x0 - 2, y1 + dy);
      if (w > 520) {
        const s = [10, 20, 30, 50].find(k => end / k <= 4.9) || 100;
        for (let c = s; c < end - s * 0.35; c += s) txt(`chat ${c}`, XU(g, c - 0.5), y1 + dy, "center");
      }
      txt(testing ? "now" : `chat ${Math.round(end)}`, x1 + 4, y1 + dy, "right");
      return;
    }
    const { x0, x1, y1 } = g.p, [a, b] = spanOf(g), w = x1 - x0, n = w > 520 ? (range ? 4 : 5) : sel && w > 190 ? 2 : 1;
    line(x0, x1, y1, LINE);
    for (let i = 0; i <= n; i++) {
      const t = a + ((b - a) * i) / n;
      txt(i === n ? "now" : range ? clock(t, 0) : `${Math.round((b - t) / 60)} min${w < 110 ? "" : " ago"}`,
        i === n ? x1 + 4 : i ? x0 + (w * i) / n : x0 - 2, y1 + 12, i === n ? "right" : i ? "center" : "left");
    }
  }
  const cursor = (g: Graph) => {
    const lk = marked(), t = lk ? lk.at : focus && focus.at;
    if (t == null) return;
    if (lk && lk.u0 != null) {
      if (!byChat(g)) return;
      const a = XU(g, lk.u0), b = Math.max(a + 2, Math.min(g.p.x1, XU(g, lk.u1!)));
      cx.fillStyle = lk.chat ? "#ffffff66" : "#ffffff1f";
      cx.fillRect(a, g.p.y0 - 5, b - a, g.p.y1 - g.p.y0 + 5);
      return;
    }
    if (byChat(g)) return;
    if (lk && lk.b - lk.a > 20) {
      const a = Math.max(g.p.x0, X(g, lk.a)), b = Math.min(g.p.x1, X(g, lk.b));
      if (b - a > 4) {
        cx.fillStyle = "#ffffff1f";
        cx.fillRect(a, g.p.y0 - 6, b - a, g.p.y1 - g.p.y0 + 6);
        return;
      }
    }
    const x = X(g, t);
    if (x < g.p.x0 - 1 || x > g.p.x1 + 1) return;
    cx.fillStyle = "#fffdf7cc";
    cx.fillRect(Math.round(x), g.p.y0 - 5, 1, g.p.y1 - g.p.y0 + 5);
  };
  // under a result: every chat a small piece, right, wrong, or not counted. a chat just scored rings
  function strip(g: Graph) {
    if (bare(g)) return times(g);
    const { x0, x1, y1 } = g.p, end = spanOf(g)[1], w = (x1 - x0) / end, y = y1 + 3, h = 6, l = S!.done,
      gap = w > 5 ? 1.5 : w > 3 ? 0.8 : 0, bad: number[] = [];
    cx.fillStyle = "#0a2a20";
    cx.fillRect(x0, y, x1 - x0, h);
    l.forEach((ch, i) => {
      const q = g.n(ch), x = XU(g, i);
      if (q && q[0] < q[1]) return bad.push(x);
      cx.fillStyle = q ? "#d99a1f" : "#2a6350";
      cx.fillRect(x, y, Math.max(0.7, w - gap), h);
    });
    cx.fillStyle = RED1;
    bad.forEach(x => {
      const z = Math.max(3, w - gap);
      cx.fillRect(x + Math.min(0, w - z) / 2, y - 2, z, h + 4);
    });
    times(g, 17);
    if (!testing || calm || !l.length) return;
    const ch = l[l.length - 1], k = (T - ch.b) / 1.1, q = g.n(ch);
    if (k < 0 || k >= 1 || !q) return;
    const wrong1 = q[0] < q[1], al = cx.globalAlpha;
    cx.globalAlpha = al * (1 - k);
    cx.strokeStyle = wrong1 ? RED1 : "#ffd874";
    cx.lineWidth = wrong1 ? 2.5 : 1.5;
    cx.beginPath();
    cx.arc(Math.min(XU(g, l.length - 0.5), x1 - 3), y + h / 2, 3 + (wrong1 ? 30 : 13) * (1 - (1 - k) ** 3), 0, 7);
    cx.stroke();
    cx.globalAlpha = al;
  }
  const ball = (x: number, y: number, r: number, c: string) => {
    cx.fillStyle = DARK;
    cx.beginPath();
    cx.arc(x, y, r + 2, 0, 7);
    cx.fill();
    cx.fillStyle = c;
    cx.beginPath();
    cx.arc(x, y, r, 0, 7);
    cx.fill();
  };
  // the share that was right after each chat. it falls in red where a chat was wrong
  function shares(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, pts: [number, number][] = [];
    let ok = 0, of = 0, low = 1;
    S!.done.forEach((ch, i) => {
      const q = g.n(ch);
      if (q) {
        ok += q[0];
        of += q[1];
        if (of >= 8) low = Math.min(low, ok / of);
      }
      if (of) pts.push([i + 1, ok / of]);
    });
    const base1 = low >= 0.8 ? 0.8 : low >= 0.5 ? 0.5 : 0, floor = ez("top" + g.id, base1),
      Y = (v: number) => y1 - 2 - ((Math.max(floor, v) - floor) / (1 - floor)) * (y1 - 2 - y0),
      step = y1 - y0 < 60 ? 1 - base1 : base1 === 0.8 ? 0.1 : base1 ? 0.25 : 0.5;
    for (let v = 1; v > base1 - 0.01; v -= step) {
      cx.globalAlpha = g.al * 0.7;
      line(x0, x1, Y(v), LINE);
      cx.globalAlpha = g.al;
      txt(`${Math.round(v * 100)}%`, x0 - 7, Y(v), "right");
    }
    // the pass mark: a white line, named where there is room, on the side the result is not
    const ym = g.need ? Y(g.need) : -99,
      above = !g.need || g.need === 1 || !pts.length || pts[pts.length - 1][1] < g.need || ym + 22 > y1,
      named = !!g.need && (!!sel || g.id === "success"), yl = above ? ym - 11 : ym + 12;
    if (g.need) {
      line(x0, x1, ym, MILK, 1.5);
      if (named) {
        if (above && pts.length && pts[pts.length - 1][1] >= g.need)
          txt(`pass mark ${Math.round(g.need * 100)}%`, x0 + 6, yl, "left", MILK);
        else txt(`pass mark ${Math.round(g.need * 100)}%`, x1 + 4, yl, "right", MILK);
      }
    }
    cursor(g);
    if (pts.length) {
      const last = ez("end" + g.id, pts[pts.length - 1][1]),
        p: [number, number, number][] = pts.map(([u, v], i) => [XU(g, u), Y(i === pts.length - 1 ? last : v), v]);
      p.push([x1, p[p.length - 1][1], p[p.length - 1][2]]);
      cx.lineWidth = sel ? 2.5 : 2;
      cx.lineJoin = cx.lineCap = "round";
      cx.strokeStyle = GOLD;
      cx.beginPath();
      p.forEach(([x, y], i) => (i ? cx.lineTo(x, y) : cx.moveTo(x, y)));
      cx.stroke();
      cx.strokeStyle = RED1;
      cx.beginPath();
      p.forEach(([x, y, v], i) => {
        if (i && v < p[i - 1][2]) {
          cx.moveTo(p[i - 1][0], p[i - 1][1]);
          cx.lineTo(x, y);
        }
      });
      cx.stroke();
      ball(x1, p[p.length - 1][1], sel ? 5 : 4, "#ffd874");
      const v = p[p.length - 1][2], s = `${percent(v, g.need)}%`, nearl = p.filter(q => q[0] > x1 - 40).map(q => q[1]),
        up = Math.min(...nearl) - 14, under1 = Math.max(...nearl) + 16,
        // clear of the line's last stretch, and of the pass mark
        at = up < y0 - 8 || (g.need && (Math.abs(up - ym) < 9 || (named && Math.abs(up - yl) < 15))) ? under1 : up;
      txt(s, x1 + 4, at, "right", MILK);
      if (g.id === "success" && W >= 820) falls(g, Y, x1 + 4 - cx.measureText(s).width, at);
    }
    strip(g);
  }
  // at each fall of the first result: what went wrong there, in short. falls close together share one place, and stay
  // under the line's last percent, which starts at `px` and stands at `py`
  function falls(g: Graph, Y: (v: number) => number, px: number, py: number) {
    type Set1 = { xs: number[]; x: number; y: number; n: Map<string, number> };
    const sets: Set1[] = [];
    let ok = 0, last: Set1 | null = null;
    S!.done.forEach((ch, i) => {
      if (ch.run.ok) {
        ok++;
        return;
      }
      const x = XU(g, i + 1), y = Y(ok / (i + 1)), w = ch.run.wrong?.fall || "wrong",
        s = last && x - last.xs[0] < 74 ? last : null, k: Set1 = s || { xs: [], x, y: 0, n: new Map() };
      if (!s) sets.push(k);
      k.x = x;
      k.xs.push(x);
      k.y = Math.max(k.y, y);
      k.n.set(w, (k.n.get(w) || 0) + 1);
      last = k;
    });
    let right = -1e9, low = 0;
    sets.forEach(k => {
      const l = [...k.n].map(([w, n]) => (n > 1 ? `${n} × ${w}` : w));
      cx.font = FONT;
      const w = Math.max(...l.map(s => cx.measureText(s).width)),
        c = Math.max(g.p.x0 + w / 2 + 4, Math.min(g.p.x1 - w / 2, (k.xs[0] + k.x) / 2));
      let y = k.y + 17;
      if (c - w / 2 < right + 10) y = Math.max(y, low + 17);
      if (c + w / 2 > px - 6 && y < py + 16 && y + (l.length - 1) * 16 > py - 16) y = py + 17;
      l.forEach((s, i) => txt(s, c, y + i * 16, "center", "#ff9d88"));
      right = c + w / 2;
      low = y + (l.length - 1) * 16;
    });
  }
  // faults, counted up: it stays on the floor when all is well
  function stairs(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, [ok, of] = S!.res[g.id], most = of - ok, top = ez("top" + g.id, Math.max(4,
      most * 1.3)), Y = (v: number) => y1 - 2 - (v / top) * (y1 - 2 - y0),
      step = [2, 5, 10, 20].find(s => most / s <= 2) || 50;
    for (let v = 0; v <= (sel ? top + 0.01 : most); v += sel ? step : Math.max(1, most)) {
      cx.globalAlpha = g.al * 0.7;
      line(x0, x1, Y(v), LINE);
      cx.globalAlpha = g.al;
      txt(String(v), x0 - 7, Y(v), "right");
    }
    cursor(g);
    let n = 0, y = Y(0);
    cx.lineWidth = sel ? 2.5 : 2;
    cx.lineJoin = "round";
    cx.strokeStyle = GOLD;
    cx.beginPath();
    cx.moveTo(x0, y);
    S!.done.forEach((ch, i) => {
      const q = g.n(ch);
      if (!q || q[0] === q[1]) return;
      const x = XU(g, i + 1);
      cx.lineTo(x, y);
      cx.stroke();
      n++;
      cx.strokeStyle = RED1;
      cx.beginPath();
      cx.moveTo(x, y);
      y = Y(n === most ? ez("end" + g.id, n) : n);
      cx.lineTo(x, y);
    });
    cx.lineTo(x1, y);
    cx.stroke();
    ball(x1, y, sel ? 5 : 4, n ? RED1 : "#ffd874");
    strip(g);
  }
  // one bar a part, with its own pass mark
  function bars(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, l = partScore(), h = Math.min(sel ? 54 : 30, (y1 - y0) / l.length),
      slim = g.w < 200, xb = x0 + (sel ? 170 : slim ? 78 : 112), xe = x1 - (sel ? 180 : slim ? 0 : 54),
      th = Math.min(sel ? 20 : 10, h * 0.5);
    l.forEach((p, i) => {
      const y = y0 + (i + 0.5) * h, v = p.of ? ez("part" + p.p, p.ok / p.of) : 0, c = p.low ? "#ff9d88" : "#e6f0e8";
      txt(slim ? partName(p.p).split(" ")[0] : partName(p.p), x0, y, "left", c);
      cx.fillStyle = "#0a2a20";
      rr(xb, y - th / 2, xe - xb, th, 3);
      cx.fillStyle = p.low ? RED1 : GOLD;
      if (v > 0.01) rr(xb, y - th / 2, (xe - xb) * v, th, 3);
      cx.fillStyle = MILK;
      cx.fillRect(xb + (xe - xb) * p.need - 1, y - th / 2 - 3, 2, th + 6);
      if (!slim) txt(p.of ? `${p.ok} of ${p.of}${sel ? `, pass mark ${Math.round(p.need * 100)}%` : ""}` : "not yet",
        sel ? xe + 14 : x1 + 4, y, sel ? "left" : "right", c);
    });
  }
  // tokens: one column a chat
  function heights(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, l = S!.done, w = (x1 - x0) / spanOf(g)[1],
      top = ez("top" + g.id, Math.max(1, ...l.map(ch => ch.tok)) * 1.05), Y = (v: number) => y1 - (v / top) * (y1 - y0);
    for (let v = 5000; v <= top; v += 5000) {
      cx.globalAlpha = g.al * 0.7;
      line(x0, x1, Y(v), LINE);
      cx.globalAlpha = g.al;
      txt(num(v), x0 - 7, Y(v), "right");
    }
    times(g);
    cursor(g);
    cx.fillStyle = GOLD;
    l.forEach((ch, i) => {
      const y = Y(ch.tok);
      rr(XU(g, i), y, Math.max(1, w - 1.5), y1 - y, w > 5 ? [3, 3, 0, 0] : 0);
    });
  }
  // each answer as a share of the time it may take, so quick answers and full investigations stand against one line
  function speeds(g: Graph) {
    const { x0, x1, y0, y1 } = g.p;
    const it = testing ? S!.done.map(ch => ({ x: XU(g, ch.i + 0.5), v: share1(ch), s: ch.run.s ?? 0, t: ch.b,
      r: undefined as LRun | undefined })) : S!.win.filter(r => !r.failed).map(r => ({ x: X(g, r.b), v: r.s / limitOf(r),
      s: r.s, t: r.b, r }));
    const top = ez("top" + g.id, Math.max(1.25, Math.min(2, Math.max(0, ...it.map(q => q.v)))) * 1.08),
      Y = (g.Y = (v: number) => y1 - (Math.min(v, top * 0.97) / top) * (y1 - y0)), on1 = one(), r0 = sel ? 5 : 3;
    if (sel) {
      cx.globalAlpha = g.al * 0.7;
      line(x0, x1, Y(0.5), LINE);
      cx.globalAlpha = g.al;
      txt("half", x0 - 7, Y(0.5), "right");
    }
    times(g);
    line(x0, x1, Y(1), MILK, 1.5);
    txt("limit", x0 - 7, Y(1), "right", MILK);
    cursor(g);
    g.hits = [];
    const worst = it.filter(q => q.v > 1).sort((a, b) => b.v - a.v)[0];
    it.forEach(q => {
      const k = calm ? 1 : Math.min(1, (T - q.t) / 0.35), mine = !!on1 && on1 === q.r;
      if (k <= 0 || q.x < x0 - 4) return;
      const y = Y(q.v);
      cx.globalAlpha = g.al * (on1 && !mine && !testing ? 0.35 : 1);
      ball(q.x, y, r0 * (mine ? 1.5 : 1) * (1 + 0.6 * Math.sin(k * Math.PI)), mine ? MILK : q.v > 1 ? RED1 : GOLD);
      cx.globalAlpha = g.al;
      if (sel ? q.v > top : q === worst) {
        const nearR = q.x > x1 - 50;
        txt(sec(q.s), q.x + (nearR ? -11 : 11), y, nearR ? "right" : "left", "#ff9d88");
      }
      g.hits!.push([q.x, y, q.r]);
    });
    // still being answered: a ring that climbs
    S!.running.forEach(r => {
      cx.strokeStyle = GOLD;
      cx.lineWidth = 1.5;
      cx.beginPath();
      cx.arc(x1, Y((T - r.a) / limitOf(r)), r0 + 0.5, 0, 7);
      cx.stroke();
    });
  }
  function columns(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, w = testing ? FIVE : RANGES[range][2], [s0, s1] = spanOf(g),
      pos = (t: number) => (testing ? stepAt(t - 0.01) : t), b0 = Math.floor(s0 / w) * w, px = ((x1 - x0) / (s1 - s0)) * w,
      most1 = Math.min(sel ? 40 : 22, px - 3), bins = new Map<number, number[]>();
    (g.items ? g.items() : []).forEach(([t, k, n]) => {
      const b = Math.floor(pos(t) / w) * w;
      if (!bins.has(b)) bins.set(b, [0, 0, 0]);
      bins.get(b)![k] += n;
    });
    const most = Math.max(0, ...[...bins.values()].map(v => v[0] + v[1] + v[2])),
      step = [2, 5, 10, 20, 50].find(s => most / s <= 3) || 100, top = ez("top" + g.id, Math.max(4, most) * 1.08),
      Y = (v: number) => y1 - (v / top) * (y1 - y0);
    for (let s = step; s <= top; s += y1 - y0 < 60 ? step * 2 : step) {
      cx.globalAlpha = g.al * 0.7;
      line(x0, x1, Y(s), LINE);
      cx.globalAlpha = g.al;
      txt(String(s), x0 - 8, Y(s), "right");
    }
    times(g);
    cx.save();
    cx.beginPath();
    cx.rect(x0, y0 - 6, x1 - x0, y1 - y0 + 6);
    cx.clip();
    for (let b = b0; b <= s1; b += w) {
      const left = XU(g, b), seen = Math.min(px, x1 - left), wide = Math.max(1, Math.min(most1, seen - 1.5)),
        x = left + (seen - wide) / 2, v = bins.get(b) || [0, 0, 0];
      let y = y1;
      const last = v[2] ? 2 : v[1] ? 1 : 0;
      v.forEach((n, k) => {
        const h = (ez(`${g.id}${testing ? "t" : range}/${b}/${k}`, n) / top) * (y1 - y0);
        if (h < 0.8) return;
        cx.fillStyle = [GOLD, MINT, RED1][k];
        const gap = y < y1 ? 2 : 0;
        rr(x, y - h, wide, Math.max(1, h - gap), k === last ? [3.5, 3.5, 0, 0] : 0);
        y -= h;
      });
    }
    cx.restore();
    cursor(g);
  }
  // each ai call that a model answered: the model, and when it started
  const ticksOf = (r: LRun) => (r.ticks ||= Object.values(r.ai).flatMap(a => (a.m >= 0 ? a.at.slice(0, a.n - a.bad)
    .map((t): [number, number] => [a.m, t]) : [])));
  function lanes(g: Graph) {
    const { x0, x1, y0, y1 } = g.p, busy = new Set<number>(), MS = MODELS(),
      tight = (y1 - y0) / Math.max(1, MS.length) < 13; // where there is little height, only the models that had work
    if (tight) {
      begun(T).forEach(r => { if (r.b > from()) ticksOf(r).forEach(([m]) => busy.add(m)); });
      MS.forEach((_, m) => { if (outagesOf(m).some(o => o.a <= T && o.b > from())) busy.add(m); });
    }
    const all = MS.map((_, m) => m), list = tight && busy.size ? all.filter(m => busy.has(m)) : all, n = list.length,
      lh = (y1 - y0) / Math.max(1, n), over = g.over,
      th = over ? Math.max(4, Math.min(7, lh * 0.3)) : Math.max(5, Math.min(14, lh * 0.55)),
      hush = !over && (x0 === g.box[0] || lh < 12.5), Y = (m: number) => y0 + (list.indexOf(m) + (over ? 0.76 : 0.5)) * lh,
      more = g.w > 520;
    times(g);
    if (!MS.length) txt("No model has been asked yet.", x0, (y0 + y1) / 2);
    list.forEach(m => {
      const [name, job] = MS[m], y = Y(m), o = S!.out[m], c1 = o ? "#ff9d88" : "#e6f0e8";
      cx.fillStyle = "#0a2a20";
      rr(x0, y - th / 2, x1 - x0, th, th / 2);
      if (!hush) txt(name, over ? x0 : g.box[0], over ? y - th / 2 - 8 : y, "left", c1);
      if (more) {
        txt(job, g.box[0] + 142, y);
        const c = total(S!.all, r => total(Object.values(r.ai).filter(a => a.m === m), a => a.n - a.bad));
        txt(o ? (testing || !Number.isFinite(o.b) ? "out" : `back in ${Math.max(1, Math.ceil(o.b - T))} s`) : c
          ? many(c, "call") : "not needed", x1 + 12, y, "left", o ? c1 : MIST);
      }
    });
    cx.save();
    cx.beginPath();
    cx.rect(x0, y0 - 6, x1 - x0, y1 - y0 + 6);
    cx.clip();
    cx.fillStyle = GOLD;
    begun(T).forEach(r => {
      if (r.b > from()) ticksOf(r).forEach(([m, t]) => {
        if (t <= T && list.includes(m)) rr(X(g, t) - (testing ? 0.6 : 1.25), Y(m) - th / 2 + 1, testing ? (sel ? 2 : 1.2)
          : 2.5, th - 2, testing ? 0.5 : 1.2);
      });
    });
    list.forEach(m => outagesOf(m).forEach(o => {
      if (o.a > T || o.b < from()) return;
      const a = X(g, o.a), b = X(g, Math.min(o.b, T));
      cx.fillStyle = RED1;
      rr(a, Y(m) - th / 2 - 1, Math.max(4, b - a), th + 2, 3);
    }));
    cx.restore();
    cursor(g);
  }
  function charts(dt: number) {
    if (!cv) return;
    DT = dt;
    texts = [];
    cx.clearRect(0, 0, W + 20, H);
    if (!S || asList) return;
    if (eased.size > 900) {
      eased.clear();
      grown = 0;
    }
    GRAPHS.forEach(g => {
      if (!g.draw) return;
      const k = calm ? 1 : Math.min(1, dt * 11);
      for (const i of ["x0", "x1", "y0", "y1"] as const) g.p[i] += (g.to[i] - g.p[i]) * k;
      g.al += ((g.on ? 1 : 0) - g.al) * (calm ? 1 : Math.min(1, dt * (g.on ? 7 : 16)));
      if (g.al < 0.02) return;
      cx.globalAlpha = g.al;
      g.draw(g);
      cx.globalAlpha = 1;
    });
    grown = 1;
  }

  // ---- pointing at a moment in one graph marks it in all of them
  function under(e: MouseEvent) {
    if (!F) return null;
    const x = e.clientX - F.left, y = e.clientY - F.top,
      g = GRAPHS.find(q => q.on && x > q.box[0] - 4 && x < q.box[0] + q.w + 4 && y > q.box[1] && y < q.box[1] + q.box[3]);
    if (!g) return null;
    let r: LRun | undefined, d = 13;
    if (g.draw === speeds && g.hits && !testing) g.hits.forEach(([a, b, q]) => {
      const z = Math.hypot(a - x, b - y);
      if (z < d) {
        d = z;
        r = q;
      }
    });
    return { g, r, x, y, u: g.draw === bars || x < g.p.x0 - 8 || y < g.p.y0 - 12 ? null
      : Math.max(spanOf(g)[0], unitAt(g, Math.max(g.p.x0, Math.min(g.p.x1, x)))) };
  }
  function point(e: PointerEvent) {
    const h = under(e);
    look = focus = null;
    const t = $("tip");
    cv!.style.cursor = h && (h.r || !sel || (byChat(h.g) && h.u != null)) ? "pointer" : "";
    if (!h || (h.u == null && !h.r)) {
      t.hidden = true;
      return;
    }
    if (h.r) {
      const q = h.g.hits!.find(z => z[2] === h.r)!;
      focus = { r: h.r, at: Math.min(T, h.r.b) };
      tip2("A message", [how(h.r)], F!.left + q[0], F!.top + h.g.p.y0 - 6, 1);
      return;
    }
    if (h.u == null) return;
    if (byChat(h.g)) {
      const l = TESTS(), n = scored().length;
      if (!n) return;
      if (h.g.draw === columns) {
        look = column(Math.min(T, l[Math.min(l.length - 1, Math.floor(h.u))].a + 0.5));
        momentTip(h.g);
      } else {
        look = chatLook(Math.min(n - 1, Math.floor(h.u)));
        chatTip(h.g);
      }
      return;
    }
    const at = Math.min(T, h.u), [a, b] = spanOf(h.g), w = (b - a) / (h.g.p.x1 - h.g.p.x0);
    look = h.g.draw === columns ? column(at) : w > 4 ? { a: Math.max(DAY, at - w), b: Math.min(T, at + w), at,
      name: `about ${clock(at, 0)}` } : { a: at, b: at, at, name: clock(at) };
    momentTip(h.g);
  }
  // one scored chat, in words, and how the result stood after it
  function chatTip(g: Graph) {
    const { chat: ch, u1 } = look!, c = ch!.run, q = g.res && g.n(ch!),
      says = [c.ok ? `Right, all ${c.good} checks passed.` : `Wrong. ${tell(ch!, g.id)}`];
    if (g.id === "speed") says.push(`Its last answer took ${sec(c.s ?? 0)}. It may take ${LIMIT[c.tier]} s.`);
    else if (g.id === "tokens") says.push(`${num(ch!.tok)} tokens.`);
    else if (g.res && !q) says.push(`Not counted in ${g.term.toLowerCase()}.`);
    else if (g.id === "selection" && q && q[0] < q[1]) says.push("It planned a check too many.");
    if (g.res && q && g.id !== "tokens") {
      const [a, b] = tally(TESTS().slice(0, u1), g.n), n = g.faults ? b - a : a;
      says.push(`${g.term} by then: ${n ? `${num(n)} of ${num(b)}` : "none"}.`);
    }
    if (g.id === "models") {
      const o = [...new Set(ch!.runs.flatMap(r => ticksOf(r).map(x => x[0])))].sort();
      says.push(o.length ? `It used ${and(o.map(short))}.` : "It used no AI model.");
    }
    tip2(`Chat ${ch!.i + 1}: ${ch!.c.title}`, says, F!.left + Math.min(g.p.x1, XU(g, u1!)),
      g.draw === shares ? F!.top + g.p.y1 - 10 : F!.top + g.p.y0 - 6, g.draw === shares ? 2 : 1);
  }
  const tell = (ch: TChat, id?: string) => {
    const w = ch.run.wrong;
    if (!w || !w.say.length) return "It went wrong.";
    const about = ({ routing: "case", args: "wrong_order", policy: "wrong_order" } as Record<string, string>)[id || ""];
    return (w.say.find(s => s[0] === about) || w.say[0])[1];
  };
  // what the line or the column stands on, in words
  function momentTip(g: Graph) {
    const { a: b, b: e, at: t } = look!, one1 = e - b < 2, name = look!.name,
      l = S!.all.filter(r => r.b >= b && r.b <= e), f = l.filter(r => r.failed).length,
      p = l.filter(r => r.person && !r.failed).length,
      bad = total(S!.all, r => failsOf(r).filter(q => q >= b && q <= e).length),
      out = MODELS().map((_, m) => m).filter(m => outagesOf(m).some(o => o.a <= e && o.b > b)), a = l.length - f - p,
      says: string[] = [];
    const k = ([[a, "answered"], [p, "to a person"], [f, "with no answer"]] as [number, string][]).filter(z => z[0]);
    if (one1) {
      const n = working(t).length;
      says.push(n ? `${many(n, "message")} being answered` : "Nothing being answered");
    } else says.push(!l.length ? "No messages" : k.length === 1 ? `${many(l.length, "message")}, ${l.length > 1 ? "all "
      : ""}${k[0][1]}` : `${many(l.length, "message")}: ${and(k.map(z => z.join(" ")))}`);
    if (bad) says.push(`${many(bad, "AI call")} failed`);
    if (out.length) says.push(`${and(out.map(short))} ${out.length > 1 ? "were" : "was"} out`);
    tip2(name[0].toUpperCase() + name.slice(1), says, F!.left + (look!.u1 != null ? Math.min(g.p.x1, XU(g, look!.u1))
      : g.draw === columns ? Math.min(g.p.x1, X(g, e)) : X(g, t)), F!.top + g.p.y0 - 6, 1);
  }
  const how = (r: LRun) => (r.failed ? "Not answered" : `${r.checks ? "Investigated" : "Answered"} in ${sec(r.s)}${
    r.s > limitOf(r) ? `, ${sec(r.s - limitOf(r))} past its pass mark` : ""}`) + ` at ${clock(r.b, 0)}`;
  // side: beside the line and not above it, so the graph's name stays in sight
  function tip2(b: string, l: string[], x: number, y: number, side: number) {
    const t = $("tip");
    t.replaceChildren(el("b", "", b), ...l.map(s => el("span", "", s)));
    t.hidden = false;
    const r = t.getBoundingClientRect();
    if (side) {
      t.style.transform = `translate(${x + r.width + 22 > innerWidth ? x - r.width - 12 : x + 12}px,${Math.max(8,
        Math.min(side === 2 ? y - r.height : y, innerHeight - r.height - 8))}px)`;
      return;
    }
    t.style.transform = `translate(${Math.min(innerWidth - r.width - 12, Math.max(8, x - r.width / 2))}px,${
      y - r.height - 12 < 8 ? y + 18 : y - r.height - 12}px)`;
  }

  // ---- one part, or one message, on the paper
  function sheet(name: string, sub: string, still: boolean, x: number, y: number, tint: boolean) {
    const b = $("chat"), again = !b.hidden;
    $("index").hidden = true;
    b.hidden = false;
    b.replaceChildren();
    if (!again) {
      b.style.animation = "none";
      void b.offsetWidth;
      b.style.animation = "";
    }
    const t = el("div", "top"), k = el("button", "link", "Back to now"), f = el("div");
    k.onclick = shut;
    t.append(k, el("h2", "", name), el("p", "sub", sub));
    f.id = "feed";
    b.append(t, f);
    $("tip").hidden = true;
    if (!still && !calm && gl && paper.edge > 1 && x) {
      paper.fly = { t: 0, x, y, r: 12 };
      paper.tint = tint ? RED : HONEY;
    }
    return f;
  }
  const notRead = (r: LRun) => `Both AI models that read messages were ${r.s < 4 ? "out" : "too slow"}, so the customer `
    + "was asked to try again.";
  const facts = (l: [string, string | number][]) => {
    const d = el("dl");
    l.forEach(([a, b]) => { d.append(el("dt", "", a), el("dd", "", b)); });
    return d;
  };
  const block = (bad: boolean | number, name: string, ...ps: (string | [string, string] | null | undefined)[]) => {
    const y = el("div", "why" + (bad ? " bad" : "")), s = el("strong");
    s.append(hex(""), name);
    y.append(s);
    ps.filter(Boolean).forEach(p => y.append(Array.isArray(p) ? el("p", "say", p[1]) : el("p", "", p as string)));
    return y;
  };
  function openPart(p: string, still: boolean, x: number, y: number) {
    card = { p };
    const f = sheet(partName(p), `${P[p]?.[3] === "agent" ? "An AI agent." : "Plain code, no AI."} ${P[p]?.[4] || ""}`,
      still, x, y, !!state(p));
    fillPart(f);
    hash2();
  }
  function fillPart(f: HTMLElement) {
    const p = card!.p!, s = state(p), a = ASKS()[p], hour = S!.hour.filter(r => r.parts.some(x => x[0] === p)),
      t = [...(spent(hour)[p] || new Map()).values()], all = S!.all.filter(r => r.parts.some(x => x[0] === p)),
      n = working(T).filter(r => r.spans.some(x => x[0] === p && x[1] <= T && T < x[2])).length;
    card!.key = [s, a && a.map(m => !!outNow(m)).join()].join();
    const kids: HTMLElement[] = [];
    if (s && a) {
      const o = outNow(a[0])!, next1 = a.find(m => !outNow(m));
      kids.push(block(1, s === 2 ? `No model since ${clock(since(p))}` : `On a backup since ${clock(o.a)}`,
        ...a.filter(m => outNow(m)).slice(0, 2).map(m => `${short(m)} ${outNow(m)!.why}.${testing
          || !Number.isFinite(outNow(m)!.b) ? "" : ` It is asked again at ${clock(outNow(m)!.b)}.`}`),
        s === 2 || next1 == null ? `Until then, ${WITHOUT[p]}.` : `${short(next1)} does its work until then. If that `
          + `stops too, ${WITHOUT[p]}.`));
    } else kids.push(block(0, n ? "Working now" : "Fine, waiting for work"));
    const span1 = testing ? "" : ", last hour", day1 = testing ? "" : " today",
      l: [string, string | number][] = [["Usual time" + span1, t.length ? (middle(t) < 0.1 ? "under 0.1 s"
        : sec(middle(t))) : "not used"], ["Slowest" + span1, t.length ? (Math.max(...t) < 0.1 ? "under 0.1 s"
        : sec(Math.max(...t))) : "not used"], ["Messages" + day1, `${all.length} of ${S!.all.length}`]];
    const ai = S!.all.filter(r => r.ai[p]);
    if (a || ai.length) {
      const c = total(S!.all, r => (r.ai[p] ? r.ai[p].asked : 0)), b = total(S!.all, r => (r.ai[p] ? r.ai[p].bad : 0));
      l.push(["AI calls" + day1, b ? `${c}, ${b} failed` : c], ["Tokens" + day1, num(total(S!.all, r => (r.ai[p]
        ? r.ai[p].tok : 0)))]);
      if (a) l.push(["Its model", short(a[0])], ["Its backup", a[1] === undefined ? "none" : short(a[1])]);
    }
    kids.push(facts(l));
    if (all.length) {
      const u = el("div", "last");
      u.append(el("h3", "", "Its last messages"));
      all.slice(-5).reverse().forEach(r => {
        const d = total(r.parts.filter(x => x[0] === p), x => x[2] - x[1]), b = el("button");
        b.append(el("span", "", r.ch ? r.ch.c.title : `A message at ${clock(r.a, 0)}`), el("b", "", d < 0.1
          ? "<0.1 s" : sec(d)));
        b.onclick = e => openRun(r, e.clientX, e.clientY, true);
        u.append(b);
      });
      kids.push(u);
    }
    f.replaceChildren(...kids);
  }
  function openRun(r: LRun, x: number, y: number, still = false) {
    if (r.going && !r.ch) return;
    card = { r };
    const sub = r.ch ? `${typeOf(r.ch.c.type).replace(/([^?])$/, "$1.")} Came in at ${clock(r.a)}.`
      : `Came in at ${clock(r.a)}.`;
    const f = sheet(r.ch ? r.ch.c.title : "A message", sub, still, x, y, r.failed && T > r.b);
    fillRun(f);
    hash2();
  }
  function fillRun(f: HTMLElement) {
    const r = card!.r!, done = T >= r.b, sofar1 = Math.min(r.s, T - r.a), kids: HTMLElement[] = [],
      late = done && !r.failed && r.s > limitOf(r);
    card!.done = done;
    kids.push(done ? block(r.failed || late, r.failed ? "Not answered" : `Answered in ${sec(r.s)}`, r.failed
      ? notRead(r) : late ? `That is ${sec(r.s - limitOf(r))} past its pass mark of ${limitOf(r)} s.` : "")
      : block(0, `Being answered, ${sofar1.toFixed(1)} s so far`));
    const g = el("div", "path");
    let small = 0, ns = 0;
    g.append(el("h3", "", "Where the time went"));
    const seen: [string, number, number][] = [];
    r.parts.filter(p => p[1] <= sofar1).forEach(([p, a, b]) => {
      const was = seen.find(x => x[0] === p);
      if (was) was[2] = b;
      else seen.push([p, a, b]);
    });
    seen.forEach(([p, a, b]) => {
      const e = Math.min(b, sofar1);
      if (b - a < 0.25) {
        small += e - a;
        ns++;
        return;
      }
      const d = el("div"), i = el("i");
      d.append(el("span", "", partName(p)), el("u"), el("b", "", sec(e - a)));
      i.style.left = (a / Math.max(r.s, 0.1)) * 100 + "%";
      i.style.width = Math.max(1.5, ((e - a) / r.s) * 100) + "%";
      if (e < b) i.className = "go";
      d.children[1].append(i);
      g.append(d);
    });
    if (ns) g.append(el("p", "", `${many(ns, "quick step")} in plain code took ${small < 0.1 ? "under 0.1 s" : sec(small)}`
      + " together."));
    if (!r.parts.length) g.append(el("p", "", "How its time was shared between the parts was not saved."));
    kids.push(g);
    if (done) kids.push(facts([["AI calls", r.calls || "none"], ["Tokens", r.calls ? num(r.tok) : "none"],
      ["Ended with", r.failed ? "no answer" : r.person ? "a person" : "HiveMind’s answer"]]));
    const said = r.ch?.run.turns;
    if (said && r.turn >= 0 && said[r.turn]) {
      const i = r.turn, w = el("div", "words2");
      let j = i - 1;
      while (j > 0 && said[j - 1].who === "c") j--;
      for (let k = Math.max(0, j); k < i; k++) {
        const b = el("div", "b " + said[k].who, said[k].text);
        if (said[k].photo) b.append(el("small", "", "photo attached"));
        w.append(b);
      }
      if (done) w.append(el("div", "b a", said[i].text));
      kids.push(w);
    }
    f.replaceChildren(...kids);
  }
  // a scored chat: what went wrong, then what it cost and what was said
  function openChat(ch: TChat, x: number, y: number, still = false) {
    const c = ch.run, w = c.ok ? null : c.wrong;
    card = { ch, look: chatLook(ch.i) };
    look = null;
    const f = sheet(ch.c.title, `${typeOf(ch.c.type).replace(/([^?])$/, "$1.")} ${styleOf(ch.c.style)}.`, still, x, y,
      !c.ok);
    f.append(!c.ok ? block(1, "What went wrong", ...(w?.say || []), `${faultWords(ch.c.cause || "none")} The other `
      + `${c.good} checks passed.`) : block(0, `Right: all ${c.good} checks passed`));
    const of = sh.feed().now?.of || R.plan.length || TESTS().length;
    f.append(facts([["Chat", `${ch.i + 1} of ${of}`], ["Last answer", (c.s ?? 0) > LIMIT[c.tier]
      ? `${sec(c.s ?? 0)}, may take ${LIMIT[c.tier]} s` : sec(c.s ?? 0)], ["AI calls", ch.bad
      ? `${ch.calls}, ${ch.bad} failed` : ch.calls || "none"], ["Tokens", num(ch.tok)]]));
    const d = el("div", "words2");
    c.turns.forEach(t => {
      const b = el("div", "b " + t.who, t.text);
      if (t.photo) b.append(el("small", "", "photo attached"));
      d.append(b);
    });
    f.append(d);
    hash2();
  }
  function shut() {
    card = null;
    $("chat").hidden = true;
    $("index").hidden = false;
    hash2();
  }
  // ---- as a list, for anyone who would rather read
  function rowsList() {
    root("rows")?.remove();
    if (cv) cv.hidden = asList;
    GRAPHS.forEach(g => { if (g.card) g.card.hidden = asList; });
    const l2 = root("list2");
    if (l2) l2.textContent = asList ? "Back to the graphs" : "See as a list";
    if (!asList) return;
    if (testing) return chatRows();
    const d = el("div"), t = el("table"), h = el("tr");
    d.id = "rows";
    ["Message", "Answered at", "Took", "AI calls", "Failed calls", "Ended with"].forEach(x => {
      const q = el("th", "", x);
      q.scope = "col";
      h.append(q);
    });
    t.append(h);
    S!.all.filter(r => r.b > from()).sort((a, b) => b.b - a.b).slice(0, 80).forEach(r => {
      const q = el("tr"), n = el("td"), b = el("button", "", "A message"), k = el("td");
      b.onclick = () => openRun(r, 0, 0, true);
      n.append(b);
      k.append(hex(r.failed || r.s > limitOf(r) ? "k2" : "k1"), sec(r.s));
      q.append(n, el("td", "", clock(r.b)), k, el("td", "", r.calls), el("td", "", failsOf(r).length || ""),
        el("td", "", r.failed ? "no answer" : r.person ? "a person" : "HiveMind’s answer"));
      t.append(q);
    });
    d.append(t);
    $("field").append(d);
  }
  function chatRows() {
    const d = el("div"), t = el("table"), h = el("tr");
    d.id = "rows";
    ["Chat", "Writing style", "Result", "What went wrong", "Took"].forEach(x => {
      const q = el("th", "", x);
      q.scope = "col";
      h.append(q);
    });
    t.append(h);
    [...S!.done].reverse().forEach(ch => {
      const c = ch.run, q = el("tr"), n = el("td"), b = el("button", "", `${ch.i + 1}. ${ch.c.title}`), k = el("td");
      b.onclick = () => openChat(ch, 0, 0, true);
      n.append(b);
      k.append(hex(c.ok ? "k1" : "k2"), c.ok ? "right" : "wrong");
      q.append(n, el("td", "", styleOf(ch.c.style)), k, el("td", "", c.ok ? "" : tell(ch)), el("td", "", sec(c.s ?? 0)));
      t.append(q);
    });
    d.append(t);
    $("field").append(d);
  }

  // ---- the page around it
  function words(fresh?: boolean) {
    S = numbers();
    head(fresh);
    titles();
    sheetNow();
  }
  function menu() {
    paperIn();
    $("rest").replaceChildren();
    $("rest").hidden = true;
  }
  // the stretch of time, only for a big graph that runs by the clock
  function foot() {
    const a = $("arr"), f = $("stage").querySelector("footer") as HTMLElement;
    a.replaceChildren();
    $("aslist").hidden = true;
    f.hidden = testing || (asList ? false : !sel || !!G[sel].res);
    if (f.hidden) return;
    a.setAttribute("aria-label", "How far back the graphs go");
    RANGES.forEach(([t], i) => {
      const b = el("button", "", t);
      b.setAttribute("aria-pressed", String(i === range));
      b.onclick = () => {
        range = i;
        look = focus = null;
        eased.clear();
        grown = 0;
        foot();
        layout();
        if (asList) rowsList();
        hash2();
      };
      a.append(b);
    });
  }
  function pick(id: string) {
    const was = sel;
    sel = id;
    look = focus = null;
    asList = false;
    $("tip").hidden = true;
    S = numbers();
    foot();
    head(true);
    layout("glide");
    rowsList();
    sheetNow();
    hash2();
    const f = id ? $("back") : was && G[was].b;
    if (f) f.focus({ preventScroll: true });
  }
  // the screen changes by itself when a test starts or ends
  function turn(test: boolean) {
    if (card) shut();
    testing = test;
    if (!test && sel && G[sel].res) sel = "";
    look = focus = null;
    eased.clear();
    grown = 0;
    S = numbers();
    menu();
    foot();
    words(true);
    layout("glide");
    rowsList();
    hash2();
    lastTick = 0;
  }
  const hash2 = () => {
    try {
      history.replaceState(null, "", "#" + ["live", sel || "all", testing ? "test" : range, asList ? "list" : card
        ? (card.p ? "part-" + card.p : card.ch ? "chat-" + (card.ch.i + 1) : "message") : ""].join("/")
        .replace(/\/+$/, ""));
    } catch {
      /* a page that cannot change its address keeps the last one */
    }
  };
  function toggleList() {
    asList = !asList;
    look = focus = null;
    foot();
    words();
    rowsList();
    layout();
    hash2();
  }

  // ---- every frame: the time moves on
  const resize = new ResizeObserver(() => {
    if (!on || !cv) return;
    const f = $("field").getBoundingClientRect();
    if (Math.abs(f.height - H) > 1 || Math.abs(f.width - W) > 1 || (F && Math.abs(f.top - F.top) > 1)) layout("glide");
  }); // the words above may take a line more
  resize.observe($("field"));
  function step(dt: number) {
    const now = performance.now();
    T = Date.now() / 1000;
    if (now - lastTick > 240) {
      lastTick = now;
      words();
      if (card && card.p && (card.key !== [state(card.p), ASKS()[card.p] && ASKS()[card.p].map(q => !!outNow(q))
        .join()].join() || now - (card.at || 0) > 2000)) {
        const f = $("feed"), y = f.scrollTop;
        card.at = now;
        if (!f.contains(document.activeElement)) {
          fillPart(f);
          f.scrollTop = y;
        }
      }
      if (card && card.r && !card.done) {
        const f = $("feed"), y = f.scrollTop;
        fillRun(f);
        f.scrollTop = y;
      }
    }
    charts(dt);
  }

  return {
    get on() {
      return on;
    },
    step,
    back() {
      if (card) shut();
      else if (sel) pick("");
    },
    toggleList,
    size: () => {
      layout();
      if (asList) rowsList();
    },
    update() {
      if (!on) return;
      const was = testing, rows = root("rows"), y = rows?.scrollTop ?? 0;
      testing = read();
      if (was !== testing) return turn(testing);
      words();
      if (card && card.ch) {
        const ch = tests.find(x => x.c.key === card!.ch!.c.key);
        if (ch) card.ch = ch;
      }
      if (asList && !root("rows")?.contains(document.activeElement)) {
        rowsList();
        const r = root("rows");
        if (r) r.scrollTop = y;
      }
      const key = keyLine();
      const kl = document.querySelector("#now .keyline");
      if (!whole && !!key !== !!kl) paperIn();
    },
    enter(h = []) {
      on = true;
      testing = read();
      sel = G[h[1]] ? h[1] : "";
      if (sel && !testing && !G[sel].draw) sel = "";
      range = /^[0-2]$/.test(h[2] || "") ? +h[2] : 0;
      asList = h[3] === "list";
      document.body.classList.add("live");
      S = numbers();
      ["key", "mark", "note", "nav"].forEach(i => { $(i).replaceChildren(); });
      $("open").hidden = true;
      $("sum").replaceChildren();
      $("sum").hidden = true;
      $("back").onclick = () => pick("");
      GRAPHS.forEach(g => { g.al = 0; });
      menu();
      build();
      words(true);
      foot();
      layout(true);
      rowsList();
      if (h[3] && h[3].startsWith("part-") && P[h[3].slice(5)]) openPart(h[3].slice(5), true, 0, 0);
      if (h[3] && h[3].startsWith("chat-") && TESTS()[+h[3].slice(5) - 1])
        openChat(TESTS()[+h[3].slice(5) - 1], 0, 0, true);
      hash2();
      lastTick = 0;
    },
    leave() {
      on = false;
      whole = false;
      ($("stage").querySelector("footer") as HTMLElement).hidden = false;
      if (card) shut();
      look = focus = null;
      const f = $("field");
      f.replaceChildren();
      cv = null;
      if (split) split.remove();
      f.tabIndex = 0;
      f.setAttribute("role", "application");
      f.setAttribute("aria-label", "The chats, one cell each. Arrow keys move, Enter opens a chat. The same chats are "
        + "in the list.");
      $("arr").setAttribute("aria-label", "Arrange the chats");
      $("rest").hidden = $("now").hidden = $("back").hidden = $("tip").hidden = true;
      $("now").replaceChildren();
      $("head").hidden = $("sum").hidden = false;
      $("head").removeAttribute("style");
      $("said").className = $("big").className = "";
      document.body.classList.remove("live");
      asList = false;
    },
    stop() {
      resize.disconnect();
    },
  };
}
