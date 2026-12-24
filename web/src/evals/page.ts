// the evaluation screen around the comb: the paper on the left with the metrics, the comb of chats on the right (the Tests
// side), and the switch to the Live side (live.ts). it draws what the files say and never works out a result.

import { chatsOf, daysOf, keyOf, percent, type Cause, type Chat, type Mark, type Now, type Results, type Run,
  type Running, type Tier } from "./data";
import { makeGL, type Comb, type Vec3, type Vec4 } from "./gl";
import { groups, one, type GroupsOptions } from "./layout";
import { makeLive, type LiveSide } from "./live";
import { ABOUT, CAUSES, faultWords, JOBS, metrics, styleOf, typeOf, type Metric } from "./words";

/** everything the screen is shown: the test's results, the causes marked, what runs now, and ordinary chats (with
 * why they are not there: no panel key, a wrong one, or the agents service not answering) */
export type Feed = { results: Results; marks: Mark[]; now: Now | null; running: Running | null;
  why: "no key" | "wrong key" | "unreachable" | null };
export type Screen = { update: (f: Feed) => void; stop: () => void };

type Cell = {
  c: Chat; t: number; i: number; x: number; y: number; z: number; R: number; vx: number; vy: number; vz: number;
  vR: number; tx: number; ty: number; tR: number; al: number; tal: number; lv: number; tl: number; bad: number;
  kind: number; want: number; wait: number; sel: number; sx: number; sy: number; wx: number; wy: number; seed: number;
  hov: number; hid: boolean;
};
export type Paper = { edge: number; drop: Vec4; tint: Vec3; bulge: Vec3; wave: Vec3; fly: null | { t: number;
  x: number; y: number; r: number }; bv: number };

/** what the Live side borrows from the page */
export type Shared = {
  $: (id: string) => HTMLElement; el: typeof el; hex: (k: string) => HTMLElement; calm: boolean; gl: Comb | null;
  paper: Paper; HONEY: Vec3; RED: Vec3; feed: () => Feed; chats: () => Chat[]; metric: (id: string) => Metric | undefined;
  wake: (s?: number) => void; signal: AbortSignal; setKey: (key: string) => void;
};

const HONEY: Vec3 = [0.969, 0.71, 0.173], RED: Vec3 = [0.949, 0.333, 0.239];
const ARR = ["All chats", "Case type", "Writing style", "Why it went wrong", "Code version"];
const NOT_PER_CHAT = ["parts", "speed", "early", "tokens", "apart"];
// shown as bars: there is no chat to open behind them
const isBars = (m: Metric) => m.own === "tokens" || m.own === "apart";
const TIERS: [Tier, string][] = [["T0", "Rules alone"], ["T1", "Quick answers"], ["T2", "Full investigations"]];

function el<K extends keyof HTMLElementTagNameMap>(t: K, c?: string, x?: string | number | null) {
  const e = document.createElement(t);
  if (c) e.className = c;
  if (x != null) e.textContent = String(x);
  return e;
}

export function startScreen(root: HTMLElement, first: Feed, setKey: (key: string) => void): Screen {
  const $ = (id: string) => {
    const e = root.querySelector<HTMLElement>("#" + id);
    if (!e) throw new Error("no #" + id);
    return e;
  };
  const hex = (k: string) => el("i", "hex " + k);
  const stop = new AbortController(), signal = stop.signal;
  const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
  let feed = first, R = feed.results, LIMIT = R.limits;
  let chats: Chat[] = [], Q: [string, Metric[]][] = [], M: Metric[] = [], runs: Run[] = [];
  const why = (c: Chat) => c.run?.wrong,
    faultOf = (c: Chat): Cause | "none" => c.cause || "none",
    tell = (c: Chat, id?: string) => {
      const w = why(c);
      if (!w || !w.say.length) return "It went wrong.";
      return (w.say.find(s => s[0] === ABOUT[id || ""]) || w.say[0])[1];
    };

  // one cell per planned chat and try; a cell keeps its place and motion when the results change
  let cells: Cell[] = [];
  const byKey = new Map<string, Cell>();
  const mk = (c: Chat): Cell => {
    const o: Cell = { c, t: c.t, i: cells.length, x: 0, y: 0, z: 0, R: 1, vx: 0, vy: 0, vz: 0, vR: 0, tx: 0, ty: 0,
      tR: 0, al: 0, tal: 0, lv: 0, tl: 0, bad: 0, kind: 0, want: 0, wait: 0, sel: 0, sx: 0, sy: 0, wx: 0, wy: 0,
      seed: (cells.length * 0.618) % 1, hov: 0, hid: true };
    return o;
  };
  function load(f: Feed) {
    feed = f;
    R = f.results;
    LIMIT = R.limits;
    chats = chatsOf(R, f.marks);
    // an order number stays on one line
    chats.forEach(c => c.run?.wrong?.say.forEach(s => { s[1] = s[1].replace(/ORD-/g, "ORD\u2011"); }));
    runs = chats.map(c => c.run).filter((r): r is Run => !!r);
    Q = metrics(R, chats);
    M = Q.flatMap(q => q[1]);
    metric = M.find(m => m.id === metric?.id) || M[0];
    // the chats that ran, oldest first, then the ones still to run
    const ran = chats.filter(c => c.run).sort((a, b) => (a.run!.at < b.run!.at ? -1 : 1));
    const next: Cell[] = [];
    for (const c of [...ran.filter(c => c.t === 1), ...chats.filter(c => !c.run && c.t === 1),
      ...chats.filter(c => c.t > 1)]) {
      const o = byKey.get(c.key) || mk(c);
      o.c = c;
      o.i = next.length;
      next.push(o);
      byKey.set(c.key, o);
    }
    for (const [k, o] of byKey) if (!next.includes(o)) byKey.delete(k);
    cells = next;
  }

  let metric: Metric = undefined as unknown as Metric, arr = 0, openCell: Cell | null = null, asList = false;
  let hover: Cell | null = null, hi: number | null = null, order: Cell[] = [], intro = false, going = false;
  load(first);
  const gl = (() => {
    try {
      return makeGL($("gl") as HTMLCanvasElement, 860);
    } catch (e) {
      console.error(e);
      return null;
    }
  })();
  if (!gl) {
    document.body.classList.add("nogl");
    asList = true;
  }

  // what a cell shows for the chosen metric: 1 right, 2 wrong, 0 not run yet, -1 the metric says nothing about it
  function value(o: Cell): number {
    const r = o.c.run;
    // a chat not run yet counts for a metric only if the metric has something to say about its kind of case
    if (!r || metric.none)
      return NOT_PER_CHAT.includes(metric.own || "") || (metric.arr && !kinds().has(o.c.type)) ? -1 : 0;
    if (metric.own === "parts") return !r.part ? -1 : r.bad.includes("signal") ? 2 : 1;
    if (metric.own === "early") return r.early || -1;
    if (metric.own === "speed") return r.s == null ? -1 : r.s > LIMIT[r.tier] ? 2 : 1;
    if (isBars(metric)) return -1;
    if (metric.k === "cost") return 1;
    return (metric.k && r.m[metric.k]) || -1;
  }
  const kindsOf = new Map<Metric, Set<string>>(),
    kinds = () => {
      let s = kindsOf.get(metric);
      if (!s) {
        const k = metric.k || "";
        s = new Set(chats.filter(c => c.run && c.run.m[k]).map(c => c.type));
        kindsOf.set(metric, s);
      }
      return s;
    };
  const byOrder = (a: Cell, b: Cell) => a.i - b.i,
    wrongs = () => cells.filter(o => value(o) === 2).sort(byOrder);
  const hasWhy = () => metric.id !== "selection" && wrongs().length > 0; // a check too many has no written reason

  type Lab = (x: number, y: number, w: number, b: string | number, t: string, low?: boolean | number,
    cls?: string) => HTMLElement;
  type Put = (o: Cell, x: number, y: number, R: number, k: number) => void;
  type Bunch = { b: string | number; l: Cell[]; t: string; low?: boolean; more?: string };

  // puts every cell in its place for the chosen metric and arrangement, with the words beside it
  function place() {
    const L = $("field"), f = L.getBoundingClientRect(), W = f.width, H = f.height,
      seen = new Map<Cell, [number, number, number, number]>();
    L.querySelectorAll(".lab,.rule,.bars,.hex").forEach(e => e.remove());
    const put: Put = (o, x, y, R, k) => seen.set(o, [f.left + x, f.top + y, R, k]);
    const lab: Lab = (x, y, w, b, t, low, cls) => {
      const e = el("div", "lab " + (cls || ""));
      if (b !== "") e.append(el("b", "", b));
      if (t) e.append(el("span", low ? "low" : "", t));
      e.style.width = w + "px";
      e.style.left = x - (cls ? 0 : w / 2) + "px";
      e.style.top = y + "px";
      L.append(e);
      return e;
    };
    const v = new Map(cells.map(o => [o, value(o)])), live = cells.filter(o => v.get(o)! >= 0), rank = [2, 1, 0],
      sorted = (l: Cell[]) => l.sort((a, b) => rank[v.get(a)!] - rank[v.get(b)!] || byOrder(a, b));
    const split = (list: Bunch[], opt: GroupsOptions) => {
      const g = groups(list.map(n => n.l.length), W, H, opt);
      list.forEach((n, i) => {
        n.l.forEach((o, j) => put(o, ...g.g[i].at[j], g.R, v.get(o) ?? 0));
        const e = lab(g.g[i].x, g.g[i].y, g.g[i].w, n.b, n.t, n.low);
        if (n.more) e.append(el("br"), n.more);
      });
      order = list.flatMap(n => n.l);
    };
    const by = (key: (o: Cell) => string) => {
      const m = new Map<string, Cell[]>();
      live.forEach(o => {
        const k = key(o);
        if (!m.has(k)) m.set(k, []);
        m.get(k)!.push(o);
      });
      split([...m].map(([b, l]) => {
        const ok = l.filter(o => v.get(o) === 1).length, of = l.filter(o => v.get(o)! > 0).length;
        return { b, l: sorted(l), r: of ? ok / of : 2, of, t: of ? `${ok} of ${of} ${metric.word || "right"}`
          : "not run yet" };
      }).sort((a, b) => a.r - b.r || b.of - a.of), { least: W >= 700 ? 150 : arr === 2 ? 215 : 185 });
    };
    if (isBars(metric)) {
      const j = R.summary.usage.jobs, box = el("div", "bars"), apart = metric.bars;
      const all = JOBS.map(([n, ...k]): [string, number] => [n, k.reduce((a, x) => a + (j[x] ? j[x].tokens : 0), 0)
        / Math.max(1, runs.length)]).filter(b => b[1] > 0).sort((a, b) => b[1] - a[1]);
      const rows = apart ? apart.map(b => ({ n: b.name, share: b.of ? b.n / b.of : 0, t: `${b.n} of ${b.of}` }))
        : all.map(([n, t]) => ({ n, share: t / all[0][1], t: Math.round(t).toLocaleString("en-IN") }));
      rows.forEach(({ n, share, t }, i) => {
        const d = el("div"), p = el("p"), bar = el("i");
        bar.style.width = share * 78 + "%";
        bar.style.animationDelay = i * 45 + "ms";
        p.append(bar, el("b", "", t));
        d.append(el("span", "", n), p);
        box.append(d);
      });
      L.append(box);
      order = [];
    } else if (metric.own === "repeat") {
      const g = cells.filter(o => o.t === 1 && o.c.rep), cols = W > 760 ? 7 : 5, rows = Math.ceil(g.length / cols),
        R = Math.min(30, W / cols / 4.6, H / Math.max(1, rows) / 4.4);
      const at = [[-0.866, -0.75], [0.866, -0.75], [0, 0.75], [1.732, 0.75]];
      g.forEach((o, i) => {
        const cx = W / 2 + ((i % cols) - (cols - 1) / 2) * Math.min(W / cols, R * 5.6),
          cy = H / 2 + (Math.floor(i / cols) - (rows - 1) / 2) * Math.min(H / rows, R * 5);
        [o, ...cells.filter(q => q.c.id === o.c.id && q.t > 1).sort((a, b) => a.t - b.t)].slice(0, 4)
          .forEach((q, n) => put(q, cx + (at[n][0] - 0.43) * R, cy + at[n][1] * R, R, !q.c.run ? 0 : q.c.run.ok ? 1 : 2));
      });
      order = g;
    } else if (metric.own === "parts") {
      split([...(metric.parts || [])].sort((a, b) => a.ok / a.of - b.ok / b.of || b.of - a.of).map(p => ({ b: p.name,
        l: sorted(live.filter(o => o.c.run?.part === p.k)), t: `${p.ok} of ${p.of}, pass mark ${Math.round(p.need * 100)}%`,
        low: p.ok / p.of < p.need })), { max: 36, gap: 40, least: 190 });
    } else if (metric.own === "early") {
      // a mistake made early, where it was stopped, and the place it did not reach
      const mid = live.filter(o => v.get(o) === 1), end = live.filter(o => v.get(o) === 2), y = H * 0.46,
        R = Math.min(48, W / 17, H / 7), y1 = y + R + 30, side = Math.min(190, W * 0.22), wide = Math.min(230, W * 0.3);
      const row = (l: Cell[], cx: number) => {
        const n = l.length, w = R * 1.78;
        l.forEach((o, i) => put(o, cx + (i - (n - 1) / 2) * w, y, R, v.get(o)!));
        return (n * w) / 2;
      };
      const half = row(mid, W / 2), line = (x: number, w: number, dim: boolean) => {
        const e = el("i", "rule way" + (dim ? " dim" : ""));
        e.style.cssText = `left:${x}px;top:${y - 1}px;width:${Math.max(0, w)}px;height:2px`;
        L.append(e);
      };
      row(end, W - side / 2);
      const start = el("i", "hex start");
      start.style.cssText = `left:${side / 2 - 13}px;top:${y - 15}px`;
      L.append(start);
      line(side / 2 + 24, W / 2 - half - side / 2 - 40, false);
      line(W / 2 + half + 16, W / 2 - half - side / 2 - 40, !end.length);
      if (!end.length) {
        const stop1 = el("i", "hex stop");
        stop1.style.cssText = `left:${W - side / 2 - 13}px;top:${y - 15}px`;
        L.append(stop1);
      }
      lab(side / 2, y1, wide, "An early mistake", "something not read, or misread");
      lab(W / 2, y1, wide, `${mid.length} caught on the way`, "by the parts that came after");
      lab(W - side / 2, y1, wide, `${end.length || "None"} reached the end`, "a wrong payment or decision");
      order = [...mid, ...end];
    } else if (metric.own === "speed") speed(W, H, put, lab, L, live, v);
    else if (arr === 1) by(o => typeOf(o.c.type));
    else if (arr === 2) by(o => styleOf(o.c.style));
    else if (arr === 3) {
      split((Object.keys(CAUSES) as (Cause | "none")[]).map(k => ({ k, l: live.filter(o => v.get(o) === 2
        && faultOf(o.c) === k) })).filter(g => g.l.length).map(g => ({ ...g, b: CAUSES[g.k],
        t: `${g.l.length} ${g.l.length > 1 ? "chats" : "chat"}` })), { max: 56, gap: 60, least: 240 });
    } else if (arr === 4) {
      // each code version the chats ran on, oldest first, then the chats still to run
      const done = live.filter(o => v.get(o)! > 0), codes = [...new Set(done.map(o => o.c.run!.code))]
        .sort((a, b) => first(a) < first(b) ? -1 : 1);
      function first(code: string | null) {
        return done.filter(o => o.c.run!.code === code).map(o => o.c.run!.at).sort()[0] || "";
      }
      const list: Bunch[] = codes.map(code => {
        const l = done.filter(o => o.c.run!.code === code), ok = l.filter(o => v.get(o) === 1).length;
        return { b: daysOf(l.map(o => o.c.run!.at)), l, t: code ? `code version ${code}` : "code version not saved",
          more: `${ok} of ${l.length} ${metric.word || "right"}` };
      });
      const left = live.filter(o => !v.get(o));
      if (left.length) list.push({ b: "Still to run", l: left, t: "each will save its code version" });
      split(list, { least: list.length > 2 ? 190 : 300, gap: list.length > 2 ? 36 : 70, words: 68 });
    } else {
      const n = live.sort(byOrder), p = one(n.length, W, H);
      n.forEach((o, i) => put(o, ...p.at[i], p.R, v.get(o)!));
      order = n;
    }
    cells.forEach(o => {
      const s = seen.get(o);
      if (!s) {
        o.tal = 0;
        o.tR = o.R * 0.7;
        o.hid = true;
        return;
      }
      const isNew = o.al < 0.02, still = calm || !going;
      o.hid = false;
      [o.tx, o.ty, o.tR, o.want] = s;
      o.tal = 1;
      o.wait = still ? 0 : ((s[0] - f.left) / Math.max(W, 1)) * 0.22 + o.seed * 0.06;
      if (isNew || still) {
        o.x = o.tx;
        o.y = o.ty;
        o.R = still ? o.tR : o.tR * 0.55;
        o.vx = o.vy = 0;
      }
    });
  }

  // seconds along the bottom, one cell a chat, a line where each kind of answer must be done
  function speed(W: number, H: number, put: Put, lab: Lab, L: HTMLElement, live: Cell[], v: Map<Cell, number>) {
    const x0 = 178, px = (W - x0 - 14) / 42, bin = Math.max(1, Math.ceil(15 / px)), top = Math.floor(41 / bin);
    const sOf = (o: Cell) => o.c.run?.s ?? 0;
    const rows = TIERS.map(([t]) => {
      const b = new Map<number, Cell[]>();
      live.filter(o => o.c.run?.tier === t).sort((a, c) => sOf(a) - sOf(c)).forEach(o => {
        const k = Math.min(top, Math.floor(sOf(o) / bin)); // slower than the scale: at its end
        if (!b.has(k)) b.set(k, []);
        b.get(k)!.push(o);
      });
      return b;
    });
    const high = rows.map(b => Math.max(3, ...[...b.values()].map(l => l.length))), sum = high.reduce((a, b) => a + b, 0),
      room = H - 34 - 3 * 22;
    const Rr = Math.min((px * bin) / 1.78, 17, room / sum / 1.86), st = Rr * 1.86;
    let y = Math.max(0, (room - st * sum) / 2);
    order = [];
    TIERS.forEach(([t, name], i) => {
      y += high[i] * st + 22;
      const n = live.filter(o => o.c.run?.tier === t), late = n.filter(o => v.get(o) === 2).length,
        ph = Math.min(high[i] * st + 6, 74), at = x0 + LIMIT[t] * px;
      rows[i].forEach((l, k) => l.forEach((o, j) => {
        put(o, x0 + (k + 0.5) * bin * px, y - (j + 0.5) * st, Rr, v.get(o)!);
        order.push(o);
      }));
      const line = el("i", "rule"), pass = el("i", "rule pass");
      line.style.cssText = `left:${x0}px;top:${y + 2}px;width:${W - x0}px;height:1px`;
      pass.style.cssText = `left:${at}px;top:${y - ph + 2}px;height:${ph}px`;
      L.append(line, pass);
      lab(0, y - 44, x0 - 16, name, late ? `${n.length} chats, ${late} too slow` : `${n.length} chats, all in time`, late,
        "l");
      lab(t === "T2" ? at - 119 : at + 9, y - ph - 2, 110, "", `pass mark ${LIMIT[t]} s`, 0, "l").style.textAlign =
        t === "T2" ? "right" : "left";
    });
    for (let s = 0; s <= 40; s += 10) lab(x0 + s * px, y + 6, 60, "", s ? `${s} s` : "0");
  }

  // the number, the sentence, the pass mark, the key and the choices
  function say(fresh?: boolean) {
    const m = metric, big = $("big"), mark = $("mark"), key = $("key"), box = $("arr"), bad = wrongs();
    $("term").textContent = m.term;
    big.className = m.none ? "words" : "";
    big.textContent = m.none ? "Not measured yet" : String(m.big?.[0] ?? "");
    if (!m.none && m.big) big.append(el("span", "", m.big[1]));
    $("say").textContent = m.say;
    $("note").textContent = m.note || "";
    mark.replaceChildren();
    if (m.need && m.share != null) {
      const t = el("div", "tube"), i = el("i"), u = el("u"), share = m.share;
      i.style.width = fresh ? "0" : share * 100 + "%";
      u.style.left = m.need * 100 + "%";
      t.append(i, u);
      mark.append(t, `${percent(share, m.need)}%, pass mark ${Math.round(m.need * 100)}%`);
      if (fresh) requestAnimationFrame(() => requestAnimationFrame(() => { i.style.width = share * 100 + "%"; }));
    } else if (m.mark) mark.textContent = m.mark;
    const n = m.id === "early" ? R.summary.error_propagation.early_wrong : bad.length,
      kind = ({ speed: "slow ", selection: "", policy: "", early: "" } as Record<string, string>)[m.id] ?? "wrong ";
    $("open").hidden = !n;
    $("open").textContent = n === 1 ? `Open the ${kind}chat` : `Open the ${n} ${kind}chats`;
    if (fresh) {
      const s = $("said");
      s.style.animation = "none";
      void s.offsetWidth;
      s.style.animation = "";
    }
    key.replaceChildren();
    const all = cells.map(value), w = m.key || ["right", "wrong"], rep = cells.filter(o => o.c.rep),
      left0 = !["parts", "speed", "early"].includes(m.own || "");
    if (!isBars(m) && (!m.none || m.own === "repeat"))
      ([[1, w[0]], [2, w[1]], [0, "not run yet"]] as [number, string][]).forEach(([x, t]) => {
        const c = m.own === "repeat" ? rep.filter(o => (!o.c.run ? 0 : o.c.run.ok ? 1 : 2) === x).length
          : all.filter(q => q === x).length;
        if (!t || (x === 0 && !left0) || (x === 0 && !c)) return;
        const li = el("li");
        li.append(hex("k" + x), el("b", "", c), el("span", "", t));
        li.onpointerenter = () => { hi = x; wake(); };
        li.onpointerleave = () => { hi = null; wake(); };
        key.append(li);
      });
    box.replaceChildren();
    if (m.arr)
      ARR.forEach((a, i) => {
        if (i === 3 && !hasWhy()) return;
        const q = el("button", "", a);
        q.setAttribute("aria-pressed", String(i === arr));
        q.onclick = () => { arr = i; asList = false; go(); };
        box.append(q);
      });
    $("aslist").hidden = !gl || !!m.none || isBars(m);
    $("aslist").textContent = asList ? "Back to the picture" : "See as a list";
    root.querySelectorAll<HTMLElement>("#nav button").forEach(q => q.setAttribute("aria-current",
      String(q.dataset.id === m.id)));
  }

  function list() {
    root.querySelector("#rows")?.remove();
    if (!asList) return;
    const box = el("div"), t = el("table"), h = el("tr");
    box.id = "rows";
    ["Chat", "Writing style", "Result", "What went wrong", "Answer"].forEach(x => {
      const th = el("th", "", x);
      th.scope = "col";
      h.append(th);
    });
    t.append(h);
    cells.filter(o => value(o) > 0).sort((a, b) => value(b) - value(a) || byOrder(a, b)).forEach(o => {
      const r = el("tr"), b = el("button", "", o.c.title + (o.t > 1 ? `, try ${o.t}` : "")), name = el("td"),
        res = el("td");
      b.onclick = () => open(o);
      name.append(b);
      res.append(hex("k" + value(o)), result(value(o)));
      r.append(name, el("td", "", styleOf(o.c.style)), res, el("td", "", value(o) === 2 && !o.c.run?.ok
        ? tell(o.c, metric.id) : ""), el("td", "", o.c.run?.s != null ? o.c.run.s.toFixed(1) + " s" : ""));
      t.append(r);
    });
    box.append(t);
    $("field").append(box);
  }
  const result = (v: number) => (metric.key ? metric.key[v - 1] : ["right", "wrong"][v - 1])
    .replace(/^chats (with|that) |^with /, "");

  function go(fresh?: boolean) {
    if (Live.on) return;
    if (!metric.arr || (arr === 3 && !hasWhy())) arr = 0;
    if (!gl) asList = !metric.none && !isBars(metric); // no graphics card: the list stands in for the picture
    say(fresh);
    place();
    if (asList) {
      cells.forEach(o => { o.tal = 0; o.hid = true; });
      $("field").querySelectorAll(".lab,.rule,.bars,.start,.stop").forEach(e => e.remove());
    }
    list();
    tip(null);
    hash();
    wake(3);
  }
  function pick(m: Metric) {
    metric = m;
    if (m.none || isBars(m)) asList = false;
    endIntro();
    if (openCell) close();
    go(true);
  }

  // one chat, on the paper
  const paper: Paper = { edge: 392, drop: [0, 0, 0, 0], tint: HONEY, bulge: [300, 0, 90], wave: [300, 0, 0], fly: null,
    bv: 0 };
  function open(o: Cell, still?: boolean) {
    const c = o.c, r = c.run;
    if (!r) return;
    endIntro();
    openCell = o;
    const w = r.ok ? null : why(c), v = value(o),
      set = metric.none ? [o] : v === 2 ? wrongs() : order.filter(q => q.c.run && value(q) === v),
      i = set.indexOf(o), box = $("chat");
    $("index").hidden = true;
    box.hidden = false;
    box.replaceChildren();
    box.style.animation = "none";
    void box.offsetWidth;
    box.style.animation = "";
    const top = el("div", "top"), back = el("button", "link", "All metrics");
    back.onclick = () => { close(); go(); };
    top.append(back, el("h2", "", c.title), el("p", "sub", `${typeOf(c.type).replace(/([^?])$/, "$1.")} `
      + `${styleOf(c.style)}.${c.rep ? ` Try ${c.t}.` : ""}`));
    const feedBox = el("div"), y = el("div", "why" + (r.ok ? "" : " bad")), s = el("strong");
    feedBox.id = "feed";
    s.append(hex(""), r.ok ? `Right: all ${r.good} checks passed` : "What went wrong");
    y.append(s);
    if (!r.ok) {
      (w?.say || []).forEach(q => y.append(el("p", "say", q[1])));
      y.append(el("p", "", `${faultWords(faultOf(c))} The other ${r.good} checks passed.`));
    }
    if (metric.id === "speed" && r.s != null)
      y.append(el("p", "", `The last answer took ${r.s.toFixed(1)} seconds. The pass mark is ${LIMIT[r.tier]}.`));
    if (metric.id === "selection" && v === 2)
      y.append(el("p", "", "It planned a check this kind of case has no use for. That cost time; it did not make the "
        + "answer wrong."));
    feedBox.append(y);
    r.turns.forEach(t => {
      const b = el("div", "b " + t.who, t.text);
      if (t.photo) b.append(el("small", "", "photo attached"));
      feedBox.append(b);
    });
    const foot = el("div", "foot"), pv = el("button", "link", "Previous"), nx = el("button", "link", "Next");
    pv.disabled = i <= 0;
    nx.disabled = i < 0 || i >= set.length - 1;
    pv.onclick = () => open(set[i - 1]);
    nx.onclick = () => open(set[i + 1]);
    foot.append(pv, el("span", "", i < 0 ? "" : `${i + 1} of ${set.length}`), nx);
    box.append(top, feedBox, foot);
    if (!still && !calm && gl && paper.edge > 1 && !asList) {
      paper.fly = { t: 0, x: o.x, y: o.y, r: Math.min(o.R * 0.8, 24) };
      paper.tint = o.want === 2 ? RED : HONEY;
    }
    tip(null);
    hash();
    wake(3);
  }
  function close() {
    openCell = null;
    $("chat").hidden = true;
    $("index").hidden = false;
  }

  function tip(o: Cell | null) {
    const t = $("tip");
    if (!o) {
      t.hidden = true;
      return;
    }
    const v = value(o), r = o.c.run;
    const words = !r ? (o.t > 1 ? `Try ${o.t}: not run yet` : "Not run yet")
      : metric.none ? `Try ${o.t}: ${r.ok ? "right" : "wrong"}`
      : metric.id === "speed" && r.s != null ? `Answered in ${r.s.toFixed(1)} s`
      : (v === 2 && !r.ok && metric.id !== "selection") || metric.id === "early" ? tell(o.c, metric.id)
      : result(v)[0].toUpperCase() + result(v).slice(1);
    t.replaceChildren(el("b", "", o.c.title), el("span", "", words));
    t.hidden = false;
    const b = t.getBoundingClientRect(), up = o.y - o.R * 1.25 - b.height;
    t.style.transform = `translate(${Math.min(innerWidth - b.width - 12, Math.max(8, o.x - b.width / 2))}px,`
      + `${up < 8 ? o.y + o.R * 1.35 : up}px)`;
  }
  function near(x: number, y: number) {
    let b: Cell | null = null, d = 1e9;
    cells.forEach(o => {
      if (o.hid || o.al < 0.3) return;
      const q = Math.hypot(o.x - x, o.y - y);
      if (q < d) {
        d = q;
        b = o;
      }
    });
    const best = b as Cell | null;
    return best && d < Math.max(best.R * 1.02, 12) ? best : null;
  }
  const canOpen = (o: Cell | null): o is Cell => !!o && !!o.c.run;

  const light = [0, 0], aim = [0, 0], eye: Vec3 = [900, 450, 1250];
  let last = 0, until = 0, time = 0, moved = false, frameId = 0;
  const on = (t: EventTarget, type: string, fn: (e: never) => void, passive = false) =>
    t.addEventListener(type, fn as EventListener, { signal, passive });
  on(window, "pointermove", (e: PointerEvent) => {
    aim[0] = e.clientX;
    aim[1] = e.clientY;
    moved = true;
    if (Live.on) return;
    const o = !asList && $("field").contains(e.target as Node) ? near(e.clientX, e.clientY) : null;
    if (o !== hover) {
      hover = o;
      $("field").style.cursor = canOpen(o) ? "pointer" : "";
      tip(o);
    }
    wake(1.4);
  }, true);
  on($("field"), "click", (e: MouseEvent) => {
    if (asList || Live.on) return;
    const o = near(e.clientX, e.clientY);
    if (canOpen(o)) open(o);
  });
  on($("field"), "keydown", (e: KeyboardEvent) => {
    if (asList || Live.on) return;
    if (e.key === "Enter" && canOpen(hover)) return open(hover);
    const d = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string,
      number[]>)[e.key];
    if (!d) return;
    e.preventDefault();
    let b: Cell | null = hover ? null : wrongs()[0] || order[0], best = 1e9;
    const from = hover;
    if (from)
      cells.forEach(o => {
        if (o.hid || o === from) return;
        const x = o.tx - from.tx, y = o.ty - from.ty, a = x * d[0] + y * d[1], s = Math.abs(x * d[1] - y * d[0]);
        if (a > 2 && a + s * 2 < best) {
          best = a + s * 2;
          b = o;
        }
      });
    if (b) {
      hover = b;
      tip(b);
      wake(1);
    }
  });
  on($("field"), "blur", () => {
    if (Live.on) return;
    hover = null;
    tip(null);
    wake();
  });
  on(window, "keydown", (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      if (Live.on) Live.back();
      else if (openCell) {
        close();
        go();
      }
    }
    endIntro();
  });
  on(window, "pointerdown", () => endIntro());
  function endIntro() {
    if (!intro) return;
    intro = false;
    cells.forEach(o => { o.wait = Math.min(o.wait, 0.15); });
    if (metric.big) ($("big").firstChild as Text).nodeValue = String(metric.big[0]);
  }

  function wake(s = 1) {
    until = Math.max(until, performance.now() + s * 1000);
    if (!last && (gl || Live.on) && !signal.aborted) {
      last = performance.now();
      frameId = requestAnimationFrame(frame);
    }
  }
  function frame(now: number) {
    if (signal.aborted) return;
    const dt = Math.max(0.001, Math.min(0.034, (now - last) / 1000)), f = dt / 2, st = $("stage").getBoundingClientRect(),
      mx = st.left + st.width / 2, my = st.top + st.height / 2, draw: Cell[] = [];
    last = now;
    time += dt;
    let busy = false, landed = 0;
    for (const i of [0, 1]) {
      light[i] += (aim[i] - light[i]) * Math.min(1, dt * 7);
      const m = i ? my : mx;
      eye[i] += (m + (light[i] - m) * 0.55 - eye[i]) * Math.min(1, dt * 5);
    }
    cells.forEach(o => {
      if (o.wait > 0) {
        o.wait -= dt;
        busy = true;
      }
      const free = o.wait <= 0 || intro;
      if (o.wait <= 0 && o.kind !== o.want) {
        o.tl = 0;
        if (o.lv < 0.2) {
          o.kind = o.want;
          o.bad = o.want === 2 ? 1 : 0;
        }
      }
      if (o.kind === o.want) o.tl = o.want ? 0.93 : 0;
      if (o.kind === 1 && o.lv > 0.3) landed++;
      const up = Math.min(70, Math.hypot(o.vx, o.vy) * 0.07) + (o === hover ? 26 : 0) + (o === openCell ? 34 : 0);
      for (let h = 0; h < 2; h++) {
        let ax = 0, ay = 0;
        if (free) {
          ax = 95 * (o.tx - o.x) - 15.5 * o.vx;
          ay = 95 * (o.ty - o.y) - 15.5 * o.vy;
          o.vx += ax * f;
          o.vy += ay * f;
          o.x += o.vx * f;
          o.y += o.vy * f;
          o.vR += (120 * (o.tR - o.R) - 19 * o.vR) * f;
          o.R += o.vR * f;
        }
        o.vz += (150 * (up - o.z) - 21 * o.vz) * f;
        o.z += o.vz * f;
        // what is in the cell leans against the way the cell is pushed, then settles
        o.wx += (-160 * o.sx - 5.5 * o.wx - ax * 0.0042) * f;
        o.wy += (-160 * o.sy - 5.5 * o.wy - ay * 0.0042) * f;
        o.sx = Math.max(-0.7, Math.min(0.7, o.sx + o.wx * f));
        o.sy = Math.max(-0.7, Math.min(0.7, o.sy + o.wy * f));
      }
      const near1 = (r: number) => Math.min(1, dt * r), dim = hi != null && o.kind !== hi ? 0.2 : 1;
      o.lv += (o.tl - o.lv) * near1(o.tl > o.lv ? 6 : 15);
      o.al += (o.tal * dim - o.al) * near1(o.hid ? 9 : 7);
      o.sel += ((o === openCell || o === hover ? 1 : 0) - o.sel) * near1(14);
      o.hov += ((o === hover ? 1 : 0) - o.hov) * near1(12);
      if (!o.hid && (Math.abs(o.tl - o.lv) > 0.004 || Math.abs(o.vx) + Math.abs(o.vy) > 0.4
        || Math.abs(o.sx) + Math.abs(o.sy) > 0.004 || o.kind !== o.want)) busy = true;
      if (o.al > 0.004) draw.push(o);
    });
    if (Live.on) {
      Live.step(dt);
      busy = true;
    }
    if (gl) draw.sort((a, b) => a.z - b.z).forEach((o, n) => gl.data.set([o.x, o.y, o.z, o.R, o.lv, o.bad, o.al, o.sel,
      o.sx, o.sy, o.seed, o.hov], n * 12));
    if (intro && metric.big) {
      const n = Number(metric.big[0]);
      ($("big").firstChild as Text).nodeValue = String(Math.min(landed, n));
      if (landed >= n) intro = false;
    }
    const P = paper;
    if (P.fly) {
      const q = P.fly, t = Math.min(1, (q.t += dt / 0.52)), k = t * t * (3 - 2 * t),
        y1 = Math.min(innerHeight - 160, Math.max(150, q.y * 0.6 + 110));
      busy = true;
      P.drop = [q.x + (P.edge - 34 - q.x) * k, q.y + (y1 - q.y) * k - Math.sin(t * Math.PI) * 46,
        q.r * Math.min(1, t / 0.16), 1];
      if (t >= 1) {
        P.wave = [y1, 8, 0];
        P.bulge = [y1, 24, 70];
        P.fly = null;
        P.drop = [0, 0, 0, 0];
      }
    }
    if (Math.abs(P.bulge[1]) > 0.2 || Math.abs(P.bv) > 2) {
      P.bv += (-260 * P.bulge[1] - 13 * P.bv) * dt;
      P.bulge[1] += P.bv * dt;
      busy = true;
    } else P.bulge[1] = P.bv = 0;
    if (P.wave[1] > 0.1) {
      P.wave[1] *= Math.exp(-dt * 3.4);
      P.wave[2] += dt * 9;
      busy = true;
    } else P.wave[1] = 0;
    if (gl) gl.draw(draw.length, { eye, light: [light[0], light[1]], time, edge: P.edge, drop: P.drop, tint: P.tint,
      bulge: P.bulge, wave: P.wave });
    if (busy || now < until) frameId = requestAnimationFrame(frame);
    else last = 0; // at rest nothing is drawn, so the fan stays quiet
  }
  function size() {
    paper.edge = innerWidth > 940 ? $("paper").getBoundingClientRect().right : 0;
    if (gl) gl.size(innerWidth, innerHeight);
    if (!moved) {
      const s = $("stage").getBoundingClientRect();
      aim[0] = light[0] = s.left + s.width * 0.3;
      aim[1] = light[1] = s.top + s.height * 0.36;
      eye[0] = s.left + s.width / 2;
      eye[1] = s.top + s.height / 2;
    }
    if (Live.on) {
      Live.size();
      return wake(1);
    }
    const g = going;
    going = false;
    if (asList) go();
    else place();
    going = g;
    wake(1);
  }
  // the address says what is shown, so a link opens it again: #metric/arrangement, then the chat open or "list"
  function hash() {
    const o = openCell ? `chat=${encodeURIComponent(openCell.c.id)}&try=${openCell.t}` : asList ? "list" : "";
    try {
      history.replaceState(null, "", "#" + [metric.id, arr, o].join("/").replace(/\/$/, ""));
    } catch {
      /* a page that cannot change its address keeps the last one */
    }
  }

  function menu() {
    const sum = $("sum"), days = daysOf(runs.map(r => r.at)), now = R.code && R.code !== "unknown" ? R.code : null;
    const changed = now && runs.length && !runs.every(r => r.code === now) ? "; the code has changed since" : "";
    sum.replaceChildren();
    $("nav").replaceChildren();
    $("rest").hidden = true;
    sum.append(el("b", "", `${M.length} metrics. `), `${M.filter(m => m.short).length} miss their pass mark, `
      + `${M.filter(m => m.none).length} ${M.filter(m => m.none).length === 1 ? "is" : "are"} not measured yet. `
      + (runs.length ? `From ${runs.length} ${runs.length === 1 ? "chat" : "chats"} on ${days}${changed}.`
        : "No chat has run yet."));
    Q.forEach(([q, ms]) => {
      $("nav").append(el("h3", "", q));
      ms.forEach(m => {
        const b = el("button", m.none ? "none" : m.short ? "short" : "");
        b.dataset.id = m.id;
        b.append(el("span", "", m.term));
        if (m.short) {
          const h = hex("");
          h.title = "misses its pass mark";
          b.append(h);
        }
        b.append(el("b", "", m.none ? "not yet" : m.val));
        b.onclick = () => pick(m);
        $("nav").append(b);
      });
    });
  }
  // tests or live: the same paper and the same comb
  function setMode(m: string, h?: string[]) {
    if ((m === "live") === Live.on && !h) return;
    endIntro();
    tip(null);
    hover = null;
    if (m === "live") {
      if (openCell) close();
      cells.forEach(o => { o.tal = 0; o.al = 0; o.hid = true; });
      $("chat").hidden = true;
      $("index").hidden = false;
      Live.enter(h);
    } else {
      Live.leave();
      asList = false;
      menu();
      arr = 0;
      go(true);
    }
    root.querySelectorAll<HTMLElement>("#mode button").forEach(b => b.setAttribute("aria-pressed",
      String(b.dataset.mode === m)));
    wake(3);
  }

  const shared: Shared = { $, el, hex, calm, gl, paper, HONEY, RED, feed: () => feed, chats: () => chats,
    metric: id => M.find(m => m.id === id), wake, signal, setKey };
  const Live: LiveSide = makeLive(shared);

  root.querySelectorAll<HTMLElement>("#mode button").forEach(b => { b.onclick = () => setMode(b.dataset.mode || ""); });
  $("open").onclick = () => {
    const l = metric.id === "early" ? order : wrongs();
    if (l[0]) open(l[0]);
  };
  $("aslist").onclick = () => {
    if (Live.on) return Live.toggleList();
    asList = !asList;
    go();
  };
  on(window, "resize", size);

  // the chat a link names (#chat=<id>&try=<n>, as `hm-evals causes` prints it), or what the address says
  function fromHash() {
    const raw = location.hash.slice(1);
    if (raw.startsWith("chat=")) {
      const q = new URLSearchParams(raw);
      return { h: ["success", "0"], chat: keyOf(q.get("chat") || "", Number(q.get("try") || 1)) };
    }
    const h = raw.split("/"), rest = h.slice(2).join("/");
    if (rest.startsWith("chat=")) {
      const q = new URLSearchParams(rest);
      return { h: [h[0], h[1], ""], chat: keyOf(q.get("chat") || "", Number(q.get("try") || 1)) };
    }
    return { h, chat: null };
  }

  document.fonts.ready.then(() => {
    if (signal.aborted) return;
    const { h, chat } = fromHash();
    if (h[0] === "live") {
      going = true;
      size();
      return setMode("live", h);
    }
    menu();
    root.querySelector("#mode button")?.setAttribute("aria-pressed", "true");
    if (h[0]) {
      metric = M.find(m => m.id === h[0]) || M[0];
      arr = metric.arr ? Math.min(4, +h[1] || 0) : 0;
      if (arr === 3 && !hasWhy()) arr = 0;
      asList = h[2] === "list";
    }
    if (!gl) asList = true;
    say(false);
    size();
    going = true;
    const asked = chat ? byKey.get(chat) : null;
    if (asked) open(asked, true);
    if (!h[0] && !chat && !calm && gl && metric.big) {
      intro = true;
      ($("big").firstChild as Text).nodeValue = "0";
      const ran = cells.filter(o => o.c.run).length;
      order.forEach((o, i) => {
        o.R = o.tR * 0.2;
        o.wait = o.want ? 0.55 + 2.3 * Math.pow(i / Math.max(1, ran), 0.8) : 0;
      });
    } else cells.forEach(o => {
      o.kind = o.want;
      o.bad = o.want === 2 ? 1 : 0;
      o.lv = o.want ? 0.93 : 0;
      o.al = o.tal;
      o.wait = 0;
    });
    wake(4);
  });

  return {
    update(f: Feed) {
      // the Tests side shows the results and the marks only: news of what runs now leaves it as it is
      if (!Live.on && f.results.made === R.made && JSON.stringify(f.marks) === JSON.stringify(feed.marks)) {
        feed = f;
        return;
      }
      const was = openCell?.c.key;
      load(f);
      kindsOf.clear();
      if (Live.on) {
        Live.update();
        return;
      }
      menu();
      const keep = was ? byKey.get(was) : null;
      if (keep && keep.c.run) open(keep, true);
      else if (openCell) close();
      say(false);
      place();
      list();
      wake(2);
    },
    stop() {
      stop.abort();
      cancelAnimationFrame(frameId);
      Live.stop();
      document.body.classList.remove("live", "nogl");
    },
  };
}
