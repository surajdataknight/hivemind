// the live map: draws one story of the chat on the hive and moves it along. it is told the stories (live.ts reads
// them from the agents service) and which one to show; the chat itself is the page's. it only draws.

import { KIND, P, nameOf } from "./parts";
import { createScene, MILK_AT, TOP, type Frame, type Scene } from "./scene";
import { build, clamp, H, IDS, linesAt, mix, place, ss, stepAt, storyAt, type Built } from "./story";
import type { Step, Story } from "./types";

export const CHAT = 380; // the chat's width in css px: its paper is the liquid's left sheet
const SHEET = 380;
const BOARD_PX = 22.5, BOARD_MIN = 15, BOARD_FITS = 250; // the board's words in css px, and the height they fit in

export type Hooks = {
  /** where on the chat's edge a story's message leaves (out) or its answer lands (in, the first answer is 0), in css
   * px down the page */
  edge: (which: "out" | "in", messageId: string, answer: number) => number;
  /** the drop with the first answer reached the chat */
  landed: (messageId: string) => void;
  /** the page is holding this answer until it lands: play the rest faster */
  hurry: (messageId: string) => boolean;
  /** the story moved to another step (as stepAt counts), or another answer landed or was taken back */
  moment?: (messageId: string, step: number, answered: number) => void;
};

export type LiveMap = {
  show: (stories: Story[], selected: string | null) => void;
  lock: (locked: boolean) => void;
  ripple: (y: number, px: number) => void;
  destroy: () => void;
};

const esc = (s: unknown) => String(s).replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const typing = (el: EventTarget | null) =>
  el instanceof HTMLElement && (el.closest("input, textarea, select, [contenteditable]") !== null);
const secs = (ms: number) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

/** none when the browser cannot draw it (no webgl): the page shows the plain chat instead. */
export function createMap(root: HTMLElement, hooks: Hooks): LiveMap | null {
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  root.innerHTML = `<canvas class="gl" aria-hidden="true"></canvas>
<div class="names" role="group" aria-label="Map of HiveMind's ${IDS.length} parts"></div>
<header class="top"><h2>Inside HiveMind</h2><p class="key"></p></header>
<section class="foot" aria-label="What is happening">
 <div class="track" hidden></div>
 <div class="say"><div class="words"><h3 class="said" aria-live="polite"></h3><p class="here"></p>
  <button class="link moreb" hidden>More about this step</button><p class="took" hidden></p></div>
 <div class="ctl" hidden><button class="prev" aria-label="Step back">‹</button><button class="play">Play</button>
  <button class="next" aria-label="Step forward">›</button></div></div>
</section>
<aside class="more" aria-label="More about this step"></aside>`;
  const $ = <T extends HTMLElement = HTMLElement>(s: string) => root.querySelector(s) as T;
  const canvas = $<HTMLCanvasElement>(".gl");
  let scene: Scene;
  try {
    scene = createScene(canvas);
  } catch (e) {
    console.warn(e);
    root.innerHTML = "";
    return null;
  }

  // names on the cells
  const count = (k: string) => IDS.filter((i) => P[i][3] === k).length;
  $(".key").innerHTML = `<span class="y">${count("llm")} parts use an LLM</span><span>${count("code")} plain-code parts</span>`;
  $(".names").innerHTML =
    [["Understand", -4, -1.95], ["Check", 0, -2.95], ["Decide and act", 3.5, -1.95]]
      .map(([t, x, y]) => `<p class="lobe" data-x="${x}" data-z="${(y as number) * H}">${t}</p>`).join("")
    + '<div class="board"></div>'
    + IDS.map((id) => `<button class="cell ${P[id][3]}" data-id="${id}" aria-label="${esc(nameOf(id))}">`
      + `${P[id][2].map(esc).join("<br>")}</button>`).join("")
    + '<div class="cell man" data-id="man">Customer care<br>executive</div>';
  const tags = Object.fromEntries([...root.querySelectorAll<HTMLElement>(".cell")].map((e) => [e.dataset.id!, e]));
  const lobes = [...root.querySelectorAll<HTMLElement>(".lobe")], board = $(".board");

  // state
  let stories: Story[] = [], cur: string | null = null, built: Built = build([]), sig = "";
  let t = 0, want = 0, mode: "rest" | "play" | "go" | "scrub" = "rest", hold = 0, dir = 1, lastInput = 0, speed = 1;
  let pick: string | null = null, more = false, locked = true, open = 1, sheet = 0, sheetV = 0;
  let wave: { y: number; px: number; at: number } | null = null;
  const pointer = { x: 0, y: 0, on: 0, to: 0 };
  let intro = 0, awake = 60, raf = 0, landedFor: string | null = null, told = 0, toldStep = -1;
  const K = () => built, N = () => built.n, playing = () => mode === "play";
  const story = () => stories.find((s) => s.message_id === cur) ?? null;
  const wake = (n = 30) => {
    awake = Math.max(awake, n);
  };
  const changed = () => {
    shownWords = "";
    wake();
  };

  // words
  let said = "";
  function speak(head: string, text: string) {
    if (said === head + text) return;
    said = head + text;
    const h = $(".said");
    h.setAttribute("aria-label", head);
    h.innerHTML = head.split(" ").map((w, i) => `<span class="w" aria-hidden="true" style="--i:${i}"><span>${esc(w)}</span></span>`).join(" ");
    const old = $(".here"), p = old.cloneNode() as HTMLElement;
    p.textContent = text;
    old.replaceWith(p);
  }
  const what = (s: Step) => s.why || (s.at.length ? P[s.at[s.at.length - 1]]?.[4] ?? "" : "");
  let shownWords = "";
  function words() {
    const n = stepAt(K(), t), s = n ? K().steps[n - 1] : null, st = story();
    const key = [cur, n, s && s.title + s.why + s.detail + s.state, pick, more, mode, t >= N(), locked, st?.running].join();
    if (key === shownWords) return;
    shownWords = key;
    if (pick) {
      const [, , nm, k, d] = P[pick];
      speak(nm.join(" "), d + " " + KIND[k]);
    } else if (s) speak(s.title, what(s));
    else if (cur) speak("A message arrives", "It leaves the chat and becomes a case.");
    else if (locked) speak("Inside HiveMind", "The map shows what HiveMind does with each message, the risk check included, so it needs the panel key.");
    else speak("Send a message and watch it become a case",
      "It runs through the real HiveMind, and its steps show here as they happen. Or watch an example. Click any cell to see what it does.");
    $(".moreb").hidden = !s || !!pick || more;
    const took = $(".took");
    took.hidden = !st || st.took_ms === null || t < N() || !!pick;
    if (st && st.took_ms !== null)
      took.textContent = `HiveMind answered in ${secs(st.took_ms)}, ` + (st.asked ? `with ${st.asked} call${st.asked > 1 ? "s" : ""} to a cloud LLM.` : "with no cloud LLM.");
    if (s) $(".more").innerHTML = `<button class="link shut">Close</button><h3>${esc(s.title)}</h3>`
      + (s.detail ? `<p>${esc(s.detail)}</p>` : "") + (s.state === "done" || s.state === "failed" ? `<p><b>${esc(s.by)}.</b></p>` : "")
      + s.asks.map(([x, y]) => `<p><b>${esc(nameOf(x))}:</b> ${esc(y)}</p>`).join("")
      + s.unused.map(([x, y]) => `<p><b>Not ${esc(nameOf(x))}:</b> ${esc(y)}.</p>`).join("")
      + (s.saved ? `<p><b>Saved with the case as:</b> ${esc(s.saved)}</p>` : "");
    const showMore = more && !!s && !pick;
    $(".more").classList.toggle("in", showMore);
    $(".more").inert = !showMore;
    root.style.setProperty("--sheet", (showMore ? SHEET : 0) + "px");
    $(".play").textContent = playing() ? "Pause" : cur && t >= N() && N() ? "Replay" : "Play";
    $(".ctl").hidden = $(".track").hidden = !cur || !N();
  }

  // the track: one bar a step
  let bars: HTMLElement[] = [], full: number[] = [];
  function track() {
    $(".track").innerHTML = K().steps.map((x, i) => `<button data-n="${i + 1}" aria-label="Step ${i + 1} of ${N()}: ${esc(x.title)}"><i></i></button>`).join("")
      + '<span class="peek" aria-hidden="true"></span>';
    bars = [...root.querySelectorAll<HTMLElement>(".track i")];
    full = [];
  }
  function trackAt() {
    bars.forEach((b, i) => {
      const v = +clamp(t - i).toFixed(3);
      if (full[i] !== v) {
        full[i] = v;
        b.style.setProperty("--p", String(v));
      }
    });
  }

  // moving through a story
  function stop() {
    mode = "rest";
    want = t > 0 && t < N() ? Math.ceil(t - 0.001) : t;
    changed();
  }
  function go(k: number, boost = 1.2) {
    if (!N()) return;
    mode = "go";
    pick = null;
    want = clamp(k, 1, N());
    speed = boost;
    if (calm.matches) t = want;
    changed();
  }
  function play() {
    if (playing()) return stop();
    pick = null;
    if (t >= N()) {
      t = 0;
      hold = 500;
    } else hold = 0;
    mode = "play";
    want = Math.floor(t + 0.001) + (hold ? 0 : 1);
    speed = 1;
    changed();
  }
  const dwell = (n: number) => {
    const s = K().steps[n - 1];
    if (!s) return 0;
    return clamp(700 + (s.title.length + s.why.length) * 18, 2200, 3900) + (s.also.includes("progress") ? 1300 : 0);
  };
  // while the page holds the answer, the steps up to it play fast enough to land it by a fixed time, about 6 s after
  // the run ended; a run still going is followed at most 3 times as fast
  let due = 0;
  const pace = () => {
    if (!cur || !hooks.hurry(cur)) {
      due = 0;
      return 1;
    }
    const lands = built.says.length ? built.says[0] + 1 : N();
    let left = Math.max(0, hold);
    for (let n = Math.floor(t) + 1; n <= lands; n++) left += K().dur[n - 1] * 1000 + (n < lands ? dwell(n) : 0);
    if (story()?.running) return clamp(left / 6000, 1, 3);
    due ||= performance.now() + 6000;
    return clamp(left / Math.max(400, due - performance.now()), 1, 12);
  };

  function advance(dt: number) {
    if (!cur) return;
    if (mode === "scrub") {
      if (performance.now() - lastInput > 320 && !dragging) {
        want = clamp(dir > 0 ? Math.ceil(want - 0.02) : Math.floor(want + 0.02), 1, N());
        mode = "go";
        speed = 1.5;
        changed();
      } else {
        t = Math.abs(want - t) < 0.0005 ? want : mix(t, want, 1 - Math.exp(-dt * 11));
        return;
      }
    }
    const p = playing() ? pace() : 1;
    if (t !== want) {
      if (calm.matches) {
        t = want;
        return;
      }
      const gap = want - t, i = clamp(Math.floor(gap < 0 ? t - 1e-6 : t), 0, N() - 1);
      const d = (dt / K().dur[i]) * speed * p * (gap < 0 ? 1.7 : 1) * Math.max(1, Math.abs(gap) * 1.5);
      t = Math.abs(gap) <= d ? want : t + Math.sign(gap) * d;
      if (t === want) {
        if (playing() && t > 0) hold = dwell(t);
        changed();
      }
    } else if (playing()) {
      hold -= dt * 1000 * p;
      if (hold <= 0) {
        if (t < N()) want = t + 1;
        else if (!story()?.running) {  // a running story waits here for its next step
          mode = "rest";
          changed();
        }
      }
    }
  }

  // drawing
  let boardShown = "", S: Frame = {};
  function boardAt() {
    const b = cur ? linesAt(K(), t) : null, s = b ? K().steps[b.step] : null;
    const key = cur + "|" + (s ? s.id + JSON.stringify(s.board) : "");
    if (key !== boardShown) {
      boardShown = key;
      if (s) {
        board.innerHTML = `<h3 class="wait">${esc(s.head || "Case board")}</h3>` + s.board.map((l) => l.big
          ? `<big class="wait">${esc(l.text)}</big>` : `<div class="wait${l.strong ? " strong" : ""}">${esc(l.text)}</div>`).join("");
        void board.offsetWidth;
      } else board.innerHTML = "<h3>Case board</h3>" + (cur ? "" : "<div>where every finding is shared</div>");
      board.classList.toggle("lit", !!s);
      // long item names wrap: smaller words, so the board stays inside its ring of cells
      const tall = () => [...board.children].reduce((n, e) => n + (e as HTMLElement).offsetHeight, 0);
      board.style.fontSize = "";
      for (let px = BOARD_PX; tall() > BOARD_FITS && px > BOARD_MIN; ) board.style.fontSize = (px -= 1.5) + "px";
    }
    if (b) [...board.children].forEach((e, i) => {
      const off = i > b.shown;
      (e as HTMLElement).style.transitionDelay = b.step === K().fills ? "0s" : i * 70 + "ms";
      if (e.classList.contains("wait") !== off) e.classList.toggle("wait", off);
    });
    return !!b;
  }
  const pa: number[] = [], pb: number[] = [], pc: number[] = [];
  function lay(e: HTMLElement, x: number, y: number, z: number, w: number, h: number, unit: number) {  // flat on the hive
    const x0 = x - w / unit / 2, z0 = z - h / unit / 2;
    scene.project(x0, y, z0, pa);
    scene.project(x0 + 1, y, z0, pb);
    scene.project(x0, y, z0 + 1, pc);
    e.style.transform = `matrix(${((pb[0] - pa[0]) / unit).toFixed(4)},${((pb[1] - pa[1]) / unit).toFixed(4)},`
      + `${((pc[0] - pa[0]) / unit).toFixed(4)},${((pc[1] - pa[1]) / unit).toFixed(4)},${pa[0].toFixed(2)},${pa[1].toFixed(2)})`;
  }
  let eased: typeof scene.view | null = null;
  function camera(dt: number) {
    const v = scene.view, W = innerWidth, Hh = innerHeight, small = Hh <= 780, o = open;
    const foot = mix(small ? 196 : 232, small ? 190 : 250, o), topPad = mix(34, 0, o);
    const f = S.focus || [0, 0, 1], p = pick ? [...place(pick), 1.7] : f, side = sheet / SHEET;
    const zoom = mix(p[2], 1.08, o * (pick ? 0 : 1)), lean = pick ? 0.9 : mix(clamp((1 - 1 / zoom) * 2.2), 1, side);
    const tilt = mix(mix(0.34, 0.46, S.end || 0), 0.74, o) - (pick ? 0.06 : 0), yaw = mix(pick ? 0 : f[0] * 0.006, -0.2, o);
    const px = pointer.on * (pointer.x / W - 0.6), py = pointer.on * (pointer.y / Hh - 0.5);
    const reach = 5.9 * (1 - 1 / zoom), x = pick ? p[0] * lean : mix(clamp(p[0] * lean, -reach, reach), p[0], side);
    const to = { x: x + (o && !pick ? 0.1 * o : 0), z: p[1] * lean, tilt: tilt - py * 0.07, yaw: yaw + px * 0.1,
      dist: scene.fit(W - CHAT - 44, Hh - foot - topPad - 20, mix(tilt, 0.55, o)) / zoom,
      cx: CHAT + (W - CHAT - sheet) / 2, cy: topPad + (Hh - foot - topPad) / 2 + 8 };
    if (!eased || calm.matches) eased = { ...to };
    let far = 0;
    const k = 1 - Math.exp(-dt * 5.2), e = eased as Record<string, number>;
    for (const [q, value] of Object.entries(to)) {
      const d = value - e[q];
      e[q] += d * k;
      far = Math.max(far, Math.abs(d) / (q[0] === "c" ? 60 : 1));
    }
    Object.assign(v, eased);
    scene.aim();
    return far > 0.0015;
  }
  let footAt = 0;
  function frame(now: number, dt: number) {
    const U = scene.U, Hh = innerHeight;
    let busy = false;
    advance(dt);
    const toOpen = cur ? 0 : 1;
    if (open !== toOpen) {
      open = calm.matches ? toOpen : clamp(open + (Math.sign(toOpen - open) * dt) / 0.95);
      busy = true;
    }
    const o = open * open * (3 - 2 * open);
    const edge = (which: "out" | "in", i: number) =>
      scene.unproject(CHAT - 46, cur ? hooks.edge(which, cur, which === "in" ? Math.max(0, built.says.indexOf(i)) : 0) : Hh / 2);
    S = cur && N() ? storyAt(K(), t, edge) : { focus: [0, 0, 1], board: Array(7).fill(0), end: 0 };
    const sheetTo = $(".more").classList.contains("in") ? SHEET : 0;
    sheetV += ((sheetTo - sheet) * 120 - sheetV * 19) * Math.min(dt, 1 / 40);
    sheet += sheetV * Math.min(dt, 1 / 40);
    if (calm.matches) {
      sheet = sheetTo;
      sheetV = 0;
    }
    if (Math.abs(sheetTo - sheet) > 0.2 || Math.abs(sheetV) > 2) busy = true;
    else {
      sheet = sheetTo;
      sheetV = 0;
    }
    pointer.on = mix(pointer.on, pointer.to, 1 - Math.exp(-dt * 7));
    if (Math.abs(pointer.on - pointer.to) > 0.01) busy = true;
    const rise = calm.matches ? 1 : clamp((now - intro) / 1500);
    if (rise < 1) busy = true;
    for (const id in scene.nodes) {
      const n = scene.nodes[id], d = Math.hypot(n.x, n.z) / 6;
      n.rise = ss(d * 0.55, d * 0.55 + 0.4, rise);
      n.over = id === over || id === pick;
    }
    if (rise > 0.62) root.classList.remove("hush");
    if (!cur && !calm.matches) {
      S.breath = (x, z) => 0.055 * Math.sin(now / 1100 - Math.hypot(x + 5, z) * 0.9) * o;
      busy = true;
    }
    const at = scene.unproject(pointer.x, pointer.y, 0.3);
    S.pointer = [at[0], at[1], pointer.on];
    busy = camera(dt) || busy;
    U.uEdge.value.set(CHAT, innerWidth - sheet + (sheet < 0.3 ? 60 : 0));
    U.uSway.value = sheetV * 0.035;
    const foot = Hh - (cur ? (Hh <= 780 ? 196 : 232) : 150);
    U.uFoot.value = foot;
    if (foot !== footAt) {
      footAt = foot;
      root.style.setProperty("--foot", foot + "px");
    }
    if (wave) {
      const q = (now - wave.at) / 1000;
      U.uWave.value.set(wave.y, wave.px * Math.exp(-q * 2.6) * ss(0, 0.06, q), q * 15);
      busy = true;
      if (q > 2.2) {
        wave = null;
        U.uWave.value.y = 0;
      }
    }
    busy = scene.draw(S, Math.max(dt, 0.001), 1 - o) || busy;
    for (const id in tags) {
      const n = scene.nodes[id], c = id === "man" ? S.man : S.cells?.[id], h = id === "man" ? 128 : 148;
      lay(tags[id], n.x, n.y + TOP, n.z, 128, h, 128);
      const lit = (!!c && Math.max(c.on, c.done * (id === "man" ? 0 : 1)) > 0.5)
        || !!S.drops?.some((d) => d.r > 0.12 && Math.hypot(d.x - n.x, d.z - n.z) < 0.3);
      if (tags[id].classList.contains("lit") !== lit) tags[id].classList.toggle("lit", lit);
    }
    for (const l of lobes) lay(l, +l.dataset.x!, 0.1, +l.dataset.z! - 0.5 * o, 400, 38, 128);
    const lines = boardAt();
    lay(board, 0, MILK_AT * (S.board?.[0] ?? 0), 0, 330, 300, 128);
    board.style.opacity = !lines && (S.board ?? []).some((x) => x > 0.05) ? "0" : "";
    root.classList.toggle("run", !!cur);
    root.classList.toggle("quiet", (S.quiet || 0) > 0.5);
    words();
    trackAt();
    const st = story(), answered = cur ? built.says.filter((a) => t > a + 0.95).length : 0, step = cur ? stepAt(K(), t) : 0;
    if (cur && st && answered > told) ripple(hooks.edge("in", cur, answered - 1), 20);
    if (cur && (answered !== told || step !== toldStep)) hooks.moment?.(cur, step, answered);
    told = answered;
    toldStep = step;
    if (cur && st && landedFor !== cur && answered) {
      landedFor = cur;
      hooks.landed(cur);
    }
    return busy || mode === "scrub" || t !== want || playing();
  }

  let last = 0, slow = 0, seen = 0, ratio = Math.min(Math.max(1.5, devicePixelRatio || 1), 2);
  function loop(now: number) {
    raf = requestAnimationFrame(loop);
    const gap = now - last;
    last = now;
    if (awake <= 0 && !playing()) return;
    const dt = Math.min(0.05, gap / 1000);
    if (frame(now, dt)) awake = 3;
    else awake--;
    if (gap < 200) {  // a slow laptop gets fewer pixels, not fewer frames
      seen++;
      if (gap > 27) slow++;
      if (seen >= 90) {
        if (slow > 50 && ratio > 0.8) {
          ratio *= 0.8;
          size();
        }
        seen = slow = 0;
      }
    }
  }
  function size() {
    scene.resize(innerWidth, innerHeight, ratio);
    eased = null;
    wake();
  }
  function ripple(y: number, px: number) {
    if (calm.matches) return;
    wave = { y, px, at: performance.now() };
    wake();
  }

  // pointer, wheel, keys
  let over: string | null = null, dragging = false, moved = false, from = 0;
  const off: (() => void)[] = [];
  const on = <E extends Event>(target: EventTarget, type: string, f: (e: E) => void, opts?: AddEventListenerOptions) => {
    target.addEventListener(type, f as EventListener, opts);
    off.push(() => target.removeEventListener(type, f as EventListener, opts));
  };
  const tr = $(".track"), where = (e: PointerEvent) => {
    const r = tr.getBoundingClientRect();
    return clamp((e.clientX - r.left) / r.width) * N();
  };
  on<PointerEvent>(window, "pointermove", (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    pointer.to = e.clientX > CHAT + 4 && e.clientX < innerWidth - sheet ? 1 : 0;
    wake();
    if (dragging) {
      if (!moved && Math.abs(e.clientX - from) < 4) return;
      moved = true;
      mode = "scrub";
      pick = null;
      const w = clamp(where(e), 0.5, N());
      dir = w < want ? -1 : 1;
      want = w;
      lastInput = performance.now();
      changed();
    }
    const b = (e.target as HTMLElement).closest?.(".track button") as HTMLElement | null, p = tr.querySelector<HTMLElement>(".peek");
    if (p) {
      p.classList.toggle("ok", !!b && !dragging);
      if (b) {
        p.textContent = K().steps[+b.dataset.n! - 1]?.title ?? "";
        const r = tr.getBoundingClientRect(), q = b.getBoundingClientRect();
        p.style.left = clamp(q.left - r.left, 0, r.width - p.offsetWidth) + "px";
      }
    }
  });
  on(document.documentElement, "pointerleave", () => {
    pointer.to = 0;
    wake();
  });
  for (const [id, e] of Object.entries(tags)) if (id !== "man") {
    const enter = () => {
      over = id;
      wake();
    }, leave = () => {
      if (over === id) over = null;
      wake();
    };
    on(e, "pointerenter", enter);
    on(e, "focus", enter);
    on(e, "pointerleave", leave);
    on(e, "blur", leave);
    on(e, "click", () => {
      if (playing()) stop();
      pick = pick === id ? null : id;
      changed();
    });
  }
  on<WheelEvent>(window, "wheel", (e) => {
    if (!cur || !N() || e.clientX < CHAT || e.clientX > innerWidth - sheet || e.ctrlKey) return;
    const dy = e.deltaY * (e.deltaMode ? 30 : 1);
    if (!dy) return;
    if (mode !== "scrub") {
      want = t;
      mode = "scrub";
      pick = null;
      changed();
    }
    dir = Math.sign(dy);
    want = clamp(want + clamp(dy, -160, 160) * 0.0026, 1, N());
    lastInput = performance.now();
    wake();
  }, { passive: true });
  const prev = () => go(Math.ceil(t - 0.001) - 1), next = () => go(t < want ? want + 1 : Math.floor(t + 0.001) + 1);
  on($(".play"), "click", play);
  on($(".prev"), "click", prev);
  on($(".next"), "click", next);
  on($(".moreb"), "click", () => {
    if (playing()) stop();
    more = true;
    changed();
    words();
    root.querySelector<HTMLElement>(".shut")?.focus({ preventScroll: true });
  });
  on<MouseEvent>($(".more"), "click", (e) => {
    if ((e.target as HTMLElement).classList.contains("shut")) {
      more = false;
      changed();
      words();
      $(".moreb").focus();
    }
  });
  on<PointerEvent>(tr, "pointerdown", (e) => {
    from = e.clientX;
    moved = false;
    dragging = true;
  });
  on(window, "pointerup", () => {
    if (dragging) {
      dragging = false;
      lastInput = performance.now() - 300;
      setTimeout(() => {
        moved = false;
      });
      wake();
    }
  });
  on<MouseEvent>(tr, "click", (e) => {
    const b = (e.target as HTMLElement).closest("button");
    if (b && !moved) go(+b.dataset.n!);
    moved = false;
  });
  on<KeyboardEvent>(window, "keydown", (e) => {
    if (typing(e.target)) return;  // the chat's own typing keeps its keys
    if (e.key === "Escape") {
      if (pick) pick = null;
      else if (more) more = false;
      changed();
      return;
    }
    if (!cur || !N() || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowRight") next();
    else if (e.key === "ArrowLeft") prev();
    else if (e.key === " " && !(e.target as HTMLElement).closest?.("button")) {
      e.preventDefault();
      play();
    }
  });
  on(window, "resize", size);
  on(calm, "change", () => wake());

  // off we go
  let destroyed = false;
  root.classList.add("open", "hush");
  void document.fonts.ready.then(() => {
    if (!raf && !destroyed) {
      size();
      intro = performance.now() + 120;
      raf = requestAnimationFrame((x) => {
        last = x;
        loop(x);
      });
    }
  });

  function start(id: string | null) {
    cur = id;
    due = 0;
    t = want = 0;
    pick = null;
    more = false;
    landedFor = null;
    told = 0;
    toldStep = -1;
    built = build(story()?.steps ?? []);
    sig = signature(story());
    mode = id ? "play" : "rest";
    speed = 1;
    hold = 600;
    track();
    boardShown = "";
    root.classList.toggle("open", !id);
    changed();
  }
  const signature = (s: Story | null) => (s ? JSON.stringify(s.steps) : "");
  let picked: string | null = null; // the message the page picked, kept while the map is locked

  return {
    show(next, selected) {
      stories = next;
      picked = selected;
      if (locked) selected = null; // a locked map plays nothing, so its words keep asking for the key
      if (selected !== cur) return start(selected);
      const s = story(), now = signature(s), before = built.n;
      if (now === sig) return;
      sig = now;
      built = build(s?.steps ?? []);
      if (built.n !== before) {
        track();
        if (cur && mode === "rest" && t >= before) {  // a story that rested at its end goes on with what came
          mode = "play";
          hold = 0;
        }
      }
      changed();
    },
    lock(on) {
      if (locked === on) return;
      locked = on;
      start(on ? null : picked);
    },
    ripple,
    destroy() {
      destroyed = true;
      cancelAnimationFrame(raf);
      off.forEach((f) => f());
      scene.dispose();
      root.innerHTML = "";
    },
  };
}
