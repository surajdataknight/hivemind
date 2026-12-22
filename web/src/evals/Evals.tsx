// the evaluation screen (/evals): reads the files the test program writes into public/ about once a second, and how
// ordinary chats run from the agents service with the panel key, and hands both to the screen (page.ts) to draw

import "@fontsource-variable/mona-sans/standard.css";
import { useEffect, useRef, useState } from "react";
import { PANEL_KEY } from "../map/live";
import { readFile, type Mark, type Now, type Results, type Running } from "./data";
import "./evals.css";
import { startScreen, type Feed, type Screen } from "./page";

const EVERY_MS = 1000;
const RUNNING_EVERY_MS = 2000;

async function running(signal: AbortSignal): Promise<[Running | null, Feed["why"]]> {
  const key = sessionStorage.getItem(PANEL_KEY) || "";
  if (!key) return [null, "no key"];
  try {
    const res = await fetch("/api/v1/panel/running?limit=200", { headers: { Authorization: `Bearer ${key}` },
      cache: "no-store", signal });
    if (res.status === 401 || res.status === 403) return [null, "wrong key"];
    if (!res.ok) return [null, "unreachable"];
    return [(await res.json()) as Running, null];
  } catch {
    return [null, "unreachable"];
  }
}

export function Evals() {
  const root = useRef<HTMLDivElement>(null);
  const [none, setNone] = useState(false);

  useEffect(() => {
    document.title = "HiveMind evaluation";
    const stop = new AbortController();
    let screen: Screen | null = null, timer = 0, lastRunning = 0, seen = "";
    let feed: Feed | null = null, ordinary: [Running | null, Feed["why"]] = [null, "no key"];
    const setKey = (key: string) => {
      sessionStorage.setItem(PANEL_KEY, key);
      lastRunning = 0;
      void tick();
    };
    async function tick() {
      window.clearTimeout(timer);
      const [results, now, causes] = await Promise.all([readFile<Results>("evals-results.json", stop.signal),
        readFile<Now>("evals-now.json", stop.signal), readFile<{ marks: Mark[] }>("evals-causes.json", stop.signal)]);
      if (Date.now() - lastRunning > RUNNING_EVERY_MS) {
        ordinary = await running(stop.signal);
        lastRunning = Date.now();
      }
      if (stop.signal.aborted) return;
      // a file cut short reads as null: the last good one stays
      const next: Feed | null = results || feed ? {
        results: results || feed!.results, marks: causes?.marks || feed?.marks || [], now: now || feed?.now || null,
        running: ordinary[0], why: ordinary[1] } : null;
      if (next) {
        const said = JSON.stringify([next.results.made, next.marks, next.now, next.running, next.why]);
        feed = next;
        setNone(false);
        if (!screen && root.current) screen = startScreen(root.current, next, setKey);
        else if (screen && said !== seen) screen.update(next);
        seen = said;
      } else setNone(true);
      timer = window.setTimeout(tick, EVERY_MS);
    }
    void tick();
    return () => {
      stop.abort();
      window.clearTimeout(timer);
      screen?.stop();
    };
  }, []);

  return (
    <div className="evals" ref={root}>
      <canvas id="gl" aria-hidden="true" />
      <aside id="paper">
        <header>
          <svg viewBox="0 0 30 34" aria-hidden="true">
            <path d="M15 1 29 9v16L15 33 1 25V9z" fill="#f7b52c" />
            <path d="M15 9.5l6.5 3.75v7.5L15 24.5l-6.5-3.75v-7.5z" fill="#0f3a2d" />
          </svg>
          <h1>HiveMind</h1>
          <div id="mode" role="group" aria-label="Test chats, or the system now">
            <button data-mode="tests">Tests</button>
            <button data-mode="live">Live</button>
          </div>
        </header>
        <div id="index">
          <p id="sum" />
          <nav id="nav" aria-label="Metrics" />
          <div id="now" hidden />
          <div id="rest" hidden />
        </div>
        <div id="chat" hidden />
        {none && <p className="none-yet">No test results yet. Run a test (hm-evals suite), or write the files from
          saved results (hm-evals screen-files).</p>}
      </aside>
      <main id="stage">
        <section id="head">
          <button id="back" className="link" hidden>All graphs</button>
          <h2 id="term" />
          <ul id="key" />
          <div id="said">
            <p id="big" />
            <div id="more">
              <p id="say" />
              <div id="mark" />
              <p id="note" />
              <button id="open" className="link" />
            </div>
          </div>
        </section>
        <div id="field" tabIndex={0} role="application"
          aria-label="The chats, one cell each. Arrow keys move, Enter opens a chat. The same chats are in the list." />
        <footer>
          <div id="arr" role="group" aria-label="Arrange the chats" />
          <button id="aslist" className="link" />
        </footer>
      </main>
      <div id="tip" hidden />
    </div>
  );
}
