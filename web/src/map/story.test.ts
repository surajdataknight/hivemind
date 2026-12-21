import { describe, expect, it } from "vitest";
import { IDS, MAX_DROPS, build, cellAt, linesAt, stepAt, storyAt, type Point } from "./story";
import type { Step } from "./types";

const step = (id: string, at: string[], more: Partial<Step> = {}): Step => ({
  id, at, state: "done", title: `step ${id}`, why: "", detail: "", by: "", asks: [], unused: [], saved: "", head: "",
  board: [], also: [], ai: [], person: false, pays: false, answers: false, ms: 10, ...more,
});

// a refund as the agents service tells it: guard, intake, plan, checks side by side, reconcile, rules, pay, reply
const refund: Step[] = [
  step("r0.0", ["identity"]),
  step("r0.1", ["guard"], { ai: ["guard"] }),
  step("r0.2", ["intake"], { ai: ["intake"] }),
  step("r0.3", ["lead", "validator"], { ai: ["lead"] }),
  step("r0.4", ["order", "payment", "store"], { also: ["progress"], ai: ["store"],
    board: [{ text: "Coriander: not packed", strong: true, big: false }, { text: "₹12", strong: false, big: true }] }),
  step("r0.5", ["reconciler"], { ai: ["reconciler"] }),
  step("r0.6", ["rules"]),
  step("r0.7", ["gateway"], { pays: true }),
  step("r0.8", ["comm"], { ai: ["comm"], answers: true }),
];
const edge = (): Point => [-6, 0];

describe("the live map's timeline", () => {
  it("knows which step fills the board, which pays and which answers", () => {
    const k = build(refund);
    expect([k.n, k.fills, k.pays, k.says, k.waits]).toEqual([9, 4, 7, [8], -1]);
  });

  it("starts quiet and ends with every cell that worked done", () => {
    const k = build(refund);
    const start = storyAt(k, 0, edge), end = storyAt(k, k.n, edge);
    expect(Object.values(start.cells).every((c) => c.on === 0 && c.done === 0)).toBe(true);
    const worked = new Set(refund.flatMap((s) => [...s.at, ...s.also]));
    for (const id of IDS) expect(end.cells[id].done > 0.99).toBe(worked.has(id));
    expect(end.drops).toEqual([]);
  });

  it("marks a cell as ai only where a model was really asked", () => {
    const k = build(refund);
    expect(cellAt(k, "store", k.n).ai).toBe(true);
    expect(cellAt(k, "order", k.n).ai).toBe(false);
    const quiet = build([step("x.0", ["store"], { also: ["progress"] })]); // the store check with no note to read
    expect(cellAt(quiet, "store", 1).ai).toBe(false);
  });

  it("gives the same picture for the same moment, whichever way it was reached", () => {
    const k = build(refund);
    expect(JSON.stringify(storyAt(k, 4.37, edge))).toBe(JSON.stringify(storyAt(k, 4.37, edge)));
  });

  it("never sends more drops than the liquid can draw", () => {
    const wide = build([step("w.0", ["guard"]), step("w.1", ["order", "payment", "store", "delivery", "media", "history"],
      { also: ["progress"] })]);
    for (let t = 0; t <= 2; t += 0.01) expect(storyAt(wide, t, edge).drops.length).toBeLessThanOrEqual(MAX_DROPS);
  });

  it("brings the findings onto the board one by one", () => {
    const k = build(refund);
    expect(linesAt(k, 4.5)).toBeNull();
    expect(linesAt(k, 4.9)?.shown).toBe(1);
    expect(linesAt(k, 5)?.shown).toBe(2);
  });

  it("shows the words of the step the drop is heading for", () => {
    const k = build(refund);
    expect([stepAt(k, 0), stepAt(k, 0.2), stepAt(k, 0.4), stepAt(k, 1.3), stepAt(k, 3.4), stepAt(k, 9)]).toEqual([0, 1, 1, 2, 4, 9]);
  });

  it("keeps the picture of the steps it had when the story grows at the end", () => {
    const before = build(refund.slice(0, 5)), after = build(refund);
    for (const t of [0.5, 2.2, 3.9, 4.6]) {
      const a = storyAt(before, t, edge), b = storyAt(after, t, edge);
      expect(a.cells).toEqual(b.cells);
      expect(a.drops).toEqual(b.drops);
    }
  });

  it("waits with a person: the light goes round once, and the cells go quiet", () => {
    const k = build([...refund.slice(0, 7), step("p.0", [], { person: true }), step("p.1", ["ticket"])]);
    expect(k.waits).toBe(7);
    const mid = storyAt(k, 7.7, edge);
    expect(mid.quiet).toBeGreaterThan(0.9);
    expect(mid.sun).toBeGreaterThan(0.5);
    expect(storyAt(k, 9, edge).quiet).toBe(0);
  });

  it("draws nothing for an empty story", () => {
    const k = build([]);
    const p = storyAt(k, 0, edge);
    expect([k.n, p.drops.length, p.end, stepAt(k, 0)]).toEqual([0, 0, 0, 0]);
  });
});
