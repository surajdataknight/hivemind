import { describe, expect, it } from "vitest";
import { EXAMPLES, exampleChat } from "./examples";
import { P } from "./parts";
import { build } from "./story";

const named = (name: string) => EXAMPLES.find((e) => e.name === name)!;

describe("the saved examples", () => {
  it("are three, each a customer message and the run that came of it", () => {
    expect(EXAMPLES.map((e) => e.name)).toEqual(["refund", "person", "where"]);
    for (const e of EXAMPLES) {
      const asked = e.messages.filter((m) => m.role === "customer");
      expect(asked).toHaveLength(1);
      expect(asked[0].role === "customer" && asked[0].id).toBe(e.story.message_id);
      expect(e.story.running).toBe(false);
      expect(e.story.waits).toBeNull();
      expect(e.label).not.toBe(e.name);
    }
  });

  it("have one reply in the chat for each answer on the map", () => {
    for (const e of EXAMPLES) {
      const k = build(e.story.steps), last = exampleChat(e, k.n, k.says.length);
      expect(k.says.length).toBeGreaterThan(0);
      expect(last.replies).toHaveLength(e.messages.filter((m) => m.role === "assistant").length - 1); // less the welcome
    }
  });

  it("light only parts that are on the map", () => {
    const lit = EXAMPLES.flatMap((e) => e.story.steps.flatMap((s) => [...s.at, ...s.also, ...s.ai]));
    expect([...new Set(lit)].filter((id) => !(id in P))).toEqual([]);
  });

  it("leave out the time and the model calls of a scripted run", () => {
    for (const e of EXAMPLES) expect([e.story.took_ms, e.story.asked]).toEqual([null, 0]);
  });

  it("show each progress line once its check has started, and none once the reply is in", () => {
    const e = named("refund"), lines = e.messages.flatMap((m) => (m.role === "assistant" ? (m.lines ?? []) : []));
    expect(lines.length).toBeGreaterThan(0);
    expect(lines.map((l) => l.step)).toEqual([...lines.map((l) => l.step)].sort((a, b) => a - b));
    expect(exampleChat(e, 0, 0)).toMatchObject({ working: true, lines: [], replies: [], waiting: false });
    const first = lines[0];
    expect(exampleChat(e, first.step, 0).lines).toEqual([]);
    expect(exampleChat(e, first.step + 1, 0).lines).toEqual([first.text]);
    expect(exampleChat(e, e.story.steps.length, 0).lines).toEqual(lines.map((l) => l.text));
    expect(exampleChat(e, e.story.steps.length, 1)).toMatchObject({ working: false, lines: [] });
  });

  it("pays the refund to the wallet with its receipt", () => {
    const [reply] = exampleChat(named("refund"), 99, 1).replies;
    expect(reply.paid).toEqual([expect.objectContaining({ to: "wallet", cancelled: false })]);
    expect(reply.paid[0].amount_paise).toBeGreaterThan(0);
  });

  it("waits for a person between the two answers of the claim a person decides", () => {
    const e = named("person");
    expect(build(e.story.steps).waits).toBeGreaterThan(0);
    expect(exampleChat(e, 99, 1)).toMatchObject({ waiting: true });
    const done = exampleChat(e, 99, 2);
    expect(done.replies).toHaveLength(2);
    expect(done.waiting).toBe(false);
    expect(done.replies.flatMap((r) => r.paid)).toEqual([]);
  });

  it("answers where the order is with one progress line, that the message is being read, and no payment", () => {
    const e = named("where"), done = exampleChat(e, 99, 1);
    expect(exampleChat(e, 99, 0).lines).toEqual(["Reading your message"]);
    expect(done.replies).toHaveLength(1);
    expect(done.replies[0].paid).toEqual([]);
  });
});
