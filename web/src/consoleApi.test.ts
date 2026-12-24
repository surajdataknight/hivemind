import { describe, expect, it } from "vitest";
import { decisionBody, emptyDraft, eventLine, rejectReasons, rupees, toPaise, type Claimable } from "./consoleApi";

const claimable: Claimable[] = [
  { part: "line:1", name: "Coriander 100 g", max_amount_paise: 1200 },
  { part: "line:3", name: "Paneer 200 g", max_amount_paise: 9000 },
];

describe("money", () => {
  it("shows paise as rupees and reads typed rupees as paise", () => {
    expect(rupees(14900)).toBe("₹149");
    expect(rupees(1250)).toBe("₹12.50");
    expect(toPaise("149")).toBe(14900);
    expect(toPaise("₹12.5")).toBe(1250);
    expect(toPaise("1,200")).toBe(120000);
    expect(toPaise("12.505")).toBeNull();
    expect(toPaise("-3")).toBeNull();
    expect(toPaise("abc")).toBeNull();
  });
});

describe("the decision form", () => {
  it("approves the parts typed, each up to what the records allow", () => {
    const draft = { ...emptyDraft, way: "wallet_credit" as const, amounts: { "line:1": "12", "line:3": "" } };
    expect(decisionBody(draft, claimable, false)).toEqual({
      decision: "approve",
      way: "wallet_credit",
      parts: [{ part: "line:1", amount_paise: 1200 }],
    });
    expect(decisionBody({ ...draft, amounts: { "line:1": "12.01" } }, claimable, false)).toBe(
      "Coriander 100 g: at most ₹12.",
    );
    expect(decisionBody({ ...draft, amounts: {} }, claimable, false)).toBe("Type an amount for at least one part.");
    expect(decisionBody({ ...draft, amounts: { "line:3": "ten" } }, claimable, false)).toMatch(/not an amount/);
  });

  it("cancels only an order that can still be cancelled, and takes a case up with nothing paid", () => {
    expect(decisionBody({ ...emptyDraft, way: "cancel" }, [], true)).toEqual({ decision: "approve", way: "cancel" });
    expect(decisionBody({ ...emptyDraft, way: "cancel" }, [], false)).toMatch(/no longer be cancelled/);
    expect(decisionBody({ ...emptyDraft, way: "none" }, [], false)).toEqual({ decision: "approve", way: "none" });
  });

  it("rejects with a reason the customer will be told, and asks a question that is not empty", () => {
    expect(decisionBody({ ...emptyDraft, decision: "reject" }, claimable, false)).toMatch(/Pick the reason/);
    expect(decisionBody({ ...emptyDraft, decision: "reject", reason: "already_put_right" }, claimable, false)).toEqual({
      decision: "reject",
      reason: "already_put_right",
    });
    expect(decisionBody({ ...emptyDraft, decision: "ask", question: "   " }, claimable, false)).toMatch(/Type the question/);
    expect(decisionBody({ ...emptyDraft, decision: "ask", question: " Was it sealed? " }, claimable, false)).toEqual({
      decision: "ask",
      question: "Was it sealed?",
    });
    expect(decisionBody({ ...emptyDraft, decision: "ask", question: "x".repeat(301) }, claimable, false)).toMatch(/under 300/);
  });

  it("offers only the reasons that fit the kind of case", () => {
    const values = (type: string) => rejectReasons(type).map((r) => r.value);
    expect(values("cancellation")).toEqual(["too_late_to_cancel", "records_show_it_arrived", "already_put_right"]);
    expect(values("quality")).toEqual([
      "records_show_it_arrived",
      "records_show_no_fault",
      "already_put_right",
      "cannot_be_confirmed",
    ]);
    expect(values("safety")).toEqual(["records_show_no_fault", "already_put_right", "cannot_be_confirmed"]);
  });

  it("shows what an event says", () => {
    expect(eventLine({ type: "customer_answer", payload: { text: "Yes" }, at: "", by_whom: "customer" })).toBe("Yes");
    expect(eventLine({ type: "opened", payload: { reason: "decided_a_person" }, at: "", by_whom: "hivemind" })).toBe(
      "decided a person",
    );
    const approved = { decision: "approve", way: "wallet_credit", parts: [{ part: "line:1", amount_paise: 1200 }] };
    expect(eventLine({ type: "decided", payload: approved, at: "", by_whom: "EXEC-01" })).toBe("approved: wallet credit ₹12");
    expect(eventLine({ type: "decided", payload: { decision: "ask", question: "Sealed?" }, at: "", by_whom: "" })).toBe(
      "asked: Sealed?",
    );
  });
});
