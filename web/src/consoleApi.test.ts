import { describe, expect, it } from "vitest";
import {
  PARTS,
  decisionBody,
  eventLine,
  listReason,
  newDraft,
  plain,
  reasonWords,
  rejectReasons,
  ruleLine,
  rupees,
  shownTicket,
  time,
  toPaise,
  waysFor,
  type Claimable,
  type TicketRow,
} from "./consoleApi";

const claimable: Claimable[] = [
  { part: "line:1", name: "Coriander 100 g", max_amount_paise: 1200 },
  { part: "line:3", name: "Paneer 200 g", max_amount_paise: 9000 },
];

const emptyDraft = newDraft(claimable, false);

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

  it("offers and opens on only what the business would accept", () => {
    const values = (parts: Claimable[], canCancel: boolean) => waysFor(parts, canCancel).map((w) => w.value);
    expect(values(claimable, false)).toEqual(["refund_to_source", "wallet_credit", "none"]);
    expect(newDraft(claimable, false).way).toBe("refund_to_source");
    // a safety message: nothing to refund, so saving the untouched form takes it up
    expect(values([], false)).toEqual(["none"]);
    expect(decisionBody(newDraft([], false), [], false)).toEqual({ decision: "approve", way: "none" });
    // a cancellation: the cancel is offered, never chosen for the executive
    expect(values([], true)).toEqual(["cancel", "none"]);
    expect(decisionBody(newDraft([], true), [], true)).toBe("Pick how to settle it.");
  });

  it("refuses a refund when its last part was refunded while the form was open", () => {
    const draft = { ...emptyDraft, amounts: { "line:1": "12" } };
    expect(decisionBody(draft, [], false)).toBe("Nothing on this order is left to refund.");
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

  it("says why a case was handed over, also for a reason it has no words for", () => {
    expect(reasonWords("decided_a_person")).toBe("the rules ask for a person");
    expect(reasonWords("a_new_reason")).toBe("a new reason");
    expect(reasonWords("")).toBe("");
    expect(reasonWords(undefined)).toBe("");
  });

  it("puts every ticket in one part of the list, whatever its status", () => {
    const all = ["OPEN", "INFO_REQUESTED", "APPROVED", "REJECTED", "CLOSED"];
    expect(PARTS.flatMap((p) => p.holds).sort()).toEqual(all.sort());
  });

  it("opens on what waits, never moves off an open ticket by itself, and keeps the one picked", () => {
    const row = (ticket_id: string, status: string) => ({ ticket_id, status }) as TicketRow;
    const old = [row("D1", "REJECTED"), row("D2", "APPROVED")];
    expect(shownTicket([], null, false)).toBeNull();
    expect(shownTicket(old, null, false)).toBe("D1");
    expect(shownTicket([row("A", "INFO_REQUESTED"), ...old], null, false)).toBe("A");
    expect(shownTicket([row("W", "OPEN"), ...old], "D1", false)).toBe("W"); // one comes in while nothing was picked
    expect(shownTicket([row("W2", "OPEN"), row("W", "OPEN"), ...old], "W", false)).toBe("W"); // its form may be half filled
    expect(shownTicket([row("W", "OPEN"), ...old], "D2", true)).toBe("D2");
    expect(shownTicket(old, "older than the list goes", true)).toBe("older than the list goes");
  });

  it("gives a reason in the list only when the kind of case does not say it already", () => {
    expect(listReason("second_dispute")).toBe("disputed a second time");
    expect(listReason("decided_a_person")).toBe("");
    expect(listReason("safety")).toBe("");
  });

  it("makes a record's words readable and changes nothing else", () => {
    expect(plain("Payment of 39100 paise via UPI.")).toBe("Payment of ₹391 via UPI.");
    expect(plain("₹391 was captured in 1 capture(s) over 2 attempt(s).")).toBe("₹391 was captured in 1 capture over 2 attempts.");
    expect(plain("Order ORD-1 is OUT_FOR_DELIVERY, with 3 lines.")).toBe("Order ORD-1 is out for delivery, with 3 lines.");
    expect(plain("1 bag(s), otp verified")).toBe("1 bag, OTP verified");
    expect(plain("promised by 2026-10-04T16:26:45Z.")).toBe(`promised by ${time("2026-10-04T16:26:45Z")}.`);
    const same = "CleanNest Sanitary Pads (20 pcs) (₹199) is UPI, bag 1, TRP-000327";
    expect(plain(same)).toBe(same);
  });

  it("says what the rules said of a part, in a line", () => {
    const pads = { part: "line:1", name: "Pads (20 pcs)" };
    expect(ruleLine({ ...pads, outcome: "person", why: "risk_not_low", max_amount_paise: 0 })).toBe(
      "Pads (20 pcs): a person decides (risk not low)");
    expect(ruleLine({ ...pads, outcome: "remedy", requires: "auto", why: "proven", max_amount_paise: 19900 })).toBe(
      "Pads (20 pcs): up to ₹199 (proven)");
    expect(ruleLine({ ...pads, outcome: "remedy", requires: "human", why: "proven;over_the_case_limit", max_amount_paise: 90000 })).toBe(
      "Pads (20 pcs): up to ₹900, with a person's yes (proven, over the case limit)");
    expect(ruleLine({ part: "order", name: null, outcome: "nothing_owed", why: "already_refunded:RF-1", max_amount_paise: 100 })).toBe(
      "The order: nothing is owed (already refunded)");
  });

  it("shows what an event says", () => {
    expect(eventLine({ type: "customer_answer", payload: { text: "Yes" }, at: "", by_whom: "customer" })).toBe("Yes");
    expect(eventLine({ type: "opened", payload: { reason: "decided_a_person" }, at: "", by_whom: "hivemind" })).toBe(
      "decided a person",
    );
    const approved = { decision: "approve", way: "wallet_credit", parts: [{ part: "line:1", amount_paise: 1200 }] };
    expect(eventLine({ type: "decided", payload: approved, at: "", by_whom: "EXEC-01" })).toBe("approved: wallet credit ₹12");
    const takenUp = { decision: "approve", way: "none" };
    expect(eventLine({ type: "decided", payload: takenUp, at: "", by_whom: "EXEC-01" })).toBe("approved: nothing to pay");
    expect(eventLine({ type: "decided", payload: { decision: "ask", question: "Sealed?" }, at: "", by_whom: "" })).toBe(
      "asked: Sealed?",
    );
  });
});
