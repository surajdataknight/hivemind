// the executive console's data: the business's console api (through /shop) and the decision form, as plain
// functions so they can be tested without a screen

import { ApiError } from "./api";

export type Executive = { executive_id: string; name: string };
export type ConsoleSession = { console_token: string; executive_id: string; name: string; expires_at: string };

export type TicketStatus = "OPEN" | "INFO_REQUESTED" | "APPROVED" | "REJECTED" | "CLOSED";

export type TicketRow = {
  ticket_id: string;
  case_id: string;
  status: TicketStatus;
  priority: "normal" | "high";
  reason: string;
  issue_type: string;
  order_id: string | null;
  customer_id: string;
  customer_name: string;
  created_at: string;
  updated_at: string;
};

export type Claimable = { part: string; name: string; max_amount_paise: number };
export type TicketEvent = { type: string; payload: Record<string, unknown>; at: string; by_whom: string };

export type TicketView = {
  ticket_id: string;
  case_id: string;
  status: TicketStatus;
  priority: "normal" | "high";
  summary: string;
  reason: string;
  handoff: Record<string, unknown>;
  risk_explanation: string | null;
  decision: Record<string, unknown> | null;
  decided_by: string | null;
  created_at: string;
  updated_at: string;
  case: {
    case_id: string;
    customer_id: string;
    customer_name: string;
    order_id: string | null;
    issue_type: string;
    state: string;
  };
  events: TicketEvent[];
  decision_records: { decision_record_id: string; route: string | null; route_why: string[] | null; created_at: string }[];
  claimable: Claimable[];
  can_cancel: boolean;
};

export type Way = "refund_to_source" | "wallet_credit" | "cancel" | "none";
export type DecisionBody = {
  decision: "approve" | "reject" | "ask";
  way?: Way;
  parts?: { part: string; amount_paise: number }[];
  reason?: string;
  question?: string;
};

// the reasons an executive may give for turning a claim down; hivemind tells the customer in its own fixed words
const REJECT_REASONS: { value: string; label: string }[] = [
  { value: "too_late_to_cancel", label: "Too late to cancel it" },
  { value: "records_show_it_arrived", label: "The records show it arrived" },
  { value: "records_show_no_fault", label: "The records show no fault" },
  { value: "already_put_right", label: "Already put right" },
  { value: "cannot_be_confirmed", label: "Cannot be confirmed from the records" },
];

// only the reasons that make sense for this kind of case
export function rejectReasons(issueType: string): { value: string; label: string }[] {
  const leftOut =
    issueType === "cancellation"
      ? ["records_show_no_fault", "cannot_be_confirmed"]
      : ["delivery_partner_behaviour", "safety", "legal", "unread"].includes(issueType)
        ? ["too_late_to_cancel", "records_show_it_arrived"]
        : ["too_late_to_cancel"];
  return REJECT_REASONS.filter((r) => !leftOut.includes(r.value));
}

export const WAYS: { value: Way; label: string }[] = [
  { value: "refund_to_source", label: "Refund to the card or UPI it was paid with" },
  { value: "wallet_credit", label: "Credit the HiveMart wallet" },
  { value: "cancel", label: "Cancel the order" },
  { value: "none", label: "Take it up, nothing to pay" },
];

export const MAX_QUESTION = 300;

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) detail = String(body.detail[0].msg);
    } catch {
      // the body was not json; the status line is all there is
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

const bearer = (token: string) => ({ Authorization: `Bearer ${token}` });

export async function executives(): Promise<Executive[]> {
  return (await json<{ executives: Executive[] }>(await fetch("/shop/v1/console/executives"))).executives;
}

export async function consoleSignIn(executiveId: string): Promise<ConsoleSession> {
  const response = await fetch("/shop/v1/console/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ executive_id: executiveId }),
  });
  return json<ConsoleSession>(response);
}

export async function listTickets(token: string, which: "open" | "all"): Promise<TicketRow[]> {
  const response = await fetch(`/shop/v1/console/tickets?which=${which}`, { headers: bearer(token) });
  return (await json<{ tickets: TicketRow[] }>(response)).tickets;
}

export async function loadTicket(token: string, ticketId: string): Promise<TicketView> {
  return json<TicketView>(await fetch(`/shop/v1/console/tickets/${ticketId}`, { headers: bearer(token) }));
}

export async function decideTicket(token: string, ticketId: string, body: DecisionBody): Promise<TicketView> {
  const response = await fetch(`/shop/v1/console/tickets/${ticketId}/decision`, {
    method: "POST",
    headers: { ...bearer(token), "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return json<TicketView>(response);
}

// money in paise, shown as rupees: 14900 -> ₹149, 1250 -> ₹12.50
export function rupees(paise: number): string {
  return paise % 100 === 0 ? `₹${paise / 100}` : `₹${(paise / 100).toFixed(2)}`;
}

// rupees as typed ("149", "12.5", "₹12.50") in paise; null when it is not an amount
export function toPaise(typed: string): number | null {
  const clean = typed.replace(/[₹,\s]/g, "");
  if (!/^\d+(\.\d{1,2})?$/.test(clean)) return null;
  return Math.round(Number(clean) * 100);
}

export type Draft = {
  decision: "approve" | "reject" | "ask";
  way: Way;
  amounts: Record<string, string>; // part -> rupees as typed
  reason: string;
  question: string;
};

export const emptyDraft: Draft = { decision: "approve", way: "refund_to_source", amounts: {}, reason: "", question: "" };

// the request the form makes, or why it cannot be sent yet; the business checks it again
export function decisionBody(draft: Draft, claimable: Claimable[], canCancel: boolean): DecisionBody | string {
  if (draft.decision === "reject") {
    return draft.reason ? { decision: "reject", reason: draft.reason } : "Pick the reason the customer will be told.";
  }
  if (draft.decision === "ask") {
    const question = draft.question.trim();
    if (question.length < 5) return "Type the question for the customer.";
    if (question.length > MAX_QUESTION) return `Keep the question under ${MAX_QUESTION} characters.`;
    return { decision: "ask", question };
  }
  if (draft.way === "cancel") return canCancel ? { decision: "approve", way: "cancel" } : "The order can no longer be cancelled.";
  if (draft.way === "none") return { decision: "approve", way: "none" };
  const parts: { part: string; amount_paise: number }[] = [];
  for (const item of claimable) {
    const typed = (draft.amounts[item.part] ?? "").trim();
    if (!typed) continue;
    const paise = toPaise(typed);
    if (paise === null) return `"${typed}" is not an amount (${item.name}).`;
    if (paise > item.max_amount_paise) return `${item.name}: at most ${rupees(item.max_amount_paise)}.`;
    if (paise > 0) parts.push({ part: item.part, amount_paise: paise });
  }
  if (!parts.length) return "Type an amount for at least one part.";
  return { decision: "approve", way: draft.way, parts };
}

// what an event says, in one line
export function eventLine(event: TicketEvent): string {
  const p = event.payload;
  if (event.type === "decided") {
    const parts = Array.isArray(p["parts"]) ? (p["parts"] as { amount_paise: number }[]) : [];
    const paid = parts.reduce((sum, part) => sum + part.amount_paise, 0);
    if (p["decision"] === "approve") return `approved: ${String(p["way"] ?? "").replace(/_/g, " ")}${paid ? ` ${rupees(paid)}` : ""}`;
    if (p["decision"] === "reject") return `rejected: ${String(p["reason"] ?? "").replace(/_/g, " ")}`;
    return `asked: ${String(p["question"] ?? "")}`;
  }
  const text = p["text"] ?? p["detail"] ?? p["reason"];
  return typeof text === "string" ? text.replace(/_/g, " ") : "";
}
