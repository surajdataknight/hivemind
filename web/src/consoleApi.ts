// the executive console's data: the business's console api (through /shop) and the decision form, as plain
// functions so they can be tested without a screen

import { ApiError } from "./api";

export type Executive = { executive_id: string; name: string };
export type ConsoleSession = { console_token: string; executive_id: string; name: string; expires_at: string };

export type TicketStatus = "OPEN" | "INFO_REQUESTED" | "APPROVED" | "REJECTED" | "CLOSED";

// the list's parts, by whose move it is; every status is in one of them
export const PARTS: { title: string; holds: TicketStatus[] }[] = [
  { title: "Waiting for you", holds: ["OPEN"] },
  { title: "Waiting for the customer", holds: ["INFO_REQUESTED"] },
  { title: "Decided", holds: ["APPROVED", "REJECTED", "CLOSED"] },
];

// why hivemind handed a case over, short enough for the list; the case file has the full words
const REASONS: Record<string, string> = {
  decided_a_person: "the rules ask for a person",
  refused_at_action: "the action was refused",
  second_dispute: "disputed a second time",
  money_owed: "money owed on a coupon",
  no_path_yet: "HiveMind cannot settle this kind",
  partner_report: "a report about a delivery partner",
  safety: "a safety matter",
  legal: "a legal complaint",
  unread: "the message could not be read",
};
export const reasonWords = (reason: unknown): string =>
  REASONS[String(reason ?? "")] ?? String(reason ?? "").replace(/_/g, " ");

// the reasons worth a line in the list: the others say no more than the kind of case beside them
const TELLING = ["refused_at_action", "second_dispute", "money_owed", "no_path_yet", "unread"];
export const listReason = (reason: string): string => (TELLING.includes(reason) ? reasonWords(reason) : "");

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

// only the ways the business would accept: a refund needs a part left to refund, a cancel an order still in the store
export function waysFor(claimable: Claimable[], canCancel: boolean): { value: Way; label: string }[] {
  return WAYS.filter((w) => w.value === "none" || (w.value === "cancel" ? canCancel : claimable.length > 0));
}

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

// every open ticket, however many were decided since, then the latest of the rest
export async function allTickets(token: string): Promise<TicketRow[]> {
  const [open, all] = await Promise.all([listTickets(token, "open"), listTickets(token, "all")]);
  const seen = new Set(open.map((t) => t.ticket_id));
  return [...open, ...all.filter((t) => !seen.has(t.ticket_id))];
}

// the ticket on the sheet: the one picked; until one is, the first that waits, or the latest decided one
export function shownTicket(rows: TicketRow[], shown: string | null, byHand: boolean): string | null {
  const kept = rows.find((r) => r.ticket_id === shown);
  if (shown && (byHand || kept?.status === "OPEN")) return shown;
  for (const part of PARTS) {
    const first = rows.find((r) => part.holds.includes(r.status));
    if (first) return first.ticket_id;
  }
  return null;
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

export const time = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

// a record's own words, made readable: paise as rupees, a time as the clock shows it, "1 bag(s)" as "1 bag"
export function plain(text: string): string {
  return text
    .replace(/(\d+) paise/g, (_, paise: string) => rupees(Number(paise)))
    .replace(/\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d)/g, (iso) => time(iso))
    .replace(/(\d+) (\w+)\(s\)/g, (_, n: string, thing: string) => `${n} ${thing}${n === "1" ? "" : "s"}`)
    .replace(/\bis ([A-Z][A-Z_]{3,})\b/g, (_, status: string) => `is ${status.toLowerCase().replace(/_/g, " ")}`)
    .replace(/\botp\b/g, "OTP");
}

// what the rules said of one part of the claim, in a line
export function ruleLine(part: Record<string, unknown>): string {
  const why = String(part["why"] ?? "").split(";").map((w) => w.split(":")[0].replace(/_/g, " ")).filter(Boolean).join(", ");
  const most = typeof part["max_amount_paise"] === "number" ? part["max_amount_paise"] : 0;
  const says =
    part["outcome"] === "person" ? "a person decides"
    : part["outcome"] === "nothing_owed" ? "nothing is owed"
    : most ? `up to ${rupees(most)}${part["requires"] === "human" ? ", with a person's yes" : ""}`
    : String(part["outcome"] ?? "").replace(/_/g, " ");
  const name = part["name"] ?? (part["part"] === "order" ? "The order" : part["part"]);
  return `${String(name ?? "")}: ${says}${why ? ` (${why})` : ""}`;
}

// rupees as typed ("149", "12.5", "₹12.50") in paise; null when it is not an amount
export function toPaise(typed: string): number | null {
  const clean = typed.replace(/[₹,\s]/g, "");
  if (!/^\d+(\.\d{1,2})?$/.test(clean)) return null;
  return Math.round(Number(clean) * 100);
}

export type Draft = {
  decision: "approve" | "reject" | "ask";
  way: Way | ""; // empty until one is picked
  amounts: Record<string, string>; // part -> rupees as typed
  reason: string;
  question: string;
};

// a new form opens on the refund, or on taking the case up when there is nothing to refund. a cancel cannot be undone,
// so it is always picked by hand
export function newDraft(claimable: Claimable[], canCancel: boolean): Draft {
  const way = claimable.length ? "refund_to_source" : canCancel ? "" : "none";
  return { decision: "approve", way, amounts: {}, reason: "", question: "" };
}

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
  if (!draft.way) return "Pick how to settle it.";
  if (draft.way === "cancel") return canCancel ? { decision: "approve", way: "cancel" } : "The order can no longer be cancelled.";
  if (draft.way === "none") return { decision: "approve", way: "none" };
  if (!claimable.length) return "Nothing on this order is left to refund.";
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

const SETTLED: Record<Way, string> = {
  refund_to_source: "refund to the card or UPI",
  wallet_credit: "wallet credit",
  cancel: "the order is cancelled",
  none: "nothing to pay",
};

// what an event says, in one line
export function eventLine(event: TicketEvent): string {
  const p = event.payload;
  if (event.type === "decided") {
    const parts = Array.isArray(p["parts"]) ? (p["parts"] as { amount_paise: number }[]) : [];
    const paid = parts.reduce((sum, part) => sum + part.amount_paise, 0);
    if (p["decision"] === "approve") {
      const way = SETTLED[p["way"] as Way] ?? String(p["way"] ?? "").replace(/_/g, " ");
      return `approved: ${way}${paid ? ` ${rupees(paid)}` : ""}`;
    }
    if (p["decision"] === "reject") return `rejected: ${String(p["reason"] ?? "").replace(/_/g, " ")}`;
    return `asked: ${String(p["question"] ?? "")}`;
  }
  const text = p["text"] ?? p["detail"] ?? p["reason"];
  return typeof text === "string" ? text.replace(/_/g, " ") : "";
}
