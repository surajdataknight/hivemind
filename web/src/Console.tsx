// the customer care executive's console: the tickets hivemind opened, each case file, and the decision (approve,
// reject, ask). it talks to the business through /shop with a console token kept in this tab only; it looks for new
// tickets every 3 s. hivemind reads the decision from the business's events and carries it to the customer

import { useEffect, useState, type FormEvent } from "react";
import { ApiError } from "./api";
import {
  MAX_QUESTION,
  WAYS,
  consoleSignIn,
  decideTicket,
  decisionBody,
  emptyDraft,
  eventLine,
  executives,
  listTickets,
  loadTicket,
  rejectReasons,
  rupees,
  type ConsoleSession,
  type Draft,
  type Executive,
  type TicketRow,
  type TicketView,
} from "./consoleApi";

const KEY = "hivemind.console";
const EVERY_MS = 3000;

const words = (value: unknown) => String(value ?? "").replace(/_/g, " ");
const time = (iso: string) => new Date(iso).toLocaleString();

function savedSession(): ConsoleSession | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    const session = raw ? (JSON.parse(raw) as ConsoleSession) : null;
    return session && new Date(session.expires_at) > new Date() ? session : null;
  } catch {
    return null;
  }
}

export function Console() {
  const [session, setSession] = useState<ConsoleSession | null>(savedSession);

  useEffect(() => {
    document.title = "HiveMart console";
  }, []);

  const signedIn = (next: ConsoleSession) => {
    try {
      sessionStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      // kept for this page only
    }
    setSession(next);
  };
  const signOut = () => {
    try {
      sessionStorage.removeItem(KEY);
    } catch {
      // nothing kept
    }
    setSession(null);
  };

  return session ? <Desk session={session} onSignOut={signOut} /> : <StaffSignIn onSignedIn={signedIn} />;
}

function StaffSignIn({ onSignedIn }: { onSignedIn: (session: ConsoleSession) => void }) {
  const [staff, setStaff] = useState<Executive[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    executives()
      .then(setStaff)
      .catch(() => setError("Couldn't reach the simulated business. Is it running?"));
  }, []);

  const pick = async (executiveId: string) => {
    try {
      onSignedIn(await consoleSignIn(executiveId));
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "sign-in failed");
    }
  };

  return (
    <main className="sign-in">
      <h1>HiveMart customer care console</h1>
      <p className="note muted">Made-up staff for the demo; no password is asked.</p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="customers">
        {staff.map((person) => (
          <button key={person.executive_id} type="button" onClick={() => void pick(person.executive_id)}>
            <span className="name">{person.name}</span>
            <span className="id">{person.executive_id}</span>
          </button>
        ))}
      </div>
    </main>
  );
}

function Desk({ session, onSignOut }: { session: ConsoleSession; onSignOut: () => void }) {
  const token = session.console_token;
  const [which, setWhich] = useState<"open" | "all">("open");
  const [rows, setRows] = useState<TicketRow[]>([]);
  const [chosen, setChosen] = useState<string | null>(null);
  const [ticket, setTicket] = useState<TicketView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0); // a decision made here: look again at once

  useEffect(() => {
    let stopped = false;
    const look = async () => {
      try {
        const found = await listTickets(token, which);
        if (stopped) return;
        setRows(found);
        const pick = chosen ?? found[0]?.ticket_id ?? null;
        if (pick !== chosen) setChosen(pick);
        const view = pick ? await loadTicket(token, pick) : null;
        if (!stopped) setTicket(view);
        setError(null);
      } catch (exc) {
        if (stopped) return;
        if (exc instanceof ApiError && exc.status === 401) return onSignOut();
        setError(exc instanceof Error ? exc.message : "the console could not reach the simulated business");
      }
    };
    void look();
    const timer = window.setInterval(() => void look(), EVERY_MS);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [token, which, chosen, tick, onSignOut]);

  return (
    <main className="panel">
      <aside className="case-list">
        <header>
          <strong>Tickets</strong>
          <button type="button" onClick={onSignOut}>
            Sign out
          </button>
        </header>
        <p className="muted">
          {session.name} ({session.executive_id})
        </p>
        <div className="which" role="group" aria-label="Which tickets">
          <button type="button" aria-pressed={which === "open"} onClick={() => setWhich("open")}>
            Open
          </button>
          <button type="button" aria-pressed={which === "all"} onClick={() => setWhich("all")}>
            All
          </button>
        </div>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {!rows.length && !error && <p className="muted">No tickets {which === "open" ? "waiting" : "yet"}.</p>}
        {rows.map((row) => (
          <button
            key={row.ticket_id}
            type="button"
            className={`case-row${row.ticket_id === chosen ? " chosen" : ""}`}
            onClick={() => setChosen(row.ticket_id)}
          >
            <span>
              <strong>{row.ticket_id}</strong> <span className={`tag ${row.status.toLowerCase()}`}>{words(row.status)}</span>
              {row.priority === "high" && <span className="tag high">high</span>}
            </span>
            <span>{words(row.issue_type)}</span>
            <span className="muted">
              {row.customer_name} · {row.order_id ?? "no order"} · {words(row.reason)}
            </span>
          </button>
        ))}
      </aside>
      <section className="case-detail">
        {ticket ? (
          <TicketDetail ticket={ticket} token={token} onDecided={() => setTick((n) => n + 1)} />
        ) : (
          <p className="muted">Pick a ticket.</p>
        )}
      </section>
    </main>
  );
}

function TicketDetail({ ticket, token, onDecided }: { ticket: TicketView; token: string; onDecided: () => void }) {
  const file = ticket.handoff;
  const rules = (file["rules"] as Record<string, unknown>[] | undefined) ?? [];
  const checked = (file["checked"] as Record<string, unknown>[] | undefined) ?? [];
  const open = (file["open_questions"] as string[] | undefined) ?? [];
  const records = file["records"] as { verdict?: string; facts?: string[]; contradictions?: string[] } | undefined;
  const claimed = file["claimed"] as { items?: string[]; amount_paise?: number | null; money_to?: string | null } | undefined;
  const trip = file["trip"] as Record<string, unknown> | undefined;

  return (
    <>
      <h2>
        {ticket.ticket_id} · {words(ticket.case.issue_type)}{" "}
        <span className={`tag ${ticket.status.toLowerCase()}`}>{words(ticket.status)}</span>
        {ticket.priority === "high" && <span className="tag high">high priority</span>}
      </h2>
      <p className="muted">
        {ticket.case.customer_name} ({ticket.case.customer_id}) · order {ticket.case.order_id ?? "none"} · case{" "}
        {ticket.case.case_id} ({words(ticket.case.state)}) · opened {time(ticket.created_at)}
      </p>

      <h3>Why it is with you</h3>
      <p>{words(file["reason_words"])}</p>
      <p>
        <strong>Next step:</strong> {words(file["next_step"])}
      </p>

      <h3>Summary</h3>
      <p className="summary">{ticket.summary}</p>

      {ticket.risk_explanation && (
        <>
          <h3>Risk check (for you only; never told to the customer)</h3>
          <p className="summary">{ticket.risk_explanation}</p>
        </>
      )}

      {typeof file["customer_words"] === "string" && (
        <>
          <h3>The customer's words</h3>
          <blockquote>{file["customer_words"] as string}</blockquote>
        </>
      )}

      {claimed && (claimed.items?.length || claimed.amount_paise) ? (
        <p>
          <strong>Claimed:</strong> {claimed.items?.join(", ") || "—"}
          {claimed.amount_paise ? ` · ${rupees(claimed.amount_paise)}` : ""}
          {claimed.money_to ? ` · to the ${words(claimed.money_to)}` : ""}
        </p>
      ) : null}

      {rules.length > 0 && (
        <>
          <h3>What the rules said</h3>
          <table className="rules">
            <thead>
              <tr>
                <th>Part</th>
                <th>Outcome</th>
                <th>Most</th>
                <th>Why</th>
              </tr>
            </thead>
            <tbody>
              {rules.map((part) => (
                <tr key={String(part["part"])}>
                  <td>{String(part["name"] ?? part["part"])}</td>
                  <td>{words(part["outcome"])}</td>
                  <td>
                    {typeof part["max_amount_paise"] === "number" && part["outcome"] !== "person"
                      ? rupees(part["max_amount_paise"])
                      : "—"}
                  </td>
                  <td>{words(part["why"])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {checked.length > 0 && (
        <>
          <h3>What HiveMind checked</h3>
          <ul>
            {checked.map((one, i) => (
              <li key={i}>
                <strong>{words(one["check"])}</strong>: {String(one["claim"] ?? "")}
              </li>
            ))}
          </ul>
        </>
      )}

      {records && (
        <>
          <h3>The records ({words(records.verdict)})</h3>
          <ul>
            {(records.facts ?? []).map((fact, i) => (
              <li key={`f${i}`}>{fact}</li>
            ))}
            {(records.contradictions ?? []).map((why, i) => (
              <li key={`c${i}`} className="warn">
                In conflict: {why}
              </li>
            ))}
          </ul>
        </>
      )}

      {open.length > 0 && (
        <>
          <h3>Still open</h3>
          <ul>
            {open.map((q, i) => (
              <li key={i}>{q}</li>
            ))}
          </ul>
        </>
      )}

      {trip && (
        <>
          <h3>The delivery trip</h3>
          {trip["assigned"] ? (
            <p>
              Rider {String(trip["rider_id"])} · trip {String(trip["trip_id"])} · {words(trip["status"])} · delivered{" "}
              {trip["delivered_at"] ? time(String(trip["delivered_at"])) : "—"} · partner notes {String(trip["partner_notes"] ?? 0)}
            </p>
          ) : (
            <p>No trip was assigned.</p>
          )}
        </>
      )}

      {ticket.status === "OPEN" ? (
        <DecisionForm ticket={ticket} token={token} onDecided={onDecided} />
      ) : (
        ticket.decision && (
          <p className="decided">
            Decided by {ticket.decided_by}: {eventLine({ type: "decided", payload: ticket.decision, at: "", by_whom: "" })}
          </p>
        )
      )}

      <h3>History</h3>
      <ul className="events">
        {ticket.events.map((event, i) => (
          <li key={i}>
            <span className="muted">{time(event.at)}</span> <strong>{words(event.type)}</strong> ({event.by_whom})
            {eventLine(event) && <> · {eventLine(event)}</>}
          </li>
        ))}
      </ul>
    </>
  );
}

function DecisionForm({ ticket, token, onDecided }: { ticket: TicketView; token: string; onDecided: () => void }) {
  const [draft, setDraft] = useState<Draft>(emptyDraft);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    setDraft(emptyDraft); // a new ticket starts a new form
    setProblem(null);
  }, [ticket.ticket_id]);

  const ways = WAYS.filter((w) => w.value !== "cancel" || ticket.can_cancel);
  const paying = draft.way === "refund_to_source" || draft.way === "wallet_credit";

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const body = decisionBody(draft, ticket.claimable, ticket.can_cancel);
    if (typeof body === "string") return setProblem(body);
    setSending(true);
    try {
      await decideTicket(token, ticket.ticket_id, body);
      setProblem(null);
      setDraft(emptyDraft);
      onDecided();
    } catch (exc) {
      setProblem(exc instanceof Error ? exc.message : "the decision was not saved");
    } finally {
      setSending(false);
    }
  };

  return (
    <form className="decide" onSubmit={(event) => void submit(event)}>
      <h3>Your decision</h3>
      <div role="radiogroup" aria-label="Decision" className="which">
        {(["approve", "reject", "ask"] as const).map((d) => (
          <button
            key={d}
            type="button"
            role="radio"
            aria-checked={draft.decision === d}
            onClick={() => setDraft({ ...draft, decision: d })}
          >
            {d === "approve" ? "Approve" : d === "reject" ? "Reject" : "Ask the customer"}
          </button>
        ))}
      </div>

      {draft.decision === "approve" && (
        <>
          <label>
            How
            <select value={draft.way} onChange={(e) => setDraft({ ...draft, way: e.target.value as Draft["way"] })}>
              {ways.map((w) => (
                <option key={w.value} value={w.value}>
                  {w.label}
                </option>
              ))}
            </select>
          </label>
          {paying &&
            (ticket.claimable.length ? (
              <table className="rules">
                <thead>
                  <tr>
                    <th>Part</th>
                    <th>Most the records allow</th>
                    <th>Amount (₹)</th>
                  </tr>
                </thead>
                <tbody>
                  {ticket.claimable.map((item) => (
                    <tr key={item.part}>
                      <td>{item.name}</td>
                      <td>{rupees(item.max_amount_paise)}</td>
                      <td>
                        <input
                          inputMode="decimal"
                          aria-label={`Amount for ${item.name}`}
                          value={draft.amounts[item.part] ?? ""}
                          onChange={(e) => setDraft({ ...draft, amounts: { ...draft.amounts, [item.part]: e.target.value } })}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="muted">Nothing on this order is left to refund.</p>
            ))}
        </>
      )}

      {draft.decision === "reject" && (
        <label>
          Reason the customer is told
          <select value={draft.reason} onChange={(e) => setDraft({ ...draft, reason: e.target.value })}>
            <option value="">Pick one</option>
            {rejectReasons(ticket.case.issue_type).map((r) => (
              <option key={r.value} value={r.value}>
                {r.label}
              </option>
            ))}
          </select>
        </label>
      )}

      {draft.decision === "ask" && (
        <label>
          Question (goes into the customer's chat as you type it)
          <textarea
            rows={3}
            value={draft.question}
            maxLength={MAX_QUESTION}
            onChange={(e) => setDraft({ ...draft, question: e.target.value })}
          />
        </label>
      )}

      {problem && (
        <p className="error" role="alert">
          {problem}
        </p>
      )}
      <button type="submit" disabled={sending}>
        {sending ? "Saving…" : "Save decision"}
      </button>
    </form>
  );
}
