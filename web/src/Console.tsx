// the customer care executive's console: the tickets hivemind opened, each case file, and the decision (approve,
// reject, ask). it talks to the business through /shop with a console token kept in this tab only; it looks for new
// tickets every 3 s. hivemind reads the decision from the business's events and carries it to the customer

import { useEffect, useState, type FormEvent } from "react";
import { ApiError } from "./api";
import { Door } from "./Door";
import { Mark } from "./Mark";
import "./desk.css";
import {
  MAX_QUESTION,
  PARTS,
  allTickets,
  consoleSignIn,
  decideTicket,
  decisionBody,
  eventLine,
  executives,
  listReason,
  loadTicket,
  newDraft,
  plain,
  reasonWords,
  rejectReasons,
  ruleLine,
  rupees,
  shownTicket,
  time,
  waysFor,
  type ConsoleSession,
  type Draft,
  type Executive,
  type TicketRow,
  type TicketView,
} from "./consoleApi";

const KEY = "hivemind.console";
const EVERY_MS = 3000;

const words = (value: unknown) => String(value ?? "").replace(/_/g, " ");
const sentence = (value: unknown) => words(value).replace(/^./, (first) => first.toUpperCase());
const day = (iso: string) => new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short" });
// an id is never broken over two lines
const keepIds = (text: string) =>
  text.split(/\b([A-Z]{2,5}-[A-Z0-9]+)\b/).map((part, i) => (i % 2 ? <span key={i} className="id">{part}</span> : part));
const plainName = (name: string) => name.replace(/ \(made up\)$/, ""); // the sign-in says it once for all of them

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
    <Door
      room="desk"
      title="HiveMart customer care"
      note="The executive's console. Made-up staff for the demo; no password is asked."
      ask="Who is on duty?"
      say={
        error ? (
          <p className="error" role="alert">
            {error}
          </p>
        ) : (
          <p>Pick a name to see the tickets that need a person.</p>
        )
      }
      groups={
        staff.length
          ? [{ title: "", people: staff.map((p) => ({ id: p.executive_id, name: plainName(p.name) })) }]
          : []
      }
      onPick={(id) => void pick(id)}
    />
  );
}

function Desk({ session, onSignOut }: { session: ConsoleSession; onSignOut: () => void }) {
  const token = session.console_token;
  const [rows, setRows] = useState<TicketRow[] | null>(null); // null until the first look
  const [shown, setShown] = useState<{ id: string | null; byHand: boolean }>({ id: null, byHand: false });
  const [ticket, setTicket] = useState<TicketView | null>(null);
  const [staff, setStaff] = useState<Record<string, string>>({ [session.executive_id]: plainName(session.name) });
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0); // a decision made here: look again at once

  useEffect(() => {
    executives()
      .then((all) => setStaff(Object.fromEntries(all.map((p) => [p.executive_id, plainName(p.name)]))))
      .catch(() => {}); // the others then go by their id
  }, []);

  useEffect(() => {
    let stopped = false;
    const look = async () => {
      try {
        const found = await allTickets(token);
        if (stopped) return;
        setRows(found);
        const pick = shownTicket(found, shown.id, shown.byHand);
        if (pick !== shown.id) setShown({ id: pick, byHand: false });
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
  }, [token, shown, tick, onSignOut]);

  return (
    <main className="hive desk">
      <aside className="rail">
        <header>
          <Mark />
          <h1>HiveMart customer care</h1>
        </header>
        <p className="who">
          <span>
            {plainName(session.name)} <span className="id">({session.executive_id})</span>
          </span>
          <button type="button" className="link" onClick={onSignOut}>
            Sign out
          </button>
        </p>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="tickets">
          {rows &&
            PARTS.map(({ title, holds }, i) => {
              const part = rows.filter((row) => holds.includes(row.status));
              if (!part.length && i > 0) return null; // the first is always there: it answers "is anything waiting?"
              return (
                <section key={title} aria-label={title}>
                  <h2>{title}</h2>
                  {!part.length && <p className="soft">Nothing right now.</p>}
                  <ul>
                    {part.map((row) => (
                      <li key={row.ticket_id}>
                        <Row row={row} chosen={row.ticket_id === shown.id} onPick={() => setShown({ id: row.ticket_id, byHand: true })} />
                      </li>
                    ))}
                  </ul>
                </section>
              );
            })}
        </div>
      </aside>
      <section className="sheet" key={ticket?.ticket_id ?? "none"}>
        {ticket ? (
          <TicketDetail
            ticket={ticket}
            token={token}
            staff={staff}
            onDecided={() => {
              setShown({ id: ticket.ticket_id, byHand: true }); // what was decided stays in view
              setTick((n) => n + 1);
            }}
          />
        ) : (
          rows?.length === 0 &&
          !error && (
            <div className="file">
              <h2>No tickets yet</h2>
              <p>When HiveMind needs a person to decide a case, its ticket shows up here by itself.</p>
            </div>
          )
        )}
      </section>
    </main>
  );
}

function Row({ row, chosen, onPick }: { row: TicketRow; chosen: boolean; onPick: () => void }) {
  const reason = listReason(row.reason);
  return (
    <button type="button" className={`ticket${chosen ? " chosen" : ""}`} aria-current={chosen} onClick={onPick}>
      <span className="line">
        <strong>{row.customer_name}</strong>
        <span>{day(row.updated_at)}</span>
      </span>
      <span className="line">
        <span>{sentence(row.issue_type)}</span>
        {row.status === "APPROVED" && <Ended mark="M2.5 6.5 5 9l4.5-6" word="Approved" />}
        {row.status === "REJECTED" && <Ended mark="M3 3l6 6M9 3l-6 6" word="Rejected" />}
        {row.status === "CLOSED" && <span>Closed</span>}
        {row.priority === "high" && row.status === "OPEN" && <span className="urgent">High priority</span>}
      </span>
      {reason && row.status === "OPEN" && <span>{sentence(reason)}</span>}
    </button>
  );
}

const Ended = ({ mark, word }: { mark: string; word: string }) => (
  <span className="ended">
    <svg viewBox="0 0 12 12" aria-hidden="true">
      <path d={mark} />
    </svg>
    {word}
  </span>
);

// whose records a finding comes from, as the executive would say it
const SOURCES: Record<string, string> = {
  inventory_store: "Store",
  customer_history: "Customer",
  media: "Photos",
};

function TicketDetail({ ticket, token, staff, onDecided }: {
  ticket: TicketView;
  token: string;
  staff: Record<string, string>;
  onDecided: () => void;
}) {
  const file = ticket.handoff;
  const rules = (file["rules"] as Record<string, unknown>[] | undefined) ?? [];
  const checked = (file["checked"] as Record<string, unknown>[] | undefined) ?? [];
  const unanswered = (file["open_questions"] as string[] | undefined) ?? [];
  const records = file["records"] as { verdict?: string; facts?: string[]; contradictions?: string[] } | undefined;
  const claimed = file["claimed"] as { items?: string[]; amount_paise?: number | null; money_to?: string | null } | undefined;
  const trip = file["trip"] as Record<string, unknown> | undefined;
  const said = typeof file["customer_words"] === "string" ? file["customer_words"] : null;
  const who = (id: string) => (id === "hivemind" ? "HiveMind" : id === "customer" ? ticket.case.customer_name : (staff[id] ?? id));

  // everything the executive decides on, each thing once: what is not settled first, then each source's records
  const proof: { from: string; note?: string; text: string; warn?: boolean }[] = [
    ...(records?.contradictions ?? []).map((why) => ({ from: "In conflict", text: sentence(plain(why)), warn: true })),
    ...unanswered.map((q) => ({ from: "Still open", text: sentence(q) })),
    ...checked.map((one) => ({
      from: SOURCES[String(one["check"])] ?? sentence(one["check"]),
      text: plain(String(one["claim"] ?? "")),
    })),
    ...(trip ? [{ from: "Delivery trip", text: tripLine(trip) }] : []),
    ...rules.map((part) => ({ from: "The rules", text: ruleLine(part) })),
    ...(ticket.risk_explanation
      ? [{ from: "Risk check", note: "for you only, never told to the customer", text: ticket.risk_explanation }]
      : []),
  ];

  const bare = !proof.length && !said; // an old claim the business kept without one

  return (
    <div className="case">
      <article className="file">
        <h2>{ticket.case.customer_name}</h2>
        <p className="facts">
          <strong>{sentence(ticket.case.issue_type)}</strong>
          {ticket.status !== "OPEN" && !ticket.decision && <strong>{sentence(ticket.status.toLowerCase())}</strong>}
          {ticket.priority === "high" && <span className="urgent">High priority</span>}
          <span>{ticket.case.order_id ?? "No order"}</span>
          <span>{ticket.case.customer_id}</span>
          <span>{ticket.ticket_id}</span>
          <span>Opened {time(ticket.created_at)}</span>
        </p>

        {said && <blockquote aria-label="The customer's words">{keepIds(said)}</blockquote>}

        {ticket.status === "OPEN" && !!file["next_step"] && (
          <>
            <h3>Next step</h3>
            <p className="next">{sentence(file["next_step"])}</p>
            <p className="why">Why it is with you: {reasonWords(ticket.reason)}</p>
          </>
        )}

        {proof.length > 0 && (
          <>
            <h3>What the records show</h3>
            <table>
              <tbody>
                {proof.map((one, i) => {
                  const again = i > 0 && proof[i - 1].from === one.from; // a source is named once
                  return (
                    <tr key={i} className={`${again ? "same" : ""}${one.warn ? " warn" : ""}`}>
                      <th scope="row">
                        {!again && one.from}
                        {one.note && <small>{one.note}</small>}
                      </th>
                      <td>{keepIds(one.text)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </>
        )}

        {/* hivemind's own telling of all this: worth having, not worth reading twice */}
        {bare ? (
          <p className="pre bare">{keepIds(plain(ticket.summary).replace(/\.?$/, "."))} No case file came with this ticket.</p>
        ) : (
          <details>
            <summary>HiveMind&apos;s write-up</summary>
            <p className="pre">{keepIds(plain(ticket.summary))}</p>
            {!!claimed && !!(claimed.items?.length || claimed.amount_paise) && (
              <p>
                Claimed: {claimed.items?.join(", ") || "no item named"}
                {claimed.amount_paise ? `, ${rupees(claimed.amount_paise)}` : ""}
                {claimed.money_to ? `, to the ${words(claimed.money_to)}` : ""}
              </p>
            )}
            {!!records?.facts?.length && (
              <>
                <p>Its reading of the records ({words(records.verdict)}):</p>
                <ul>
                  {records.facts.map((fact, i) => (
                    <li key={i}>{keepIds(plain(fact))}</li>
                  ))}
                </ul>
              </>
            )}
            <p>{ticket.case.case_id}</p>
          </details>
        )}
      </article>

      {(ticket.status === "OPEN" || ticket.decision || ticket.events.length > 0) && (
        <aside className="side" aria-label="Decision and history">
          {ticket.status === "OPEN" ? (
            <DecisionForm ticket={ticket} token={token} onDecided={onDecided} />
          ) : (
            ticket.decision && (
              <>
                <h3>{ticket.status === "INFO_REQUESTED" ? "Waiting for the customer's answer" : "The decision"}</h3>
                <p className="decided">
                  {sentence(eventLine({ type: "decided", payload: ticket.decision, at: "", by_whom: "" }))}
                </p>
                <p className="why">By {who(ticket.decided_by ?? "")}</p>
              </>
            )
          )}

          {/* that it was opened, and when, stands over the case already */}
          {ticket.events.length > 1 && (
            <>
              <h3>History</h3>
              <ol className="events">
                {ticket.events.map((event, i) => {
                  const line = event.type === "opened" ? reasonWords(event.payload["reason"]) : eventLine(event);
                  return (
                    <li key={i}>
                      <strong>{event.type === "decided" ? sentence(line) : sentence(event.type)}</strong>
                      {event.type !== "decided" && line && `: ${line}`}
                      <small>
                        {who(event.by_whom)}, {time(event.at)}
                      </small>
                    </li>
                  );
                })}
              </ol>
            </>
          )}
        </aside>
      )}
    </div>
  );
}

function tripLine(trip: Record<string, unknown>): string {
  if (!trip["assigned"]) return "No trip was assigned.";
  const notes = Number(trip["partner_notes"] ?? 0);
  const delivered = trip["delivered_at"] ? `, delivered ${time(String(trip["delivered_at"]))}` : `, ${words(trip["status"]).toLowerCase()}`;
  return (
    `Trip ${String(trip["trip_id"])} by rider ${String(trip["rider_id"])}${delivered}. ` +
    `The partner left ${notes === 0 ? "no notes" : notes === 1 ? "1 note" : `${notes} notes`}.`
  );
}

function DecisionForm({ ticket, token, onDecided }: { ticket: TicketView; token: string; onDecided: () => void }) {
  const fresh = () => newDraft(ticket.claimable, ticket.can_cancel);
  const [draft, setDraft] = useState<Draft>(fresh); // the sheet is keyed by ticket, so each ticket starts a new form
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  const ways = waysFor(ticket.claimable, ticket.can_cancel);
  const offered = ways.some((w) => w.value === draft.way); // the records can change while the form is open
  const paying = draft.way === "refund_to_source" || draft.way === "wallet_credit";

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const body = decisionBody(draft, ticket.claimable, ticket.can_cancel);
    if (typeof body === "string") return setProblem(body);
    setSending(true);
    try {
      await decideTicket(token, ticket.ticket_id, body);
      setProblem(null);
      setDraft(fresh());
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
      <div role="radiogroup" aria-label="Decision" className="ways">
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

      {draft.decision === "approve" &&
        (offered && ways.length === 1 ? (
          <p className="only">
            <strong>{ways[0].label}</strong>
            There is nothing to refund here. The customer is told that a person has taken it up.
          </p>
        ) : (
          <>
            <label>
              How
              <select
                value={offered ? draft.way : ""}
                onChange={(e) => setDraft({ ...draft, way: e.target.value as Draft["way"] })}
              >
                {!offered && <option value="">Pick one</option>}
                {ways.map((w) => (
                  <option key={w.value} value={w.value}>
                    {w.label}
                  </option>
                ))}
              </select>
            </label>
            {paying &&
              ticket.claimable.map((item) => (
                <label key={item.part} className="pay">
                  <span>
                    {item.name}
                    <small>Most the records allow: {rupees(item.max_amount_paise)}</small>
                  </span>
                  <span className="rs">
                    ₹
                    <input
                      inputMode="decimal"
                      aria-label={`Amount for ${item.name}`}
                      value={draft.amounts[item.part] ?? ""}
                      onChange={(e) => setDraft({ ...draft, amounts: { ...draft.amounts, [item.part]: e.target.value } })}
                    />
                  </span>
                </label>
              ))}
          </>
        ))}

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
          Question (the customer reads it word for word)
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
      <button type="submit" className="save" disabled={sending}>
        {sending ? "Saving…" : "Save decision"}
      </button>
    </form>
  );
}
