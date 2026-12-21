// the customer chat beside the live map of how hivemind handles each message. the chat works as it does on the plain
// screen; the map shows the real run of the message picked (the latest, or one clicked), behind the panel key. three
// saved runs can be watched too: the chat then shows the example's chat, in step with the map.

import "@fontsource-variable/mona-sans/standard.css";
import "./hive.css";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, MAX_PHOTOS, PHOTO_TYPES, type Session } from "./api";
import type { Message } from "./chatState";
import type { Paid } from "./sse";
import { createMap, type LiveMap } from "./map/engine";
import { EXAMPLES, exampleChat, type Example } from "./map/examples";
import { PANEL_KEY, loadStories } from "./map/live";
import type { Story } from "./map/types";
import { AI_NOTICE, MAX_CHARS, QUICK, useChat } from "./useChat";

const HOLD_MS = 12000; // the longest a reply waits, after it arrived, for its drop to land on the map
const FIND_MS = 2000; // how long a reply that came before its story waits for the story to show up
const LOOK_MS = { busy: 400, running: 2000, idle: 4000 };

export const rupees = (paise: number) => "₹" + (paise % 100 ? (paise / 100).toFixed(2) : String(paise / 100));

function savedKey(): string {
  try {
    return sessionStorage.getItem(PANEL_KEY) ?? "";
  } catch {
    return "";
  }
}

// the customer message a reply answers: the nearest one above it
function askedBy(messages: Message[], i: number): string | null {
  for (let j = i - 1; j >= 0; j--) if (messages[j].role === "customer") return messages[j].clientMsgId;
  return null;
}

function Receipt({ paid }: { paid: Paid }) {
  return (
    <div className="paid">
      <strong>{rupees(paid.amount_paise)}</strong>
      {paid.cancelled ? `Order ${paid.order_id} is cancelled. ` : ""}
      {paid.to === "wallet" ? "In your HiveMart wallet." : "On its way back to how you paid."}
    </div>
  );
}

const Working = ({ lines, reply }: { lines: string[]; reply?: string }) => (
  <div className="now lines" data-reply={reply} aria-label="HiveMind is working on it">
    {lines.length ? (
      lines.map((line) => <p key={line}>{line}…</p>)
    ) : (
      <span className="dots">
        <i />
        <i />
        <i />
      </span>
    )}
  </div>
);

const without = (set: ReadonlySet<string>, id: string) => {
  if (!set.has(id)) return set;
  const next = new Set(set);
  next.delete(id);
  return next;
};

export function Hive({ session, onSignOut, onNoMap }: { session: Session; onSignOut: () => void; onNoMap: () => void }) {
  const [key, setKey] = useState(savedKey);
  const [typed, setTyped] = useState("");
  const [keyError, setKeyError] = useState<string | null>(null);
  const [off, setOff] = useState<string | null>(null); // the agents service has no panel key set
  const [stories, setStories] = useState<Story[]>([]);
  const [shown, setShown] = useState<string | null>(null); // the message whose story is on the map
  const [held, setHeld] = useState<ReadonlySet<string>>(new Set()); // replies kept back until their drop lands
  const [example, setExample] = useState<Example | null>(null); // a saved run on the map and in the chat
  const [moment, setMoment] = useState({ id: "", step: 0, answered: 0 }); // where the map's story is
  const root = useRef<HTMLDivElement>(null);
  const feed = useRef<HTMLDivElement>(null);
  const map = useRef<LiveMap | null>(null);
  const kick = useRef<() => void>(() => undefined);
  const holding = useRef(held);
  holding.current = held;
  const known = useRef(stories);
  known.current = stories;

  const c = useChat(session, onSignOut, (id) => {
    setExample(null);
    setShown(id);
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (map.current && key && !off && !document.hidden && !calm) setHeld((h) => new Set(h).add(id));
    kick.current();
  });
  const { chat, conversationId } = c;
  const busy = useRef(chat.busy);
  busy.current = chat.busy;

  // where on the chat's edge a message leaves for the map, or its answer lands
  const edge = (which: "out" | "in", id: string, answer: number) => {
    const box = feed.current?.getBoundingClientRect(), top = (box?.top ?? 0) + 24, bottom = (box?.bottom ?? innerHeight) - 24;
    const all = (attr: string) => [...(feed.current?.querySelectorAll<HTMLElement>(`[${attr}="${CSS.escape(id)}"]`) ?? [])];
    const replies = all("data-reply");
    const el = which === "out" ? all("data-msg")[0] : (replies[Math.min(answer, replies.length - 1)] ?? all("data-msg")[0]);
    if (!el) return bottom;
    const r = el.getBoundingClientRect();
    return Math.min(bottom, Math.max(top, r.top + Math.min(r.height, 64) / 2));
  };
  const edgeRef = useRef(edge);
  edgeRef.current = edge;

  useEffect(() => {
    const made = createMap(root.current!, {
      edge: (which, id, answer) => edgeRef.current(which, id, answer),
      landed: (id) => setHeld((h) => without(h, id)),
      hurry: (id) => holding.current.has(id),
      moment: (id, step, answered) =>
        setMoment((m) => (m.id === id && m.step === step && m.answered === answered ? m : { id, step, answered })),
    });
    if (!made) {
      onNoMap();
      return;
    }
    map.current = made;
    return () => {
      made.destroy();
      map.current = null;
    };
  }, [onNoMap]);

  useEffect(
    () => map.current?.show(example ? [example.story] : stories, example ? example.story.message_id : shown),
    [stories, shown, example],
  );
  useEffect(() => {
    map.current?.lock(!key || !!off);
    if (!key || off) setExample(null);
  }, [key, off]);

  // a new chat starts a new map
  useEffect(() => {
    setStories([]);
    setShown(null);
    setHeld(new Set());
  }, [conversationId]);

  // the stories, looked at often while a message runs and seldom when nothing does
  useEffect(() => {
    if (!key || !conversationId) return;
    let stop = false, timer = 0, inFlight = false, again = false;
    const tick = async () => {
      if (inFlight) {
        again = true;
        return;
      }
      inFlight = true;
      window.clearTimeout(timer);
      let wait = LOOK_MS.idle;
      try {
        const next = await loadStories(key, conversationId);
        if (stop) return;
        setStories((old) => (JSON.stringify(old) === JSON.stringify(next) ? old : next));
        setOff(null);
        setKeyError(null);
        if (busy.current || holding.current.size) wait = LOOK_MS.busy;
        else if (next.some((s) => s.running || s.waits === "person")) wait = LOOK_MS.running;
      } catch (problem) {
        if (stop) return;
        if (problem instanceof ApiError && problem.status === 401) {
          sessionStorage.removeItem(PANEL_KEY);
          setKey("");
          setHeld(new Set());
          setKeyError("That key is not right.");
          return;
        }
        if (problem instanceof ApiError && problem.status === 503) {
          setOff(problem.message);
          setHeld(new Set());
          return;
        }
        // anything else: the next look tries again
      } finally {
        inFlight = false;
      }
      if (!stop) timer = window.setTimeout(tick, again ? 0 : wait);
      again = false;
    };
    kick.current = () => void tick();
    void tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
      kick.current = () => undefined;
    };
  }, [key, conversationId]);

  // the reply is in, or the send failed. a reply shows when its drop lands, at the latest HOLD_MS later; one whose
  // story has not shown up within FIND_MS (the map cannot reach it) shows then
  const wasBusy = useRef(false);
  useEffect(() => {
    if (wasBusy.current && !chat.busy) {
      const ids = [...holding.current], letGo = (id: string) => setHeld((h) => without(h, id));
      if (chat.error) ids.forEach(letGo);
      else {
        kick.current();
        for (const id of ids) {
          window.setTimeout(() => known.current.some((s) => s.message_id === id) || letGo(id), FIND_MS);
          window.setTimeout(() => letGo(id), HOLD_MS);
        }
      }
    }
    wasBusy.current = chat.busy;
  }, [chat.busy, chat.error]);

  // a hidden tab plays nothing, so nothing waits for it
  useEffect(() => {
    const look = () => {
      if (document.hidden) setHeld(new Set());
    };
    document.addEventListener("visibilitychange", look);
    return () => document.removeEventListener("visibilitychange", look);
  }, []);

  const followed = example ? moment : null; // an example's chat moves with the map
  useEffect(() => {
    const f = feed.current;
    if (f) f.scrollTop = f.scrollHeight;
  }, [chat.messages, held, example, followed]);

  const watch = (e: Example) => {
    setMoment({ id: "", step: 0, answered: 0 });
    setExample(e);
  };

  const unlock = (event: FormEvent) => {
    event.preventDefault();
    const k = typed.trim();
    if (!k) return;
    sessionStorage.setItem(PANEL_KEY, k);
    setKey(k);
    setTyped("");
    setKeyError(null);
  };

  const told = (id: string | null) => id !== null && stories.some((s) => s.message_id === id);
  const lastReply = [...chat.messages].reverse().find((m) => m.role === "assistant" && !m.writing);
  const lastHeld = chat.messages.some((m, i) => m.role === "assistant" && held.has(askedBy(chat.messages, i) ?? ""));
  const playing = example?.story.message_id ?? "";
  const ex = example && (moment.id === playing ? exampleChat(example, moment.step, moment.answered) : exampleChat(example, 0, 0));

  return (
    <div className="hive">
      <div className="map" ref={root} />
      {!key && (
        <form className="unlock" onSubmit={unlock}>
          <input
            type="password"
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            placeholder="Panel key"
            aria-label="Panel key"
            autoComplete="off"
          />
          <button type="submit">Open the map</button>
          {keyError && (
            <span className="error" role="alert">
              {keyError}
            </span>
          )}
        </form>
      )}
      {key && off && (
        <p className="unlock error" role="alert">
          {off}
        </p>
      )}
      {key && !off && (
        <nav className="examples" aria-label="Watch an example">
          <span>Watch an example</span>
          {EXAMPLES.map((e) => (
            <button
              key={e.name}
              type="button"
              className={e === example ? "on" : undefined}
              aria-pressed={e === example}
              onClick={() => watch(e)}
            >
              {e.label}
            </button>
          ))}
        </nav>
      )}

      <section className="shop" aria-label="Customer chat">
        <header>
          <svg viewBox="0 0 36 36" aria-hidden="true">
            <path d="M18 2 32 10v16L18 34 4 26V10z" fill="#f7b52c" />
            <path d="M11 15h14l-1.6 9.5H12.6z" fill="#0b6e4f" />
            <path d="M14 15c0-6 8-6 8 0" fill="none" stroke="#0b6e4f" strokeWidth="2.4" />
          </svg>
          <h1>HiveMart support</h1>
        </header>
        <p className="who">
          <span>
            Signed in as {session.name} ({session.customer_id})
          </span>
          <button type="button" className="link" onClick={() => void c.open(true)} disabled={chat.busy}>
            New chat
          </button>
          <button type="button" className="link" onClick={onSignOut}>
            Sign out
          </button>
        </p>
        {example ? (
          <p className="notice example">
            An example: {example.customer}&apos;s chat, saved from a test run on made-up records, with a scripted model in
            place of the cloud AI.{" "}
            <button type="button" className="link" onClick={() => setExample(null)}>
              Back to your chat
            </button>
          </p>
        ) : (
          <p className="notice">{AI_NOTICE}</p>
        )}

        <div className="feed" ref={feed} aria-live="polite">
          {example && ex && (
            <>
              {ex.said.map((m, i) =>
                m.role === "customer" ? (
                  <div key={i} className="b c" data-msg={m.id}>
                    {m.text}
                  </div>
                ) : (
                  <div key={i} className="b a">
                    {m.text}
                  </div>
                ),
              )}
              {ex.working && <Working lines={ex.lines} reply={playing} />}
              {ex.replies.map((m, i) => [
                <div key={`r${i}`} className="b a" data-reply={playing}>
                  {m.text}
                </div>,
                ...m.paid.map((p) => <Receipt key={`r${i}-${p.order_id}-${p.amount_paise}`} paid={p} />),
              ])}
              {ex.waiting && (
                <div className="now" data-reply={playing}>
                  Waiting for a person in customer care
                </div>
              )}
            </>
          )}
          {!example && c.loadError && (
            <p className="error" role="alert">
              {c.loadError}{" "}
              <button type="button" onClick={() => void c.open(false)}>
                Retry
              </button>
            </p>
          )}
          {!example && chat.messages.map((m, i) => {
            const tag = m.photos > 0 && (
              <span className="tag">{m.photos === 1 ? "Photo attached" : `${m.photos} photos attached`}</span>
            );
            if (m.role === "customer")
              return m.clientMsgId && told(m.clientMsgId) ? (
                <button
                  key={m.key}
                  type="button"
                  className={`b c${m.clientMsgId === shown ? " on" : ""}`}
                  data-msg={m.clientMsgId}
                  onClick={() => setShown(m.clientMsgId)}
                  title="Show how HiveMind handled this message"
                >
                  {m.text}
                  {tag}
                </button>
              ) : (
                <div key={m.key} className="b c" data-msg={m.clientMsgId ?? undefined}>
                  {m.text}
                  {tag}
                </div>
              );
            const asked = askedBy(chat.messages, i);
            if ((asked !== null && held.has(asked)) || (m.writing && !m.text))
              return <Working key={m.key} lines={m.lines} reply={asked ?? undefined} />;
            return [
              <div key={m.key} className="b a" data-reply={asked ?? undefined}>
                {m.text}
              </div>,
              ...m.paid.map((p) => <Receipt key={`${m.key}-${p.order_id}-${p.amount_paise}`} paid={p} />),
            ];
          })}
          {!example && !chat.busy && !lastHeld && lastReply?.withAPerson && (
            <div className="now">Waiting for a person in customer care</div>
          )}
          {!example && !lastHeld && c.chips.length > 0 && (
            <div className="chips">
              {c.chips.map((chip) => (
                <button key={chip.label} type="button" onClick={() => void c.send(chip.text, chip.intent)}>
                  {chip.label}
                </button>
              ))}
            </div>
          )}
          {!example && chat.error && (
            <p className="error" role="alert">
              {chat.error}
            </p>
          )}
        </div>

        <footer className="type" hidden={!!example}>
          <div className="quick">
            {QUICK.map((quick) => (
              <button
                key={quick.label}
                type="button"
                disabled={chat.busy || !conversationId}
                onClick={() => void c.send(quick.label, quick.intent)}
              >
                {quick.label}
              </button>
            ))}
          </div>
          {c.photos.length > 0 && (
            <ul className="picked" aria-label="Photos to send">
              {c.photos.map((photo, i) => (
                <li key={`${photo.name}-${i}`}>
                  {photo.name}
                  <button
                    type="button"
                    aria-label={`Remove ${photo.name}`}
                    onClick={() => c.setPhotos(c.photos.filter((_, j) => j !== i))}
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
          )}
          {c.photoError && (
            <p className="error" role="alert">
              {c.photoError}
            </p>
          )}
          <form className="box" onSubmit={c.submit}>
            <input
              ref={c.picker}
              type="file"
              accept={PHOTO_TYPES.join(",")}
              multiple
              hidden
              onChange={c.pickPhotos}
              aria-label="Choose photos"
            />
            <button
              type="button"
              className="add"
              title="Add photo"
              aria-label="Add photo"
              onClick={() => c.picker.current?.click()}
              disabled={chat.busy || !conversationId || c.photos.length >= MAX_PHOTOS}
            >
              +
            </button>
            <textarea
              value={c.draft}
              onChange={(event) => c.setDraft(event.target.value.slice(0, MAX_CHARS))}
              onKeyDown={c.onKey}
              placeholder="Type your message"
              rows={2}
              aria-label="Your message"
            />
            <button
              type="submit"
              className="send"
              disabled={chat.busy || (!c.draft.trim() && !c.photos.length) || !conversationId}
            >
              Send
            </button>
          </form>
        </footer>
      </section>
    </div>
  );
}
