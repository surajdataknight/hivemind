import { useEffect, useReducer, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent } from "react";
import {
  ApiError,
  MAX_PHOTOS,
  PHOTO_TYPES,
  loadConversation,
  photoProblem,
  sendMessage,
  startConversation,
  uploadPhoto,
  type Session,
} from "./api";
import { chatReducer, emptyChat } from "./chatState";
import type { Chip, Intent } from "./sse";

const CONVERSATION_KEY = "hivemind.conversation";
const MAX_CHARS = 2000;
const PHOTO_WORDS = "Here is the photo."; // what goes with photos sent with no words (a message needs some)
const LOOK_EVERY_MS = 4000; // while idle: a message hivemind writes later (a person's decision) shows up

// buttons that already know what the customer wants, so no model has to read the message
const QUICK: { label: string; intent: Intent }[] = [
  { label: "Where is my order?", intent: { case_type: "where_is_my_order" } },
  { label: "My coupon didn't apply", intent: { case_type: "offers_coupons" } },
];

export function Chat({ session, onSignOut }: { session: Session; onSignOut: () => void }) {
  const [chat, dispatch] = useReducer(chatReducer, emptyChat);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [photos, setPhotos] = useState<File[]>([]);
  const [photoError, setPhotoError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const opened = useRef(false);
  const busy = useRef(false);
  busy.current = chat.busy;
  const token = session.session_token;

  const open = async (fresh: boolean) => {
    setLoadError(null);
    try {
      const saved = fresh ? null : sessionStorage.getItem(CONVERSATION_KEY);
      const conversation = saved ? await loadConversation(token, saved) : await startConversation(token);
      sessionStorage.setItem(CONVERSATION_KEY, conversation.conversation_id);
      setConversationId(conversation.conversation_id);
      dispatch({ type: "loaded", messages: conversation.messages });
    } catch (problem) {
      if (problem instanceof ApiError && problem.status === 401) return onSignOut();
      if (problem instanceof ApiError && problem.status === 404 && !fresh) return open(true);
      setLoadError("Couldn't reach the HiveMind chat service. Is it running?");
    }
  };

  useEffect(() => {
    // once per sign-in, also when react runs effects twice in development
    if (opened.current) return;
    opened.current = true;
    void open(false);
  });

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [chat.messages]);

  useEffect(() => {
    if (!conversationId) return;
    const timer = window.setInterval(() => {
      if (busy.current) return;
      loadConversation(token, conversationId)
        .then((conversation) => dispatch({ type: "later", messages: conversation.messages }))
        .catch(() => undefined); // the next look tries again
    }, LOOK_EVERY_MS);
    return () => window.clearInterval(timer);
  }, [conversationId, token]);

  const send = async (text: string, intent?: Intent, withPhotos: File[] = []) => {
    const clean = text.trim() || (withPhotos.length ? PHOTO_WORDS : "");
    if (!clean || chat.busy || !conversationId) return;
    const clientMsgId = crypto.randomUUID();
    dispatch({ type: "sent", text: clean, clientMsgId, photos: withPhotos.length });
    try {
      const photoIds: string[] = [];
      for (const photo of withPhotos) photoIds.push(await uploadPhoto(token, conversationId, photo));
      await sendMessage(token, conversationId, { text: clean, clientMsgId, intent, photoIds }, (event) =>
        dispatch({ type: "event", event }),
      );
    } catch (problem) {
      if (problem instanceof ApiError && problem.status === 401) return onSignOut();
      const busy = problem instanceof ApiError && problem.status === 409;
      dispatch({
        type: "failed",
        detail: busy ? "Still working on your last message. Try again in a moment." : "Couldn't send that. Try again.",
      });
    }
  };

  const sendDraft = () => {
    if (chat.busy || !conversationId || (!draft.trim() && !photos.length)) return;
    void send(draft, undefined, photos);
    setDraft("");
    setPhotos([]);
    setPhotoError(null);
  };

  const pickPhotos = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(event.target.files ?? []);
    event.target.value = ""; // the same file can be picked again after it is removed
    const problem = picked.map(photoProblem).find((p) => p !== null) ?? null;
    const fine = picked.filter((file) => photoProblem(file) === null);
    const kept = [...photos, ...fine].slice(0, MAX_PHOTOS);
    setPhotos(kept);
    setPhotoError(problem ?? (photos.length + fine.length > MAX_PHOTOS ? `At most ${MAX_PHOTOS} photos at a time.` : null));
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    sendDraft();
  };

  const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendDraft();
    }
  };

  const last = chat.messages[chat.messages.length - 1];
  const chips: Chip[] = last && last.role === "assistant" && !chat.busy ? last.chips : [];

  return (
    <main className="chat">
      <header>
        <div>
          <h1>HiveMart support</h1>
          <p className="muted">
            Signed in as {session.name} ({session.customer_id})
          </p>
        </div>
        <div className="actions">
          <button type="button" onClick={() => void open(true)} disabled={chat.busy}>
            New chat
          </button>
          <button type="button" onClick={onSignOut}>
            Sign out
          </button>
        </div>
      </header>

      <p className="notice">
        You are chatting with HiveMind, an AI assistant, not a person. It reads your orders, deliveries and coupons to
        answer you. When it can't settle something itself, a person in customer care reviews it and the answer comes
        back here.
      </p>

      <section className="messages" aria-live="polite">
        {loadError && (
          <p className="error" role="alert">
            {loadError}{" "}
            <button type="button" onClick={() => void open(false)}>
              Retry
            </button>
          </p>
        )}
        {chat.messages.map((message) => (
          <div key={message.key} className={`bubble ${message.role}`}>
            {message.writing && !message.text ? (
              <>
                <span className="typing" aria-label="HiveMind is working on it">
                  <i />
                  <i />
                  <i />
                </span>
                {message.status && <span className="progress">{message.status}…</span>}
              </>
            ) : (
              <>
                {message.text}
                {message.photos > 0 && (
                  <span className="photo-tag">
                    {message.photos === 1 ? "Photo attached" : `${message.photos} photos attached`}
                  </span>
                )}
              </>
            )}
          </div>
        ))}
        {chips.length > 0 && (
          <div className="chips">
            {chips.map((chip) => (
              <button key={chip.label} type="button" onClick={() => void send(chip.text, chip.intent)}>
                {chip.label}
              </button>
            ))}
          </div>
        )}
        {chat.error && (
          <p className="error" role="alert">
            {chat.error}
          </p>
        )}
        <div ref={bottom} />
      </section>

      <footer>
        <div className="quick">
          {QUICK.map((quick) => (
            <button
              key={quick.label}
              type="button"
              disabled={chat.busy || !conversationId}
              onClick={() => void send(quick.label, quick.intent)}
            >
              {quick.label}
            </button>
          ))}
        </div>
        {photos.length > 0 && (
          <ul className="picked" aria-label="Photos to send">
            {photos.map((photo, i) => (
              <li key={`${photo.name}-${i}`}>
                {photo.name}
                <button
                  type="button"
                  aria-label={`Remove ${photo.name}`}
                  onClick={() => setPhotos(photos.filter((_, j) => j !== i))}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
        {photoError && (
          <p className="error" role="alert">
            {photoError}
          </p>
        )}
        <form onSubmit={submit}>
          <input
            ref={picker}
            type="file"
            accept={PHOTO_TYPES.join(",")}
            multiple
            hidden
            onChange={pickPhotos}
            aria-label="Choose photos"
          />
          <button
            type="button"
            className="photo-button"
            onClick={() => picker.current?.click()}
            disabled={chat.busy || !conversationId || photos.length >= MAX_PHOTOS}
          >
            Add photo
          </button>
          <textarea
            value={draft}
            onChange={(event) => setDraft(event.target.value.slice(0, MAX_CHARS))}
            onKeyDown={onKey}
            placeholder="Type your message"
            rows={2}
            aria-label="Your message"
          />
          <button type="submit" disabled={chat.busy || (!draft.trim() && !photos.length) || !conversationId}>
            Send
          </button>
        </form>
      </footer>
    </main>
  );
}
