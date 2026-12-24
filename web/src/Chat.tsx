import { useEffect, useRef } from "react";
import { MAX_PHOTOS, PHOTO_TYPES, type Session } from "./api";
import { Receipt, Working } from "./ChatParts";
import { Mark } from "./Mark";
import { AI_NOTICE, MAX_CHARS, QUICK, useChat } from "./useChat";

// the customer chat by itself, for a window with no room for the map (or a browser that cannot draw it)
export function Chat({ session, onSignOut }: { session: Session; onSignOut: () => void }) {
  const { chat, conversationId, draft, setDraft, photos, setPhotos, photoError, loadError, picker, chips, open, send,
    submit, onKey, pickPhotos } = useChat(session, onSignOut);
  const feed = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const f = feed.current;
    if (f) f.scrollTop = f.scrollHeight;
  }, [chat.messages]);

  const last = chat.messages[chat.messages.length - 1];
  const withAPerson = !chat.busy && last?.role === "assistant" && last.withAPerson;

  return (
    <main className="hive plain">
      <section className="shop" aria-label="Customer chat">
        <header>
          <Mark />
          <h1>HiveMart support</h1>
        </header>
        <p className="who">
          <span>
            {session.name} <span className="id">({session.customer_id})</span>
          </span>
          <button type="button" className="link" onClick={() => void open(true)} disabled={chat.busy}>
            New chat
          </button>
          <button type="button" className="link" onClick={onSignOut}>
            Sign out
          </button>
        </p>
        <p className="notice">{AI_NOTICE}</p>

        <div className="feed" ref={feed} aria-live="polite">
          {loadError && (
            <p className="error" role="alert">
              {loadError}{" "}
              <button type="button" onClick={() => void open(false)}>
                Retry
              </button>
            </p>
          )}
          {chat.messages.map((message) => {
            if (message.writing && !message.text) return <Working key={message.key} lines={message.lines} />;
            return [
              <div key={message.key} className={`b ${message.role === "customer" ? "c" : "a"}`}>
                {message.text}
                {message.photos > 0 && (
                  <span className="tag">
                    {message.photos === 1 ? "Photo attached" : `${message.photos} photos attached`}
                  </span>
                )}
              </div>,
              ...message.paid.map((p) => <Receipt key={`${message.key}-${p.order_id}-${p.amount_paise}`} paid={p} />),
            ];
          })}
          {withAPerson && <div className="now">Waiting for a person in customer care</div>}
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
        </div>

        <footer className="type">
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
          <form className="box" onSubmit={submit}>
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
              className="add"
              title="Add photo"
              aria-label="Add photo"
              onClick={() => picker.current?.click()}
              disabled={chat.busy || !conversationId || photos.length >= MAX_PHOTOS}
            >
              +
            </button>
            <textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value.slice(0, MAX_CHARS))}
              onKeyDown={onKey}
              placeholder="Type your message"
              rows={2}
              aria-label="Your message"
            />
            <button
              type="submit"
              className="send"
              disabled={chat.busy || (!draft.trim() && !photos.length) || !conversationId}
            >
              Send
            </button>
          </form>
        </footer>
      </section>
    </main>
  );
}
