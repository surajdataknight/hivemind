import { useEffect, useRef } from "react";
import { MAX_PHOTOS, PHOTO_TYPES, type Session } from "./api";
import { AI_NOTICE, MAX_CHARS, QUICK, useChat } from "./useChat";

export function Chat({ session, onSignOut }: { session: Session; onSignOut: () => void }) {
  const { chat, conversationId, draft, setDraft, photos, setPhotos, photoError, loadError, picker, chips, open, send,
    submit, onKey, pickPhotos } = useChat(session, onSignOut);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [chat.messages]);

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

      <p className="notice">{AI_NOTICE}</p>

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
