// what both chats draw: the top of the chat, the footer to type in, and between the messages the progress lines while
// hivemind works, the receipt of money paid, the buttons under a reply and what went wrong

import { MAX_PHOTOS, PHOTO_TYPES, rupees, type Session } from "./api";
import { Mark } from "./Mark";
import type { Paid } from "./sse";
import { MAX_CHARS, QUICK, type useChat } from "./useChat";

type ChatParts = ReturnType<typeof useChat>;

export function ShopHeader({ session, c, onSignOut }: { session: Session; c: ChatParts; onSignOut: () => void }) {
  return (
    <>
      <header>
        <Mark />
        <h1>HiveMart support</h1>
      </header>
      <p className="who">
        <span>
          {session.name} <span className="id">({session.customer_id})</span>
        </span>
        <button type="button" className="link" onClick={() => void c.open(true)} disabled={c.chat.busy}>
          New chat
        </button>
        <button type="button" className="link" onClick={onSignOut}>
          Sign out
        </button>
      </p>
    </>
  );
}

export const PhotoTag = ({ photos }: { photos: number }) =>
  photos > 0 && <span className="tag">{photos === 1 ? "Photo attached" : `${photos} photos attached`}</span>;

export const LoadError = ({ c }: { c: ChatParts }) => (
  <p className="error" role="alert">
    {c.loadError}{" "}
    <button type="button" onClick={() => void c.open(false)}>
      Retry
    </button>
  </p>
);

export const Chips = ({ c }: { c: ChatParts }) => (
  <div className="chips">
    {c.chips.map((chip) => (
      <button key={chip.label} type="button" onClick={() => void c.send(chip.text, chip.intent)}>
        {chip.label}
      </button>
    ))}
  </div>
);

export function Composer({ c, hidden }: { c: ChatParts; hidden?: boolean }) {
  const waiting = c.chat.busy || !c.conversationId;
  return (
    <footer className="type" hidden={hidden}>
      <div className="quick">
        {QUICK.map((quick) => (
          <button key={quick.label} type="button" disabled={waiting} onClick={() => void c.send(quick.label, quick.intent)}>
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
          disabled={waiting || c.photos.length >= MAX_PHOTOS}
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
        <button type="submit" className="send" disabled={waiting || (!c.draft.trim() && !c.photos.length)}>
          Send
        </button>
      </form>
    </footer>
  );
}

export function Receipt({ paid }: { paid: Paid }) {
  return (
    <div className="paid">
      <strong>{rupees(paid.amount_paise)}</strong>
      {paid.cancelled ? `Order ${paid.order_id} is cancelled. ` : ""}
      {paid.to === "wallet" ? "In your HiveMart wallet." : "On its way back to how you paid."}
    </div>
  );
}

export const Working = ({ lines, reply }: { lines: string[]; reply?: string }) => (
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
