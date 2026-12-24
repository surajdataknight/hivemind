import { useEffect, useRef } from "react";
import type { Session } from "./api";
import { Chips, Composer, LoadError, PhotoTag, Receipt, ShopHeader, Working } from "./ChatParts";
import { AI_NOTICE, useChat } from "./useChat";

// the customer chat by itself, for a window with no room for the map (or a browser that cannot draw it)
export function Chat({ session, onSignOut }: { session: Session; onSignOut: () => void }) {
  const c = useChat(session, onSignOut);
  const { chat } = c;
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
        <ShopHeader session={session} c={c} onSignOut={onSignOut} />
        <p className="notice">{AI_NOTICE}</p>

        <div className="feed" ref={feed} aria-live="polite">
          {c.loadError && <LoadError c={c} />}
          {chat.messages.map((message) => {
            if (message.writing && !message.text) return <Working key={message.key} lines={message.lines} />;
            return [
              <div key={message.key} className={`b ${message.role === "customer" ? "c" : "a"}`}>
                {message.text}
                <PhotoTag photos={message.photos} />
              </div>,
              ...message.paid.map((p) => <Receipt key={`${message.key}-${p.order_id}-${p.amount_paise}`} paid={p} />),
            ];
          })}
          {withAPerson && <div className="now">Waiting for a person in customer care</div>}
          {c.chips.length > 0 && <Chips c={c} />}
          {chat.error && (
            <p className="error" role="alert">
              {chat.error}
            </p>
          )}
        </div>

        <Composer c={c} />
      </section>
    </main>
  );
}
