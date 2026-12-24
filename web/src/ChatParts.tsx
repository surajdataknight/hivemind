// what both chats draw between the messages: the progress lines while hivemind works, and the receipt of money paid

import type { Paid } from "./sse";

export const rupees = (paise: number) => "₹" + (paise % 100 ? (paise / 100).toFixed(2) : String(paise / 100));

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
