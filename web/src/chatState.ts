// what the chat screen shows, as a pure function of what happened; no network in here

import type { ChatEvent, Chip, Paid, ServerMessage } from "./sse";

export type Message = {
  key: string;
  role: "customer" | "assistant";
  text: string;
  chips: Chip[];
  writing: boolean; // an assistant reply that is still arriving
  status: string; // while it is still arriving: what is being looked at, in the service's fixed words
  lines: string[]; // every check that has started, in order: status is the last of them
  photos: number; // how many photos the customer sent with it
  clientMsgId: string | null; // a customer message's own id
  paid: Paid[];
  withAPerson: boolean;
};

export type ChatState = {
  messages: Message[];
  busy: boolean;
  error: string | null;
};

export type Action =
  | { type: "loaded"; messages: ServerMessage[] }
  | { type: "later"; messages: ServerMessage[] }
  | { type: "sent"; text: string; clientMsgId: string; photos?: number }
  | { type: "event"; event: ChatEvent }
  | { type: "failed"; detail: string };

export const emptyChat: ChatState = { messages: [], busy: false, error: null };

const fromServer = (m: ServerMessage): Message => ({
  key: `s${m.seq}`,
  role: m.role,
  text: m.text,
  chips: m.chips,
  writing: false,
  status: "",
  lines: [],
  photos: m.photo_ids?.length ?? 0,
  clientMsgId: m.client_msg_id ?? null,
  paid: m.paid ?? [],
  withAPerson: m.with_a_person ?? false,
});

const shell = { chips: [], writing: false, status: "", lines: [], photos: 0, paid: [], withAPerson: false };

function updateDraft(state: ChatState, change: (draft: Message) => Message): ChatState {
  const last = state.messages[state.messages.length - 1];
  if (!last || !last.writing) return state;
  return { ...state, messages: [...state.messages.slice(0, -1), change(last)] };
}

const withoutDraft = (messages: Message[]) => messages.filter((m) => !m.writing);

// a stored message's place in the chat; 0 for one shown before it was stored
const seqOf = (m: Message) => (m.key.startsWith("s") ? Number(m.key.slice(1)) : 0);

export function chatReducer(state: ChatState, action: Action): ChatState {
  switch (action.type) {
    case "loaded":
      return { messages: action.messages.map(fromServer), busy: false, error: null };
    case "later": {
      // the chat as stored, looked at again while idle: hivemind may have written since (a person's decision, a
      // refund settled). a look that started before the last reply arrived is older than what is shown: kept out
      if (state.busy) return state;
      const shown = Math.max(0, ...state.messages.map(seqOf));
      const newest = Math.max(0, ...action.messages.map((m) => m.seq));
      return newest > shown ? { ...state, messages: action.messages.map(fromServer) } : state;
    }
    case "sent":
      return {
        busy: true,
        error: null,
        messages: [
          ...state.messages,
          {
            ...shell,
            key: `c${action.clientMsgId}`,
            role: "customer",
            text: action.text,
            photos: action.photos ?? 0,
            clientMsgId: action.clientMsgId,
          },
          { ...shell, key: `a${action.clientMsgId}`, role: "assistant", text: "", writing: true, clientMsgId: null },
        ],
      };
    case "event": {
      const event = action.event;
      // the latest check to start is what the customer sees; a finish changes nothing on its own
      if (event.type === "progress")
        return event.state === "started"
          ? updateDraft(state, (d) => ({
              ...d,
              status: event.text,
              lines: d.lines.includes(event.text) ? d.lines : [...d.lines, event.text],
            }))
          : state;
      if (event.type === "token") return updateDraft(state, (d) => ({ ...d, text: d.text + event.text }));
      if (event.type === "replace") return updateDraft(state, (d) => ({ ...d, text: event.text }));
      if (event.type === "done") {
        // the stored reply is the last word on what was said; the lines it was found by stay with it
        const kept = withoutDraft(state.messages), draft = state.messages[state.messages.length - 1];
        const lines = draft?.writing ? draft.lines : [];
        return { messages: [...kept, { ...fromServer(event.message), lines }], busy: false, error: null };
      }
      return { messages: withoutDraft(state.messages), busy: false, error: event.detail };
    }
    case "failed":
      return { messages: withoutDraft(state.messages), busy: false, error: action.detail };
  }
}
