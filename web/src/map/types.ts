// what the agents service sends for the live map (GET /v1/panel/live/{conversation_id}, behind the panel key)

export type Line = { text: string; strong: boolean; big: boolean };

export type Step = {
  id: string; // stable: steps are only ever added at the end
  at: string[]; // the cells at work; empty while a person decides
  state: "running" | "done" | "failed";
  title: string;
  why: string;
  detail: string;
  by: string; // who or what decided: the rules, the customer's words, an ai, the findings, a person
  asks: [string, string][]; // cell, the question it answers
  unused: [string, string][]; // a cell or words, why it was not used
  saved: string; // the reason as the case keeps it
  head: string;
  board: Line[];
  also: string[]; // cells that light beside it: the progress reporter while checks run
  ai: string[]; // cells where a cloud model was really asked
  person: boolean;
  pays: boolean;
  answers: boolean; // the reply lands in the chat with this step
  ms: number | null;
};

export type Story = {
  message_id: string; // the customer message's client id
  running: boolean;
  waits: "person" | "customer" | null;
  took_ms: number | null; // from the message to its reply
  asked: number; // calls to a cloud model
  steps: Step[];
};
