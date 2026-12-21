// three saved runs for "watch an example": real runs of hivemind on the made-up test records, with a scripted model in
// place of the cloud models, saved once through the chat and the map's own routes. they play with no model call, no
// sign-in and nothing stored. each run's time and model calls are left out: a scripted model answered, so neither says
// anything about a real run.

import type { Paid } from "../sse";
import saved from "./examples.json";
import type { Story } from "./types";

export type ExampleLine = { text: string; step: number }; // step: where the check that sends it starts, from 0
export type ExampleReply = { role: "assistant"; text: string; paid: Paid[]; with_a_person: boolean; lines?: ExampleLine[] };
export type ExampleMessage = { role: "customer"; text: string; id: string } | ExampleReply;
export type Example = { name: string; label: string; customer: string; messages: ExampleMessage[]; story: Story };

const LABELS: Record<string, string> = {
  refund: "Two items didn't come",
  person: "A claim a person decides",
  where: "Where is my order?",
};

export const EXAMPLES: Example[] = (saved as unknown as Omit<Example, "label">[]).map((e) => ({
  ...e,
  label: LABELS[e.name] ?? e.name,
}));

export type ExampleChat = {
  said: ExampleMessage[]; // the chat up to the customer's message
  working: boolean; // no reply yet: the progress lines show
  lines: string[];
  replies: ExampleReply[];
  waiting: boolean; // the last reply says a person in customer care will decide
};

/** what the example's chat shows while the map is on `step` (as stepAt counts) with `answered` replies landed */
export function exampleChat(e: Example, step: number, answered: number): ExampleChat {
  const asked = e.messages.findIndex((m) => m.role === "customer");
  const all = e.messages.slice(asked + 1).filter((m): m is ExampleReply => m.role === "assistant");
  const replies = all.slice(0, answered);
  return {
    said: e.messages.slice(0, asked + 1),
    working: answered === 0,
    lines: answered ? [] : (all[0]?.lines ?? []).filter((l) => l.step < step).map((l) => l.text),
    replies,
    waiting: replies.length > 0 && replies[replies.length - 1].with_a_person,
  };
}
