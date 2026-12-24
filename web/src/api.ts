// the two services the screen talks to: the business's fake sign-in (/shop) and the hivemind chat service (/api)

import { readEvents, type ChatEvent, type Intent, type ServerMessage } from "./sse";

export type SignInOption = { customer_id: string; name: string; hints: string[] };
export type Session = { session_token: string; customer_id: string; name: string; expires_at: string };
export type Conversation = { conversation_id: string; messages: ServerMessage[] };

export class ApiError extends Error {
  constructor(
    public status: number,
    detail: string,
  ) {
    super(detail);
  }
}

export async function json<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // the body was not json; the status line is all there is
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const bearer = (token: string) => ({ Authorization: `Bearer ${token}` });

// a sign-in lives in this browser tab only, so a reload keeps it and closing the tab signs out
export function savedSession<T extends { expires_at: string }>(key: string): T | null {
  try {
    const raw = sessionStorage.getItem(key);
    const session = raw ? (JSON.parse(raw) as T) : null;
    return session && new Date(session.expires_at) > new Date() ? session : null;
  } catch {
    return null;
  }
}

// money in paise, shown as rupees: 14900 -> ₹149, 1250 -> ₹12.50
export const rupees = (paise: number) => "₹" + (paise % 100 ? (paise / 100).toFixed(2) : String(paise / 100));

// what the chat says when a message could not be sent; a refusal over the service's limits (429) has its own words
export function sendProblem(problem: unknown): string {
  if (problem instanceof ApiError && problem.status === 409)
    return "Still working on your last message. Try again in a moment.";
  if (problem instanceof ApiError && problem.status === 429) return problem.message;
  return "Couldn't send that. Try again.";
}

export async function signInOptions(): Promise<SignInOption[]> {
  const body = await json<{ customers: SignInOption[] }>(await fetch("/shop/v1/identity/sign-in-options"));
  return body.customers;
}

export async function signIn(customerId: string): Promise<Session> {
  const response = await fetch("/shop/v1/identity/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ customer_id: customerId }),
  });
  return json<Session>(response);
}

export async function startConversation(token: string): Promise<Conversation> {
  return json<Conversation>(await fetch("/api/v1/conversations", { method: "POST", headers: bearer(token) }));
}

export async function loadConversation(token: string, conversationId: string): Promise<Conversation> {
  return json<Conversation>(await fetch(`/api/v1/conversations/${conversationId}`, { headers: bearer(token) }));
}

// the photos the business takes: a jpeg or png of at most 2 mb (the chat service's limit before base64)
export const PHOTO_TYPES = ["image/jpeg", "image/png"];
export const MAX_PHOTO_BYTES = 2_000_000;
export const MAX_PHOTOS = 3;

// why a picked file cannot be sent, in the customer's words; null when it can
export function photoProblem(file: { type: string; size: number }): string | null {
  if (!PHOTO_TYPES.includes(file.type)) return "Only JPEG or PNG photos can be sent.";
  if (file.size > MAX_PHOTO_BYTES) return "That photo is too large. Please send one under 2 MB.";
  return null;
}

export function toBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

// a photo goes up first; its id goes with the message it belongs to
export async function uploadPhoto(token: string, conversationId: string, file: File): Promise<string> {
  const response = await fetch(`/api/v1/conversations/${conversationId}/photos`, {
    method: "POST",
    headers: { ...bearer(token), "Content-Type": "application/json" },
    body: JSON.stringify({
      content_type: file.type,
      data_base64: toBase64(new Uint8Array(await file.arrayBuffer())),
    }),
  });
  return (await json<{ photo_id: string }>(response)).photo_id;
}

export async function sendMessage(
  token: string,
  conversationId: string,
  message: { text: string; clientMsgId: string; intent?: Intent; photoIds?: string[] },
  onEvent: (event: ChatEvent) => void,
): Promise<void> {
  const response = await fetch(`/api/v1/conversations/${conversationId}/messages`, {
    method: "POST",
    headers: { ...bearer(token), "Content-Type": "application/json" },
    body: JSON.stringify({
      text: message.text,
      client_msg_id: message.clientMsgId,
      intent: message.intent ?? null,
      photo_ids: message.photoIds ?? [],
    }),
  });
  if (!response.ok || !response.body) {
    await json(response);
    throw new ApiError(response.status, "no reply stream");
  }
  let finished = false;
  await readEvents(response.body, (event) => {
    if (event.type === "done" || event.type === "error") finished = true;
    onEvent(event);
  });
  if (!finished) throw new ApiError(0, "the reply stopped before it was complete");
}
