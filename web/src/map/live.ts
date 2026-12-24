// the live map's stories for one chat, from the agents service. they show the risk check, so the panel key opens them.

import { bearer, json } from "../api";
import type { Story } from "./types";

export const PANEL_KEY = "hivemind.panelKey"; // the same key, kept in this tab, as the scenario panel's

export function savedKey(): string {
  try {
    return sessionStorage.getItem(PANEL_KEY) ?? "";
  } catch {
    return "";
  }
}

export async function loadStories(key: string, conversationId: string): Promise<Story[]> {
  const response = await fetch(`/api/v1/panel/live/${conversationId}`, { headers: bearer(key) });
  return (await json<{ stories: Story[] }>(response)).stories;
}
