// the live map's stories for one chat, from the agents service. they show the risk check, so the panel key opens them.

import { ApiError } from "../api";
import type { Story } from "./types";

export const PANEL_KEY = "hivemind.panelKey"; // the same key, kept in this tab, as the scenario panel's

export async function loadStories(key: string, conversationId: string): Promise<Story[]> {
  const response = await fetch(`/api/v1/panel/live/${conversationId}`, { headers: { Authorization: `Bearer ${key}` } });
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
  return ((await response.json()) as { stories: Story[] }).stories;
}
