import type { FrameBatch, MatchDetail, MatchEvent, MatchSummary } from "./types";

interface ApiError {
  error?: {
    message?: string;
    action?: string;
  };
}

async function request<T>(url: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch {
    throw new Error("Cannot reach the local data service. Start it with `python -m app.server` and retry.");
  }
  const body = (await response.json()) as T & ApiError;
  if (!response.ok) {
    const message = body.error?.message ?? `Local data service returned HTTP ${response.status}.`;
    const action = body.error?.action;
    throw new Error(action ? `${message} ${action}` : message);
  }
  return body;
}

export async function fetchMatches(): Promise<MatchSummary[]> {
  const response = await request<{ matches: MatchSummary[] }>("/api/matches");
  return response.matches;
}

export function fetchMatch(matchId: string): Promise<MatchDetail> {
  return request<MatchDetail>(`/api/matches/${encodeURIComponent(matchId)}`);
}

export async function fetchEvents(matchId: string): Promise<MatchEvent[]> {
  const response = await request<{ events: MatchEvent[] }>(
    `/api/matches/${encodeURIComponent(matchId)}/events`,
  );
  return response.events;
}

export function fetchFrames(matchId: string, atMs: number, limit = 600, atIndex?: number): Promise<FrameBatch> {
  const query = new URLSearchParams({ atMs: String(atMs), limit: String(limit) });
  if (atIndex !== undefined) query.set("atIndex", String(atIndex));
  return request<FrameBatch>(`/api/matches/${encodeURIComponent(matchId)}/frames?${query}`);
}

export type ExportAvailability =
  | ({ available: true } & import("./exportCheck").ExportSummary)
  | { available: false; message: string; command: string | null };

/** Export summary for the "Export check" panel; a missing export is a normal state, not an error. */
export async function fetchExportSummary(matchId: string): Promise<ExportAvailability> {
  let response: Response;
  try {
    response = await fetch(`/api/matches/${encodeURIComponent(matchId)}/export`);
  } catch {
    return { available: false, message: "Cannot reach the local data service.", command: null };
  }
  const body = (await response.json()) as Record<string, unknown> & {
    error?: { code?: string; message?: string; command?: string };
  };
  if (!response.ok) {
    return {
      available: false,
      message: body.error?.message ?? `Export lookup failed (HTTP ${response.status}).`,
      command: body.error?.command ?? null,
    };
  }
  return body as unknown as ExportAvailability;
}

export async function fetchExportRows(
  matchId: string,
  slot: number,
  fromIndex: number,
  count: number,
): Promise<import("./exportCheck").ExportRow[]> {
  const query = new URLSearchParams({ slot: String(slot), fromIndex: String(fromIndex), count: String(count) });
  const response = await request<{ rows: import("./exportCheck").ExportRow[] }>(
    `/api/matches/${encodeURIComponent(matchId)}/export/frames?${query}`,
  );
  return response.rows;
}

export type ReidOverlayAvailability =
  | { available: true; data: import("./reidOverlay").ReidOverlayData }
  | { available: false; message: string; command: string | null };

/** Precomputed re-ID predictions for the overlay; a missing file is a normal state, not an error. */
export async function fetchReidOverlay(matchId: string): Promise<ReidOverlayAvailability> {
  let response: Response;
  try {
    response = await fetch(`/api/matches/${encodeURIComponent(matchId)}/reid`);
  } catch {
    return { available: false, message: "Cannot reach the local data service.", command: null };
  }
  const body = (await response.json()) as Record<string, unknown> & {
    error?: { message?: string; command?: string };
  };
  if (!response.ok) {
    return {
      available: false,
      message: body.error?.message ?? `Re-ID overlay lookup failed (HTTP ${response.status}).`,
      command: body.error?.command ?? null,
    };
  }
  return { available: true, data: body as unknown as import("./reidOverlay").ReidOverlayData };
}
