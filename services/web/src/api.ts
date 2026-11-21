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
