/**
 * Re-ID overlay: the predicted real ID of each player in view, precomputed by
 * `python -m app.reid overlay` (exports/<match>/reid_overlay.json) and served
 * read-only by `/api/matches/<id>/reid`. Pure logic only; drawing is in main.ts.
 */

export interface ReidStay {
  playerId: number; // display ID during this stay in view
  slot: number;
  team: string;
  start: number; // first and last frame index in view (inclusive)
  end: number;
  truth: number; // true real ID (to mark the prediction ✓ / ✗)
  given: boolean; // known for free (kick-off, a starter's first entry)
  steps: [number, number][]; // [fromFrame, label]; label -1 = not decided yet
}

export interface ReidOverlayData {
  version: number;
  matchId: string;
  method: string;
  mode: string;
  option: string;
  trainMatches: number[];
  generatedAt: string;
  summary: {
    reEntries: number;
    top1Pct: number;
    top3Pct: number;
    idf1Pct: number;
    frameAccuracyPct: number;
    idSwitches: number;
    anchorRelabels: number;
  };
  stays: ReidStay[];
}

export interface ReidLabel {
  label: number; // predicted real ID, -1 if not decided yet
  truth: number;
  given: boolean;
  correct: boolean;
}

/** Label of the last step at or before ``frameIndex`` (-1 before the first step). */
export function labelAt(steps: [number, number][], frameIndex: number): number {
  let lo = 0;
  let hi = steps.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (steps[mid][0] <= frameIndex) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found < 0 ? -1 : steps[found][1];
}

export class ReidIndex {
  private readonly byPlayer = new Map<number, ReidStay[]>();

  constructor(readonly data: ReidOverlayData) {
    for (const stay of data.stays) {
      const list = this.byPlayer.get(stay.playerId) ?? [];
      list.push(stay);
      this.byPlayer.set(stay.playerId, list);
    }
    for (const list of this.byPlayer.values()) list.sort((a, b) => a.start - b.start);
  }

  /** The prediction for display ID ``playerId`` at ``frameIndex``; null when he is not in view then. */
  lookup(playerId: number, frameIndex: number): ReidLabel | null {
    const stays = this.byPlayer.get(playerId);
    if (!stays) return null;
    const stay = stays.find((item) => item.start <= frameIndex && frameIndex <= item.end);
    if (!stay) return null;
    const label = labelAt(stay.steps, frameIndex);
    return { label, truth: stay.truth, given: stay.given, correct: label >= 0 && label === stay.truth };
  }
}

/** Badge parts: "37 → #8" and the mark ("✓", "✗", or "?" while undecided). */
export function badgeParts(playerId: number, hit: ReidLabel): { text: string; mark: string; state: "ok" | "bad" | "unknown" } {
  if (hit.label < 0) return { text: `${playerId} → #?`, mark: "?", state: "unknown" };
  return { text: `${playerId} → #${hit.label}`, mark: hit.correct ? "✓" : "✗", state: hit.correct ? "ok" : "bad" };
}

/** Counts over the players in view at one frame: how many predictions match the true real ID. */
export function tally(hits: (ReidLabel | null)[]): { inView: number; correct: number; given: number } {
  let inView = 0;
  let correct = 0;
  let given = 0;
  for (const hit of hits) {
    if (!hit) continue;
    inView += 1;
    if (hit.correct) correct += 1;
    if (hit.given) given += 1;
  }
  return { inView, correct, given };
}
