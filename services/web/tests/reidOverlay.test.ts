import { describe, expect, it } from "vitest";
import { badgeParts, labelAt, ReidIndex, tally, type ReidOverlayData } from "../src/reidOverlay";

function data(stays: ReidOverlayData["stays"]): ReidOverlayData {
  return {
    version: 1, matchId: "1", method: "Hybrid (XGBoost + Kalman)", mode: "chained", option: "anchor",
    trainMatches: [2, 3], generatedAt: "", stays,
    summary: { reEntries: 0, top1Pct: 0, top3Pct: 0, idf1Pct: 0, frameAccuracyPct: 0, idSwitches: 0, anchorRelabels: 0 },
  };
}

describe("re-ID overlay", () => {
  it("reads the label in force at each frame", () => {
    const steps: [number, number][] = [[10, -1], [25, 8], [60, 5]];
    expect(labelAt(steps, 9)).toBe(-1);
    expect(labelAt(steps, 10)).toBe(-1);
    expect(labelAt(steps, 24)).toBe(-1);
    expect(labelAt(steps, 25)).toBe(8);
    expect(labelAt(steps, 59)).toBe(8);
    expect(labelAt(steps, 999)).toBe(5);
  });

  it("finds the stay of a display ID and marks the answer against the true ID", () => {
    const index = new ReidIndex(data([
      { playerId: 37, slot: 4, team: "home", start: 100, end: 200, truth: 8, given: false, steps: [[100, 3], [150, 8]] },
      { playerId: 37, slot: 4, team: "home", start: 210, end: 220, truth: 8, given: false, steps: [[100, 3], [150, 8]] },
      { playerId: 5, slot: 2, team: "away", start: 0, end: 50, truth: 5, given: true, steps: [[0, 5]] },
    ]));
    expect(index.lookup(37, 99)).toBeNull(); // not in view
    expect(index.lookup(37, 205)).toBeNull(); // gap between the two pieces
    expect(index.lookup(37, 120)).toEqual({ label: 3, truth: 8, given: false, correct: false });
    expect(index.lookup(37, 215)).toEqual({ label: 8, truth: 8, given: false, correct: true });
    expect(index.lookup(5, 10)?.given).toBe(true);
    expect(index.lookup(99, 10)).toBeNull();
  });

  it("formats the badge as display ID → predicted real ID with a mark", () => {
    expect(badgeParts(37, { label: 8, truth: 8, given: false, correct: true })).toEqual({ text: "37 → #8", mark: "✓", state: "ok" });
    expect(badgeParts(37, { label: 3, truth: 8, given: false, correct: false })).toEqual({ text: "37 → #3", mark: "✗", state: "bad" });
    expect(badgeParts(37, { label: -1, truth: 8, given: false, correct: false }).state).toBe("unknown");
  });

  it("counts correct predictions among players in view", () => {
    const ok = { label: 1, truth: 1, given: false, correct: true };
    const bad = { label: 2, truth: 1, given: false, correct: false };
    expect(tally([ok, bad, null, { ...ok, given: true }])).toEqual({ inView: 3, correct: 2, given: 1 });
  });
});
