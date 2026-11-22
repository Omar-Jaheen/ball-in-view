import { describe, expect, it } from "vitest";
import {
  appSide,
  cameraBallAt,
  CheckTally,
  compare,
  nearestSourceIndex,
  recordInitials,
  type ExportRow,
  type InitialEntry,
} from "../src/exportCheck";
import type { TrackingFrame } from "../src/types";

const pitch = { length: 105, width: 68 };

function frame(frameIndex: number, timeMs: number, ball: { x: number; y: number } | null, position: { x: number; y: number } | null): TrackingFrame {
  return {
    frameIndex,
    timeMs,
    frameNum: frameIndex,
    period: 1,
    periodElapsedTime: 0,
    periodGameClockTime: 0,
    homePlayers: [{ jersey: "9", name: "Nine", position, visibility: "VISIBLE", playerId: 1, cameraEntryTimeMs: null }],
    awayPlayers: [],
    ball,
    ballDirection: null,
  };
}

function row(partial: Partial<ExportRow>): ExportRow {
  return {
    frameIndex: 0,
    timeMs: 0,
    onPitch: true,
    x: -2,
    y: 3,
    inSyntheticCam: 1,
    inSyntheticCamLabel: "IN",
    posSource: "smoothed",
    appPlayerId: 1,
    ...partial,
  };
}

describe("export check helpers", () => {
  it("uses the nearest real source frame to an interpolated time", () => {
    const frames = [frame(0, 0, null, null), frame(1, 33, null, null)];
    expect(nearestSourceIndex(frames, 0, 10)).toBe(0);
    expect(nearestSourceIndex(frames, 0, 20)).toBe(1);
    expect(nearestSourceIndex(frames, 1, 40)).toBe(1);
  });

  it("holds the last tracked ball during a gap and knows when it cannot tell", () => {
    const frames = [frame(10, 0, { x: 0, y: 0 }, null), frame(11, 33, null, null)];
    expect(cameraBallAt(frames, 1)).toEqual({ ball: { x: 0, y: 0 }, known: true, held: true });
    expect(cameraBallAt([frame(11, 33, null, null)], 0).known).toBe(false);
    expect(cameraBallAt([frame(0, 0, null, null)], 0).known).toBe(true); // stream start: genuinely unknown
  });

  it("classifies with the app geometry and compares with the file", () => {
    const frames = [frame(0, 0, { x: 0, y: 0 }, { x: -2, y: 3 })];
    const app = appSide(frames, 0, "home", "9", pitch);
    expect(app.cam).toBe(1);
    expect(compare(row({}), app)).toEqual({ positionOk: true, camOk: true });
    expect(compare(row({ x: -1.98 }), app).positionOk).toBe(false); // 2 cm off
    expect(compare(row({ x: -2.005 }), app).positionOk).toBe(true); // within 1 cm
    expect(compare(row({ inSyntheticCam: 0, inSyntheticCamLabel: "OUT" }), app).camOk).toBe(false);
  });

  it("treats missing positions and absent players explicitly", () => {
    const missing = appSide([frame(0, 0, { x: 0, y: 0 }, null)], 0, "home", "9", pitch);
    expect(missing.cam).toBe(-1);
    expect(compare(row({ x: null, y: null, inSyntheticCam: null, inSyntheticCamLabel: "UNKNOWN" }), missing)).toEqual({ positionOk: true, camOk: true });
    const absent = appSide([frame(0, 0, { x: 0, y: 0 }, null)], 0, "away", "4", pitch);
    expect(compare(row({ onPitch: false }), absent)).toEqual({ positionOk: null, camOk: null });
    expect(compare(row({}), absent)).toEqual({ positionOk: false, camOk: false });
  });

  it("does not score in/out after a seek into a ball gap", () => {
    const app = appSide([frame(50, 0, null, { x: -2, y: 3 })], 0, "home", "9", pitch);
    expect(compare(row({ frameIndex: 50 }), app).camOk).toBeNull();
  });

  it("counts each source frame once", () => {
    const tally = new CheckTally();
    tally.record(5, { positionOk: true, camOk: true });
    tally.record(5, { positionOk: true, camOk: true });
    tally.record(6, { positionOk: true, camOk: false });
    tally.record(7, { positionOk: null, camOk: null });
    expect([tally.checked, tally.mismatches, tally.mismatchFrames]).toEqual([2, 1, [6]]);
  });

  it("records the app's initial IDs only while frames arrive contiguously from frame 0", () => {
    const initials = new Map<string, InitialEntry>();
    let to = recordInitials(initials, [frame(0, 0, null, { x: 1, y: 2 }), frame(1, 33, null, { x: 5, y: 5 })], null);
    expect(to).toBe(1);
    expect(initials.get("home:9")).toEqual({ appPlayerId: 1, frameIndex: 0, position: { x: 1, y: 2 } });
    to = recordInitials(initials, [frame(5, 200, null, null)], to); // gap (seek) stops recording
    expect(to).toBeNull();
    expect(recordInitials(new Map(), [frame(3, 0, null, null)], null)).toBeNull(); // not from the start
  });
});
