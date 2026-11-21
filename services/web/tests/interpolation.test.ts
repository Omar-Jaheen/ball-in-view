import { describe, expect, it } from "vitest";
import { interpolateTrackingFrame, smoothDirection } from "../src/interpolation";
import type { TrackingFrame } from "../src/types";

function frame(overrides: Partial<TrackingFrame>): TrackingFrame {
  return {
    frameIndex: 0,
    timeMs: 100,
    frameNum: 1,
    period: 1,
    periodElapsedTime: 0.1,
    periodGameClockTime: 0.1,
    homePlayers: [{
      jersey: "10",
      name: "Player",
      position: { x: 0, y: 0 },
      visibility: "VISIBLE",
      playerId: 1,
      cameraEntryTimeMs: 100,
    }],
    awayPlayers: [],
    ball: { x: 0, y: 0 },
    ballDirection: { x: 1, y: 0 },
    ...overrides,
  };
}

describe("tracking frame interpolation", () => {
  it("smoothly interpolates ball and player positions at the requested time", () => {
    const first = frame({});
    const next = frame({
      frameIndex: 1,
      timeMs: 200,
      frameNum: 2,
      periodGameClockTime: 0.2,
      homePlayers: [{
        jersey: "10",
        name: "Player",
        position: { x: 10, y: 4 },
        visibility: "VISIBLE",
        playerId: 1,
        cameraEntryTimeMs: 100,
      }],
      ball: { x: 20, y: 8 },
      ballDirection: { x: 0, y: 1 },
    });

    const result = interpolateTrackingFrame(first, next, 150);

    expect(result.ball).toEqual({ x: 10, y: 4 });
    expect(result.homePlayers[0].position).toEqual({ x: 5, y: 2 });
    expect(result.periodGameClockTime).toBeCloseTo(0.15);
    expect(result.ballDirection?.x).toBeCloseTo(Math.SQRT1_2);
    expect(result.ballDirection?.y).toBeCloseTo(Math.SQRT1_2);
  });

  it("keeps the last actual position through source gaps instead of inventing one", () => {
    const first = frame({});
    const next = frame({ timeMs: 200, ball: null });
    expect(interpolateTrackingFrame(first, next, 150).ball).toEqual({ x: 0, y: 0 });
  });

  it("does not interpolate across periods or duplicate timestamps", () => {
    const first = frame({});
    const next = frame({ timeMs: 100, period: 2, ball: { x: 8, y: 8 } });
    const result = interpolateTrackingFrame(first, next, 150);
    expect(result.ball).toEqual({ x: 0, y: 0 });
    expect(result.periodGameClockTime).toBe(0.1);
  });
});

describe("triangle direction smoothing", () => {
  it("blends a noisy heading gradually rather than snapping", () => {
    const result = smoothDirection({ x: 1, y: 0 }, { x: 0, y: 1 }, 0.25);
    expect(result.x).toBeCloseTo(Math.cos(Math.PI / 8));
    expect(result.y).toBeCloseTo(Math.sin(Math.PI / 8));
  });

  it("takes the short rotation path across the angle boundary", () => {
    const beforeBoundary = { x: Math.cos(Math.PI - 0.1), y: Math.sin(Math.PI - 0.1) };
    const afterBoundary = { x: Math.cos(-Math.PI + 0.1), y: Math.sin(-Math.PI + 0.1) };
    const result = smoothDirection(beforeBoundary, afterBoundary, 0.5);
    expect(result.x).toBeCloseTo(-1);
    expect(result.y).toBeCloseTo(0);
  });
});
