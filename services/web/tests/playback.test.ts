import { describe, expect, it } from "vitest";
import {
  createPlaybackState,
  frameDelayMs,
  seekPlayback,
  setPlaybackSpeed,
  togglePlayback,
} from "../src/playback";

describe("playback state", () => {
  it("toggles play and pause without changing the playhead", () => {
    const initial = createPlaybackState(1200);
    const playing = togglePlayback(initial);
    expect(playing).toEqual({ playing: true, speed: 1, timeMs: 1200 });
    expect(togglePlayback(playing).playing).toBe(false);
  });

  it("clamps seeks to actual timeline bounds", () => {
    const initial = createPlaybackState(0);
    expect(seekPlayback(initial, -10, 100, 900).timeMs).toBe(100);
    expect(seekPlayback(initial, 1200, 100, 900).timeMs).toBe(900);
    expect(seekPlayback(initial, 400, 100, 900).timeMs).toBe(400);
  });

  it("applies playback speed to data timestamps and ignores invalid speeds", () => {
    const initial = createPlaybackState();
    const faster = setPlaybackSpeed(initial, 2);
    expect(frameDelayMs(1000, 1033, faster.speed)).toBeCloseTo(16.5);
    expect(setPlaybackSpeed(faster, 0)).toEqual(faster);
  });
});
