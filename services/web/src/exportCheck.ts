// Pure helpers for the "Export check" panel. Exported values always come from
// the export files (via the API); only the APP side is computed here, with the
// app's own geometry, from the app's own un-interpolated source frames.
import {
  cameraDirectionToBall,
  cameraTriangleForBall,
  pointInTriangle,
  type PitchDimensions,
} from "./geometry";
import type { Point, TrackingFrame, TrackingPlayer } from "./types";

export const POSITION_TOLERANCE_M = 0.01;

export interface ExportSlot {
  slot: number;
  team: "home" | "away";
  teamName: string;
  jersey: string;
  name: string;
  starter: boolean;
  rows: number | null;
  cameraReentries: number | null;
  initialAppPlayerId: number | null;
  initialFrameIndex: number | null;
  initialX: number | null;
  initialY: number | null;
}

export interface ExportSummary {
  matchId: string;
  available: true;
  firstFrameIndex: number | null;
  lastFrameIndex: number | null;
  frameCount: number;
  createdUtc: string | null;
  range: { period: number | null; start_ms: number | null; end_ms: number | null } | null;
  slots: ExportSlot[];
}

export interface ExportRow {
  frameIndex: number;
  timeMs: number;
  onPitch: boolean;
  x: number | null;
  y: number | null;
  inSyntheticCam: 0 | 1 | null;
  inSyntheticCamLabel: "IN" | "OUT" | "UNKNOWN";
  posSource: string | null;
  appPlayerId: number | null;
}

/** 1 = inside, 0 = outside, -1 = unknown (no ball yet / no position). */
export type CamState = 1 | 0 | -1;

export interface AppSide {
  player: TrackingPlayer | null;
  cam: CamState;
  /** False when the app's buffer cannot tell which ball the camera holds. */
  ballKnown: boolean;
  held: boolean;
}

export interface Comparison {
  /** null = nothing to compare (player absent in both, or app state unknowable). */
  positionOk: boolean | null;
  camOk: boolean | null;
}

/** The source frame nearest to the displayed (possibly interpolated) playback time. */
export function nearestSourceIndex(frames: TrackingFrame[], index: number, timeMs: number): number {
  if (!frames.length) return -1;
  const current = Math.max(0, Math.min(index, frames.length - 1));
  const next = frames[current + 1];
  if (!next) return current;
  return Math.abs(next.timeMs - timeMs) < Math.abs(timeMs - frames[current].timeMs) ? current + 1 : current;
}

/**
 * Ball the app's camera aims at for a source frame: the frame's ball, or the
 * last tracked ball before it (held camera). If the buffer does not reach back
 * far enough to know, ``known`` is false.
 */
export function cameraBallAt(frames: TrackingFrame[], index: number): { ball: Point | null; known: boolean; held: boolean } {
  for (let cursor = index; cursor >= 0; cursor -= 1) {
    const ball = frames[cursor].ball;
    if (ball) return { ball, known: true, held: cursor !== index };
  }
  // No ball anywhere back to the buffer start: unknown unless the buffer starts at the stream start.
  return { ball: null, known: frames[0]?.frameIndex === 0, held: false };
}

export function findPlayer(frame: TrackingFrame, team: "home" | "away", jersey: string): TrackingPlayer | null {
  const players = team === "home" ? frame.homePlayers : frame.awayPlayers;
  return players.find((player) => player.jersey === jersey) ?? null; // first copy, as in the export npz
}

export function appSide(
  frames: TrackingFrame[],
  index: number,
  team: "home" | "away",
  jersey: string,
  pitch: PitchDimensions,
): AppSide {
  const frame = frames[index];
  const player = findPlayer(frame, team, jersey);
  const { ball, known, held } = cameraBallAt(frames, index);
  if (!player?.position || !ball) return { player, cam: -1, ballKnown: known, held };
  const direction = cameraDirectionToBall(ball, pitch);
  const triangle = direction ? cameraTriangleForBall(ball, direction, pitch) : null;
  if (!triangle) return { player, cam: -1, ballKnown: known, held };
  return { player, cam: pointInTriangle(player.position, triangle) ? 1 : 0, ballKnown: true, held };
}

export function compare(row: ExportRow | null, app: AppSide): Comparison {
  const exportOnPitch = Boolean(row?.onPitch);
  if (!exportOnPitch && !app.player) return { positionOk: null, camOk: null };
  if (!exportOnPitch || !app.player || !row) return { positionOk: false, camOk: false };

  const appPos = app.player.position;
  let positionOk: boolean;
  if (!appPos || row.x === null || row.y === null) {
    positionOk = !appPos && row.x === null && row.y === null;
  } else {
    positionOk =
      Math.abs(appPos.x - row.x) <= POSITION_TOLERANCE_M && Math.abs(appPos.y - row.y) <= POSITION_TOLERANCE_M;
  }

  const exportCam: CamState = row.inSyntheticCam === null ? -1 : row.inSyntheticCam;
  // When the app buffer cannot know the held ball (after a seek into a ball gap), don't score in/out.
  const camOk = app.cam === -1 && !app.ballKnown ? null : app.cam === exportCam;
  return { positionOk, camOk };
}

export function camLabel(state: CamState): "IN" | "OUT" | "UNKNOWN" {
  return state === 1 ? "IN" : state === 0 ? "OUT" : "UNKNOWN";
}

/** Running "frames checked / mismatches" tally, counting each source frame once. */
export class CheckTally {
  private seen = new Map<number, boolean>();
  checked = 0;
  mismatches = 0;
  mismatchFrames: number[] = [];

  record(frameIndex: number, result: Comparison): void {
    if (result.positionOk === null && result.camOk === null) return;
    if (this.seen.has(frameIndex)) return;
    const ok = result.positionOk !== false && result.camOk !== false;
    this.seen.set(frameIndex, ok);
    this.checked += 1;
    if (!ok) {
      this.mismatches += 1;
      this.mismatchFrames.push(frameIndex);
    }
  }

  reset(): void {
    this.seen.clear();
    this.checked = 0;
    this.mismatches = 0;
    this.mismatchFrames = [];
  }
}

export interface InitialEntry {
  appPlayerId: number;
  frameIndex: number;
  position: Point | null;
}

/**
 * The app's initial ID and position per player (first appearance in the match), recorded from
 * the app's own frames while they arrive contiguously from frame 0. Returns the new contiguous end.
 */
export function recordInitials(
  initials: Map<string, InitialEntry>,
  batch: TrackingFrame[],
  contiguousTo: number | null,
): number | null {
  let last = contiguousTo;
  for (const frame of batch) {
    const expected = last === null ? 0 : last + 1;
    if (frame.frameIndex !== expected) {
      if (last !== null && frame.frameIndex <= last) continue; // already seen
      return null; // gap: stop recording, the app has not seen everything from the start
    }
    for (const [side, players] of [["home", frame.homePlayers], ["away", frame.awayPlayers]] as const) {
      for (const player of players) {
        const key = `${side}:${player.jersey}`;
        if (!initials.has(key))
          initials.set(key, { appPlayerId: player.playerId, frameIndex: frame.frameIndex, position: player.position });
      }
    }
    last = frame.frameIndex;
  }
  return last;
}
