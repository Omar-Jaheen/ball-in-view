export interface PlaybackState {
  playing: boolean;
  speed: number;
  timeMs: number;
}

export function createPlaybackState(timeMs = 0): PlaybackState {
  return { playing: false, speed: 1, timeMs };
}

export function togglePlayback(state: PlaybackState): PlaybackState {
  return { ...state, playing: !state.playing };
}

export function seekPlayback(state: PlaybackState, targetMs: number, startMs: number, endMs: number): PlaybackState {
  const lower = Math.min(startMs, endMs);
  const upper = Math.max(startMs, endMs);
  return { ...state, timeMs: Math.max(lower, Math.min(upper, targetMs)) };
}

export function setPlaybackSpeed(state: PlaybackState, speed: number): PlaybackState {
  if (!Number.isFinite(speed) || speed <= 0) return state;
  return { ...state, speed };
}

export function frameDelayMs(currentMs: number, nextMs: number, speed: number): number {
  if (!Number.isFinite(currentMs) || !Number.isFinite(nextMs) || !Number.isFinite(speed) || speed <= 0) {
    return 33;
  }
  return Math.max(0, (nextMs - currentMs) / speed);
}
