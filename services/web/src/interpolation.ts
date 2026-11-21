import type { Point, TrackingFrame, TrackingPlayer } from "./types";

function interpolatePoint(start: Point, end: Point, progress: number): Point {
  return {
    x: start.x + (end.x - start.x) * progress,
    y: start.y + (end.y - start.y) * progress,
  };
}

function interpolatePlayers(current: TrackingPlayer[], next: TrackingPlayer[], progress: number): TrackingPlayer[] {
  const nextByJersey = new Map(next.map((player) => [player.jersey, player]));
  return current.map((player) => {
    const following = nextByJersey.get(player.jersey);
    if (!player.position || !following?.position) return player;
    return { ...player, position: interpolatePoint(player.position, following.position, progress) };
  });
}

function interpolateDirection(current: Point | null, next: Point | null, progress: number): Point | null {
  if (!current) return next;
  if (!next) return current;
  const x = current.x + (next.x - current.x) * progress;
  const y = current.y + (next.y - current.y) * progress;
  const length = Math.hypot(x, y);
  if (length <= 1e-8) return progress < 0.5 ? current : next;
  return { x: x / length, y: y / length };
}

export function interpolateTrackingFrame(
  current: TrackingFrame,
  next: TrackingFrame,
  timeMs: number,
): TrackingFrame {
  const duration = next.timeMs - current.timeMs;
  const progress = duration > 0
    ? Math.max(0, Math.min(1, (timeMs - current.timeMs) / duration))
    : 0;
  const samePeriod = current.period === next.period;
  const currentClock = current.periodGameClockTime;
  const nextClock = next.periodGameClockTime;
  const periodGameClockTime = samePeriod && currentClock !== null && nextClock !== null
    ? currentClock + (nextClock - currentClock) * progress
    : currentClock;

  return {
    ...current,
    timeMs,
    periodGameClockTime,
    homePlayers: interpolatePlayers(current.homePlayers, next.homePlayers, progress),
    awayPlayers: interpolatePlayers(current.awayPlayers, next.awayPlayers, progress),
    ball: current.ball && next.ball ? interpolatePoint(current.ball, next.ball, progress) : current.ball,
    ballDirection: interpolateDirection(current.ballDirection, next.ballDirection, progress),
  };
}

export function smoothDirection(current: Point, target: Point, progress: number): Point {
  const currentAngle = Math.atan2(current.y, current.x);
  const targetAngle = Math.atan2(target.y, target.x);
  const angleDifference = Math.atan2(
    Math.sin(targetAngle - currentAngle),
    Math.cos(targetAngle - currentAngle),
  );
  const angle = currentAngle + angleDifference * Math.max(0, Math.min(1, progress));
  return { x: Math.cos(angle), y: Math.sin(angle) };
}
