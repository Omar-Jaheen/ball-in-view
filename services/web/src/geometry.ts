import type { Point } from "./types";

export interface PitchDimensions {
  length: number;
  width: number;
}

export type Triangle = readonly [Point, Point, Point];

export const CAMERA_FIELD_OF_VIEW = Math.PI / 3;
const CAMERA_HALF_ANGLE = CAMERA_FIELD_OF_VIEW / 2;
const CAMERA_TIP_OFFSET = 0.25;

export function cameraDirectionToBall(
  ball: Point,
  pitch: PitchDimensions,
  nearSide: "top" | "bottom" = "bottom",
): Point | null {
  if (
    !Number.isFinite(ball.x) ||
    !Number.isFinite(ball.y) ||
    !Number.isFinite(pitch.length) ||
    !Number.isFinite(pitch.width) ||
    pitch.length <= 0 ||
    pitch.width <= 0
  ) return null;

  const tip = { x: 0, y: nearSide === "bottom" ? -pitch.width / 2 - CAMERA_TIP_OFFSET : pitch.width / 2 + CAMERA_TIP_OFFSET };
  const dx = ball.x - tip.x;
  const dy = ball.y - tip.y;
  const distance = Math.hypot(dx, dy);
  if (!Number.isFinite(distance)) return null;
  if (distance <= 1e-8) return { x: 0, y: nearSide === "bottom" ? 1 : -1 };
  return { x: dx / distance, y: dy / distance };
}

/** Builds a fixed-apex, fixed-field-of-view camera triangle aimed at the ball. */
export function cameraTriangleForBall(
  ball: Point,
  direction: Point,
  pitch: PitchDimensions,
  nearSide: "top" | "bottom" = "bottom",
): Triangle | null {
  if (
    !Number.isFinite(ball.x) ||
    !Number.isFinite(ball.y) ||
    !Number.isFinite(direction.x) ||
    !Number.isFinite(direction.y) ||
    !Number.isFinite(pitch.length) ||
    !Number.isFinite(pitch.width) ||
    pitch.length <= 0 ||
    pitch.width <= 0
  ) return null;

  const directionLength = Math.hypot(direction.x, direction.y);
  if (!Number.isFinite(directionLength) || directionLength <= 1e-8) return null;
  const forward = { x: direction.x / directionLength, y: direction.y / directionLength };
  const perpendicular = { x: -forward.y, y: forward.x };
  const tip = { x: 0, y: nearSide === "bottom" ? -pitch.width / 2 - CAMERA_TIP_OFFSET : pitch.width / 2 + CAMERA_TIP_OFFSET };
  const reach = Math.hypot(pitch.length, pitch.width) + CAMERA_TIP_OFFSET;
  const halfBase = reach * Math.tan(CAMERA_HALF_ANGLE);
  const baseCenter = { x: tip.x + forward.x * reach, y: tip.y + forward.y * reach };

  return [
    { x: tip.x, y: tip.y },
    {
      x: baseCenter.x + perpendicular.x * halfBase,
      y: baseCenter.y + perpendicular.y * halfBase,
    },
    {
      x: baseCenter.x - perpendicular.x * halfBase,
      y: baseCenter.y - perpendicular.y * halfBase,
    },
  ];
}

export function triangleArea(triangle: Triangle): number {
  const [a, b, c] = triangle;
  return Math.abs(
    a.x * (b.y - c.y) +
      b.x * (c.y - a.y) +
      c.x * (a.y - b.y),
  ) / 2;
}

/** Boundary points count as inside, avoiding a dim seam along triangle edges. */
export function pointInTriangle(point: Point, triangle: Triangle, epsilon = 1e-8): boolean {
  const [a, b, c] = triangle;
  const cross = (p1: Point, p2: Point, p3: Point) =>
    (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y);
  const d1 = cross(point, a, b);
  const d2 = cross(point, b, c);
  const d3 = cross(point, c, a);
  const hasNegative = d1 < -epsilon || d2 < -epsilon || d3 < -epsilon;
  const hasPositive = d1 > epsilon || d2 > epsilon || d3 > epsilon;
  return !(hasNegative && hasPositive);
}
