import { describe, expect, it } from "vitest";
import {
  CAMERA_FIELD_OF_VIEW,
  cameraDirectionToBall,
  cameraTriangleForBall,
  pointInTriangle,
  triangleArea,
} from "../src/geometry";

describe("fixed camera triangle", () => {
  const pitch = { length: 105, width: 68 };
  const tip = { x: 0, y: -pitch.width / 2 - 0.25 };

  it("keeps its tip fixed outside the middle of the bottom touchline", () => {
    const first = cameraTriangleForBall(
      { x: -20, y: 0 },
      cameraDirectionToBall({ x: -20, y: 0 }, pitch)!,
      pitch,
    )!;
    const second = cameraTriangleForBall(
      { x: 20, y: 0 },
      cameraDirectionToBall({ x: 20, y: 0 }, pitch)!,
      pitch,
    )!;
    expect(first[0]).toEqual(tip);
    expect(second[0]).toEqual(tip);
    expect(first[0]).not.toEqual(first[1]);
  });

  it("aims symmetrically through the ball with a fixed field of view", () => {
    const ball = { x: 16, y: 8 };
    const direction = cameraDirectionToBall(ball, pitch)!;
    const triangle = cameraTriangleForBall(ball, direction, pitch)!;
    const [apex, left, right] = triangle;
    const leftVector = { x: left.x - apex.x, y: left.y - apex.y };
    const rightVector = { x: right.x - apex.x, y: right.y - apex.y };
    const angle = (vector: { x: number; y: number }) => Math.atan2(vector.y, vector.x);
    const axisAngle = angle(direction);
    const delta = (value: number) => Math.atan2(Math.sin(value), Math.cos(value));

    expect(pointInTriangle(ball, triangle)).toBe(true);
    expect(Math.abs(delta(angle(leftVector) - axisAngle))).toBeCloseTo(CAMERA_FIELD_OF_VIEW / 2, 8);
    expect(Math.abs(delta(angle(rightVector) - axisAngle))).toBeCloseTo(CAMERA_FIELD_OF_VIEW / 2, 8);
    expect(triangleArea(triangle)).toBeGreaterThan(0);
  });

  it("supports a top-edge camera and rejects invalid dimensions", () => {
    const direction = cameraDirectionToBall({ x: 0, y: 0 }, pitch, "top")!;
    const triangle = cameraTriangleForBall({ x: 0, y: 0 }, direction, pitch, "top")!;
    expect(triangle[0]).toEqual({ x: 0, y: pitch.width / 2 + 0.25 });
    expect(cameraDirectionToBall({ x: 0, y: 0 }, { length: 0, width: 68 })).toBeNull();
  });
});
