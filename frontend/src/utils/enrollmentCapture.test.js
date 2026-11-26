import { describe, expect, it } from "vitest";
import {
  getEnrollmentCaptureSize,
  reusesAttemptAfterResponse,
} from "./enrollmentCapture";

describe("enrollment capture sizing", () => {
  it("caps high-resolution webcam frames at native HD processing width", () => {
    expect(getEnrollmentCaptureSize(1920, 1080)).toEqual({
      width: 640,
      height: 360,
    });
  });

  it("does not upscale smaller webcam frames", () => {
    expect(getEnrollmentCaptureSize(320, 240)).toEqual({
      width: 320,
      height: 240,
    });
  });

  it("reuses the attempt number only when the server rejected the body before processing", () => {
    expect(reusesAttemptAfterResponse(413)).toBe(true);
    expect(reusesAttemptAfterResponse(422)).toBe(true);
    expect(reusesAttemptAfterResponse(500)).toBe(false);
  });
});
