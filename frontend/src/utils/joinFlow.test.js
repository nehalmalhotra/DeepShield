import { describe, expect, it } from "vitest";
import { JOIN_REFUSED_TEXT, cooldownText, joinOutcome } from "./joinFlow";

describe("joinOutcome", () => {
  it("passes a call token through", () => {
    expect(joinOutcome(200, { ok: true, call_token: "t1" })).toEqual({ kind: "token", token: "t1" });
  });

  it("returns the occlusion step", () => {
    const challenge = { prompt: "cover_mouth", kind: "occlusion", timeout_seconds: 20, duration_seconds: 8 };
    expect(joinOutcome(200, { ok: true, step: "occlusion", join_id: "j1", challenge }))
      .toEqual({ kind: "occlusion", joinId: "j1", challenge });
  });

  it("never says which check failed", () => {
    for (const detail of ["verification_failed", "gaze_check_failed", "face_mismatch",
      "no_face", "multiple_faces", "action_failed", "timeout", undefined]) {
      expect(joinOutcome(200, { ok: false, detail })).toEqual({ kind: "refused", message: JOIN_REFUSED_TEXT });
    }
    expect(JOIN_REFUSED_TEXT).toBe("Couldn't verify, try again");
  });

  it("treats a malformed success as a refusal", () => {
    expect(joinOutcome(200, { ok: true }).kind).toBe("refused");
    expect(joinOutcome(200, { ok: true, step: "occlusion" }).kind).toBe("refused");
    expect(joinOutcome(500, {}).kind).toBe("refused");
  });

  it("maps auth, enrollment and cooldown", () => {
    expect(joinOutcome(401, {}).kind).toBe("login");
    expect(joinOutcome(404, { detail: "not_enrolled" }).kind).toBe("not_enrolled");
    expect(joinOutcome(429, { detail: "join_cooldown" }, "540"))
      .toEqual({ kind: "refused", message: "Too many attempts. Try again in 9 minutes." });
  });
});

describe("cooldownText", () => {
  it("rounds up to whole minutes", () => {
    expect(cooldownText(1)).toBe("Too many attempts. Try again in 1 minute.");
    expect(cooldownText(61)).toBe("Too many attempts. Try again in 2 minutes.");
  });

  it("copes with a missing header", () => {
    expect(cooldownText(null)).toMatch(/few minutes/);
  });
});
