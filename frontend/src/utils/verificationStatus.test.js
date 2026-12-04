import { describe, expect, it } from "vitest";

import {
  BADGE_LABELS,
  percent,
  scoreTone,
  trustBadge,
  trustBadgeKey,
  unavailableText,
} from "./verificationStatus";

describe("trust badge mapping", () => {
  it.each([
    ["green", "Verified", "pill-success"],
    ["yellow", "Uncertain", "pill-warning"],
    ["red", "High risk", "pill-danger"],
    ["grey", "Checking", "pill-neutral"],
  ])("maps the server badge %s to %s", (badge, label, pill) => {
    expect(trustBadge({ trust_dashboard: { badge } })).toEqual({ key: badge, label, pill });
  });

  it("never uses accusatory wording", () => {
    expect(Object.values(BADGE_LABELS).join(" ")).not.toMatch(/fake|fraud|impostor/i);
  });

  it("falls back to the fused status, then to the identity gate", () => {
    expect(trustBadgeKey({ verification_result: { status: "verified" } })).toBe("green");
    expect(trustBadgeKey({ verification_result: { status: "unverified" } })).toBe("red");
    expect(trustBadgeKey({ verification_result: { status: "checking" } })).toBe("grey");
    expect(trustBadgeKey({ trust_dashboard: { badge: "purple" } })).toBe("grey");
    expect(trustBadgeKey(undefined, { identity_verification_status: "incomplete" })).toBe("red");
    expect(trustBadgeKey(undefined, { identity_verification_status: "verified" })).toBe("grey");
  });

  it("shows missing data as grey, and only real failures as red", () => {
    for (const reason of ["BASELINE_PROVISIONAL", "NO_BASELINE", "insufficient_signals"]) {
      const summary = { trust_dashboard: { badge: "red", reason }, verification_result: { status: "unverified", reason } };
      expect(trustBadge(summary)).toEqual({ key: "grey", label: "Not enough data yet", pill: "pill-neutral" });
    }
    // An older server without trust_dashboard: the fused reason decides too.
    expect(trustBadgeKey({ verification_result: { status: "unverified", reason: "BASELINE_PROVISIONAL" } })).toBe("grey");
    for (const reason of ["liveness_challenge_failed", "face_mismatch", "identity_not_verified", "fused_score_below_threshold", "ID_MISMATCH"]) {
      expect(trustBadge({ trust_dashboard: { badge: "red", reason } }).label).toBe("High risk");
    }
    expect(trustBadge({ trust_dashboard: { badge: "grey", reason: "verification_window_open" } }).label).toBe("Checking");
  });

  it("colours single scores with the same thresholds", () => {
    expect(scoreTone(0.65)).toBe("green");
    expect(scoreTone(0.64)).toBe("yellow");
    expect(scoreTone(0.5)).toBe("yellow");
    expect(scoreTone(0.49)).toBe("red");
    expect(scoreTone(null)).toBe("grey");
  });

  it("formats percentages and never invents a value", () => {
    expect(percent(0.876)).toBe(88);
    expect(percent(0)).toBe(0);
    expect(percent(null)).toBeNull();
    expect(percent(Number.NaN)).toBeNull();
  });

  it("explains a missing signal", () => {
    expect(unavailableText("deepfake", { visual_deepfake_detection: { model_available: false } }))
      .toBe("Unavailable");
    expect(unavailableText("deepfake", { visual_deepfake_detection: { model_available: true } }))
      .toBe("Not enough data");
    expect(unavailableText("behavioral", { behavioral_baseline_status: "established" }))
      .toBe("Not enough data");
    expect(unavailableText("behavioral", { behavioral_baseline_status: "missing" }))
      .toBe("Unavailable");
    expect(unavailableText("liveness")).toBe("Not enough data");
    expect(unavailableText("face_match")).toBe("Unavailable");
  });
});
