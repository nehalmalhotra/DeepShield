// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import TrustDashboard from "./TrustDashboard";

afterEach(cleanup);

const members = [
  { member_id: "member-bob", name: "Bob", identity_verification_status: "verified" },
  { member_id: "member-me", name: "Alice", identity_verification_status: "verified" },
  { member_id: "member-cara", name: "Cara", identity_verification_status: "verified" },
];

const dashboard = (overrides = {}) => ({
  overall: 0.87,
  badge: "green",
  label: "Verified",
  reason: "fused_score_passed",
  signals: {
    face_match: { score: 0.8, available: true, weight: 0.3 },
    behavioral: { score: 0.9, available: true, weight: 0.35 },
    deepfake: { score: null, available: false, weight: 0.15 },
    liveness: { score: 1.0, available: true, weight: 0.2 },
  },
  updated_at: "2026-11-29T12:00:00+00:00",
  ...overrides,
});

const monitoring = {
  "member-me": {
    trust_dashboard: dashboard(),
    visual_deepfake_detection: { model_available: false },
    behavioral_baseline_status: "established",
  },
  "member-bob": {
    trust_dashboard: dashboard({
      overall: null,
      badge: "red",
      label: "High risk",
      reason: "liveness_challenge_failed",
      signals: {
        ...dashboard().signals,
        behavioral: { score: null, available: false, weight: 0.35 },
        liveness: { score: 0.33, available: true, weight: 0.2 },
      },
    }),
    behavioral_baseline_status: "established",
  },
};

function renderDashboard() {
  return render(
    <TrustDashboard members={members} monitoring={monitoring} selfMemberId="member-me" />,
  );
}

describe("TrustDashboard", () => {
  it("renders one card per participant, you first", () => {
    renderDashboard();
    const cards = screen.getAllByTestId(/^trust-card-/);
    expect(cards.map(card => card.dataset.testid)).toEqual([
      "trust-card-member-me", "trust-card-member-bob", "trust-card-member-cara",
    ]);
    expect(within(cards[0]).getByText("(you)")).toBeTruthy();
  });

  it("shows the overall score, badge and the four signals, without their weights", () => {
    renderDashboard();
    const me = within(screen.getByTestId("trust-card-member-me"));
    expect(screen.getByTestId("trust-overall-member-me").textContent).toBe("87");
    expect(screen.getByTestId("trust-badge-member-me").textContent).toBe("Verified");
    expect(screen.getByTestId("trust-badge-member-me").className).toContain("pill-success");

    const face = within(screen.getByTestId("trust-signal-member-me-face_match"));
    expect(face.getByText("Face match")).toBeTruthy();
    expect(face.getByText("80%")).toBeTruthy();
    // The fusion weights are not shown next to any signal.
    expect(me.queryByText(/weight/i)).toBeNull();
    expect(me.getByText("Behavioural match")).toBeTruthy();
    expect(me.getByText("Deepfake-free score")).toBeTruthy();
    expect(me.getByText("Liveness")).toBeTruthy();
    expect(me.getByRole("meter", { name: "Alice overall trust" }).getAttribute("aria-valuenow"))
      .toBe("87");
  });

  it("renders a missing signal as Unavailable or Not enough data, never 0%", () => {
    renderDashboard();
    const deepfake = within(screen.getByTestId("trust-signal-member-me-deepfake"));
    expect(deepfake.getByText("Unavailable")).toBeTruthy();
    expect(deepfake.queryByText("0%")).toBeNull();
    expect(deepfake.getByRole("meter").getAttribute("aria-valuetext")).toBe("No score");

    const behaviour = within(screen.getByTestId("trust-signal-member-bob-behavioral"));
    expect(behaviour.getByText("Not enough data")).toBeTruthy();
  });

  it("shows High risk without a score under a hard override, and Checking without data", () => {
    renderDashboard();
    expect(screen.getByTestId("trust-badge-member-bob").textContent).toBe("High risk");
    expect(screen.getByTestId("trust-overall-member-bob").textContent).toBe("—");
    expect(screen.getByTestId("trust-badge-member-cara").textContent).toBe("Checking");
    const cara = within(screen.getByTestId("trust-card-member-cara"));
    expect(cara.getAllByText("Unavailable").length).toBeGreaterThan(0);
  });

  it("explains the colours and the overall score", () => {
    renderDashboard();
    expect(screen.getByText(/Overall = weighted average of available scores/)).toBeTruthy();
  });

  it.each([
    ["BASELINE_PROVISIONAL", "unverified", "red"],
    ["NO_BASELINE", "unverified", "red"],
    ["insufficient_signals", "checking", "grey"],
  ])("shows %s as neutral grey 'Not enough data yet', never High risk", (reason, status, badge) => {
    const waiting = {
      "member-cara": {
        // Live: behavioural baseline provisional, available weight 0.50 < 0.55.
        trust_dashboard: dashboard({ overall: null, badge, label: "High risk", reason }),
        verification_result: { status, reason },
        behavioral_baseline_status: "provisional",
      },
    };
    render(<TrustDashboard members={members} monitoring={waiting} selfMemberId="member-me" />);
    const pill = screen.getByTestId("trust-badge-member-cara");
    expect(pill.textContent).toBe("Not enough data yet");
    expect(pill.dataset.badge).toBe("grey");
    expect(pill.className).toContain("pill-neutral");
    expect(pill.className).not.toContain("pill-danger");
  });

  it("keeps red High risk for a real failure", () => {
    renderDashboard();
    const pill = screen.getByTestId("trust-badge-member-bob");   // liveness_challenge_failed
    expect(pill.textContent).toBe("High risk");
    expect(pill.className).toContain("pill-danger");
  });
});
