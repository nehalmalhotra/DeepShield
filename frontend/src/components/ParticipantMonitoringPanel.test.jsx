// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import ParticipantMonitoringPanel from "./ParticipantMonitoringPanel";

const now = Date.parse("2025-01-01T00:00:10.000Z");
const member = {
  member_id: "member-a",
  name: "Alice",
  identity_verification_status: "verified",
  gaze_verification_status: "passed",
};

afterEach(cleanup);

function summary(overrides = {}) {
  return {
    room_id: "room-1",
    participant_identity: "member-a",
    video_track_status: "subscribed",
    identity_verification_status: "verified",
    gaze_verification_status: "passed",
    behavioral_baseline_status: "established",
    live_features: {
      ear: 0.31,
      blink_frequency_per_minute: 12,
      mar: 0.18,
      head_pose: { yaw: 2, pitch: -1, roll: 0 },
      gaze: { x: 0.1, y: -0.2 },
    },
    behavioral_deviation: 0.12,
    behavioral_risk: { status: "low_risk", value: 0.12 },
    signal_quality: { status: "good" },
    visual_deepfake_detection: {
      status: "UNAVAILABLE",
      model_available: false,
      valid_observations: 0,
      minimum_observations: 3,
      last_observation_at: null,
      maximum_age_seconds: 30,
      queue_saturated: false,
      dropped_observations: 0,
      invalid_observations: 0,
    },
    last_processed_frame_at: "2025-01-01T00:00:09.000Z",
    ...overrides,
  };
}

describe("ParticipantMonitoringPanel", () => {
  it("renders participant-specific measurements and distinguishes risk from deepfake detection", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{ "member-a": summary() }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("Monitoring", { selector: "dd" })).toBeTruthy();
    expect(card.getByText("Established")).toBeTruthy();
    expect(card.getByText("0.310")).toBeTruthy();
    expect(card.getByText("12.0")).toBeTruthy();
    expect(card.getByText("Low behavioral deviation")).toBeTruthy();
    expect(card.getByText("Model unavailable")).toBeTruthy();
    expect(card.queryByText("0.95")).toBeNull();
  });

  it("shows a preliminary uncalibrated signal without rendering raw logits", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            visual_deepfake_detection: {
              status: "PRELIMINARY_SIGNAL",
              model_available: true,
              valid_observations: 3,
              minimum_observations: 3,
              last_observation_at: "2025-01-01T00:00:09.000Z",
              maximum_age_seconds: 30,
              queue_saturated: true,
              dropped_observations: 2,
              invalid_observations: 1,
              raw_logits: [-0.08, 0.31],
            },
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText(
      "Preliminary uncalibrated model signal; no authenticity verdict",
    )).toBeTruthy();
    expect(card.getByText("Available")).toBeTruthy();
    expect(card.getByText("3 / 3")).toBeTruthy();
    expect(card.getAllByText("2025-01-01T00:00:09.000Z (FRESH)")).toHaveLength(2);
    expect(
      card.getByText("Inference queue", { selector: "dt" })
        .nextElementSibling.textContent,
    ).toMatch(/SATURATED\s*;\s*dropped\s*2,\s*invalid\s*1/);
    expect(card.queryByText("-0.08")).toBeNull();
    expect(card.queryByText("0.31")).toBeNull();
  });

  it("rejects monitoring data attributed to another participant or room", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            participant_identity: "member-b",
            live_features: { ear: 0.95 },
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("Monitoring unavailable")).toBeTruthy();
    expect(card.getByText("Model unavailable")).toBeTruthy();
    expect(card.queryByText("0.950")).toBeNull();
  });

  it("labels yaw/pitch as unitless proxies and only roll in degrees", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            live_features: {
              ear: 0.31,
              blink_frequency_per_minute: null,
              mar: 0.18,
              head_pose: { yaw: 0.021, pitch: 0.104, roll: 1.5 },
              gaze: { x: 0.1, y: -0.2 },
            },
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("yaw proxy: 0.021, pitch proxy: 0.104, roll: 1.5°")).toBeTruthy();
    expect(card.getByText("Not measured (live sampling too slow for blinks)")).toBeTruthy();
  });

  it("shows the deviation reason code and judges freshness on the viewer clock", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            behavioral_deviation: null,
            behavioral_risk: {
              status: "insufficient",
              reason_codes: ["BASELINE_PROVISIONAL", "provisional_profile"],
            },
            signal_quality: { status: "insufficient_data", reasons: ["face_not_found"] },
            // Server clock 3 s ahead of this laptop: age would be negative.
            last_processed_frame_at: "2025-01-01T00:00:13.000Z",
            client_frame_seen_at: now - 1000,
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("BASELINE_PROVISIONAL, provisional_profile")).toBeTruthy();
    expect(card.getByText("face_not_found")).toBeTruthy();
    expect(card.getByText("2025-01-01T00:00:13.000Z (FRESH)")).toBeTruthy();
  });

  it("shows provisional baselines and insufficient evidence without fabricated values", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            behavioral_baseline_status: "provisional",
            last_processed_frame_at: null,
            live_features: {},
            behavioral_deviation: null,
            behavioral_risk: { status: "insufficient" },
            signal_quality: { status: "unavailable" },
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("Waiting for video")).toBeTruthy();
    expect(card.getByText("BASELINE PROVISIONAL")).toBeTruthy();
    expect(card.getAllByText("Insufficient data", { selector: "dd" }).length).toBeGreaterThan(0);
    expect(card.getAllByText(/UNAVAILABLE \(STALE \/ UNAVAILABLE\)/)).toHaveLength(2);
  });

  it("shows the fused score, available weight, each contribution and baseline detail", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{
          "member-a": summary({
            verification_result: { status: "verified", reason: "fused_score_passed" },
            verification_debug: {
              score: 0.82,
              available_weight: 1.0,
              min_available_weight: 0.5,
              verified_min_score: 0.5,
              signals: {
                behavioral: { value: 0.9, weight: 0.8, contribution: 0.72 },
                genconvit: { value: 0.5, weight: 0.2, contribution: 0.1 },
              },
              baseline_detail: ["too_few_sessions", "low_coverage"],
            },
          }),
        }}
        roomId="room-1"
        now={now}
      />,
    );

    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText("verified (fused_score_passed)")).toBeTruthy();
    expect(card.getByTestId("fused-score").textContent).toBe("0.820 (verified at ≥ 0.50)");
    expect(card.getByTestId("available-weight").textContent).toBe("1.00 (needs ≥ 0.50)");
    expect(card.getByTestId("signal-behavioral").textContent).toBe(
      "value 0.900 × weight 0.80 → contribution 0.720",
    );
    expect(card.getByTestId("signal-genconvit").textContent).toBe(
      "value 0.500 × weight 0.20 → contribution 0.100",
    );
    expect(card.getByTestId("baseline-detail").textContent).toBe("too_few_sessions, low_coverage");
  });

  it("says when the server withholds score detail", () => {
    render(
      <ParticipantMonitoringPanel
        members={[member]}
        monitoring={{ "member-a": summary() }}
        roomId="room-1"
        now={now}
      />,
    );
    const card = within(screen.getByTestId("monitoring-member-a"));
    expect(card.getByText(/Not sent by server/)).toBeTruthy();
  });
});
