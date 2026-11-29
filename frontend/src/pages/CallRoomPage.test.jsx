// @vitest-environment jsdom
import { act, cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import CallRoomPage from "./CallRoomPage";

vi.mock("../components/NavBar", () => ({ default: () => null }));
vi.mock("../components/LiveKitCallMedia", () => ({
  default: () => <div data-testid="livekit-media" />,
}));
vi.mock("../utils/callApi", () => ({
  callHeaders: () => ({}),
  clearCallToken: vi.fn(),
  getCallToken: () => "call-token",
  wsUrl: path => path,
}));

let activeSocket;

class MockWebSocket {
  static OPEN = 1;
  static CONNECTING = 0;

  constructor(url) {
    this.url = url;
    this.readyState = MockWebSocket.OPEN;
    activeSocket = this;
    queueMicrotask(() => this.onopen?.());
  }

  send() {}

  close(code = 1000) {
    this.readyState = 3;
    this.onclose?.({ code });
  }
}

function sendMessage(message) {
  act(() => {
    activeSocket.onmessage({ data: JSON.stringify(message) });
  });
}

function renderCallRoom(path = "/call/ROOM1?debug=1") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/call/:roomId" element={<CallRoomPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  activeSocket = undefined;
});

beforeEach(() => {
  globalThis.WebSocket = MockWebSocket;
});

describe("CallRoomPage monitoring events", () => {
  it("hides the per-signal panel and the detector banner from the user by default", async () => {
    renderCallRoom("/call/ROOM1");
    await act(async () => Promise.resolve());

    sendMessage({
      type: "room_snapshot",
      room_id: "ROOM1",
      self_member_id: "member-a",
      members: [{
        member_id: "member-a",
        name: "Alice",
        identity_verification_status: "verified",
        gaze_verification_status: "passed",
        state: "unknown",
      }],
    });

    // Even if the server sends score detail, only ?debug=1 renders it.
    sendMessage({
      type: "monitoring_update",
      room_id: "ROOM1",
      participant_identity: "member-a",
      video_track_status: "subscribed",
      verification_result: { status: "verified", reason: "fused_score_passed" },
      verification_debug: {
        score: 0.8123,
        available_weight: 1.0,
        signals: { behavioral: { value: 0.9, weight: 0.8, contribution: 0.72 } },
        baseline_detail: ["too_few_sessions"],
      },
    });

    expect(screen.getByText("Alice")).toBeTruthy();
    expect(screen.queryByTestId("monitoring-member-a")).toBeNull();
    expect(screen.queryByText("Participant monitoring")).toBeNull();
    expect(screen.queryByText(/NOT IMPLEMENTED/i)).toBeNull();
    expect(screen.queryByText(/Fused score/)).toBeNull();
    expect(screen.queryByText(/0\.812/)).toBeNull();
    expect(screen.queryByText(/too_few_sessions/)).toBeNull();
  });

  it("renders worker snapshots and accepts only current room participant updates", async () => {
    renderCallRoom();
    await act(async () => Promise.resolve());

    sendMessage({
      type: "room_snapshot",
      room_id: "ROOM1",
      self_member_id: "member-a",
      members: [{
        member_id: "member-a",
        name: "Alice",
        identity_verification_status: "verified",
        gaze_verification_status: "passed",
        state: "unknown",
      }],
    });

    sendMessage({
      type: "monitoring_snapshot",
      room_id: "OTHER",
      participants: [{
        room_id: "OTHER",
        participant_identity: "member-a",
        video_track_status: "subscribed",
        live_features: { ear: 0.95 },
      }],
    });
    sendMessage({
      type: "monitoring_update",
      room_id: "ROOM1",
      participant_identity: "member-b",
      video_track_status: "subscribed",
      live_features: { ear: 0.95 },
    });

    const waitingCard = within(screen.getByTestId("monitoring-member-a"));
    expect(waitingCard.getByText("Monitoring unavailable")).toBeTruthy();
    expect(waitingCard.queryByText("0.950")).toBeNull();
    expect(waitingCard.getByText("Model unavailable")).toBeTruthy();

    sendMessage({
      type: "monitoring_update",
      room_id: "ROOM1",
      participant_identity: "member-a",
      video_track_status: "subscribed",
      identity_verification_status: "verified",
      gaze_verification_status: "passed",
      behavioral_baseline_status: "established",
      live_features: {
        ear: 0.31,
        blink_frequency_per_minute: 10,
        mar: 0.2,
        head_pose: { yaw: 2, pitch: 0, roll: -1 },
        gaze: { x: 0.1, y: -0.2 },
      },
      behavioral_deviation: 0.2,
      behavioral_risk: { status: "elevated_risk", value: 0.2 },
      signal_quality: { status: "good" },
      visual_deepfake_detection: {
        status: "PRELIMINARY_SIGNAL",
        model_available: true,
        valid_observations: 3,
        minimum_observations: 3,
        last_observation_at: new Date().toISOString(),
        maximum_age_seconds: 30,
        queue_saturated: false,
        dropped_observations: 0,
        invalid_observations: 0,
      },
      last_processed_frame_at: new Date().toISOString(),
    });

    const updatedCard = within(screen.getByTestId("monitoring-member-a"));
    expect(updatedCard.getByText("Monitoring", { selector: "dd" })).toBeTruthy();
    expect(updatedCard.getByText("0.310")).toBeTruthy();
    expect(updatedCard.getByText("Elevated behavioral deviation")).toBeTruthy();
    expect(updatedCard.getByText(
      "Preliminary uncalibrated model signal; no authenticity verdict",
    )).toBeTruthy();
  });
});
