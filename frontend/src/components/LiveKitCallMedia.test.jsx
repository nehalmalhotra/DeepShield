// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LiveKitCallMedia from "./LiveKitCallMedia";

const mocks = vi.hoisted(() => ({
  connectionState: "connected",
  participants: [],
  tracks: [],
  room: { disconnect: vi.fn() },
  roomOptions: null,
  localParticipant: {
    setMicrophoneEnabled: vi.fn(),
    setCameraEnabled: vi.fn(),
  },
}));

vi.mock("@livekit/components-react", () => ({
  LiveKitRoom: ({ children, options }) => {
    mocks.roomOptions = options;
    return <div data-testid="livekit-room">{children}</div>;
  },
  RoomAudioRenderer: () => <div data-testid="room-audio" />,
  StartAudio: ({ label }) => <button type="button">{label}</button>,
  VideoTrack: ({ trackRef }) => (
    <video data-testid={`track-${trackRef.participant.identity}`} />
  ),
  useConnectionState: () => mocks.connectionState,
  useLocalParticipant: () => ({
    cameraTrack: undefined,
    isCameraEnabled: true,
    isMicrophoneEnabled: true,
    localParticipant: mocks.localParticipant,
  }),
  useParticipants: () => mocks.participants,
  useRoomContext: () => mocks.room,
  useTracks: () => mocks.tracks,
}));

describe("LiveKitCallMedia", () => {
  beforeEach(() => {
    mocks.connectionState = "connected";
    mocks.participants = [];
    mocks.tracks = [];
    mocks.localParticipant.setMicrophoneEnabled.mockReset();
    mocks.localParticipant.setCameraEnabled.mockReset();
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ server_url: "wss://media.example.test", token: "short-lived-token" }),
    });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("publishes every layer and never lets a small tile shrink the forwarded video", async () => {
    render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[]}
        onError={vi.fn()}
        onRoomReady={vi.fn()}
        onMonitorVideoElement={vi.fn()}
      />,
    );
    await screen.findByTestId("livekit-room");
    const options = mocks.roomOptions;
    expect(options.adaptiveStream).toBe(false);
    expect(options.dynacast).toBe(false);
    expect(options.publishDefaults.degradationPreference).toBe("maintain-resolution");
    const layerHeights = options.publishDefaults.videoSimulcastLayers.map(
      (layer) => layer.resolution.height,
    );
    expect(Math.min(...layerHeights)).toBeGreaterThanOrEqual(360);
  });

  it("requests a room token, renders remote video, and exposes media controls", async () => {
    const localParticipant = { identity: "member-local", isLocal: true, name: "Local" };
    const remoteParticipant = { identity: "member-remote", isLocal: false, name: "Remote" };
    mocks.participants = [localParticipant, remoteParticipant];
    mocks.tracks = [
      { participant: localParticipant, publication: {}, source: "camera" },
      { participant: remoteParticipant, publication: {}, source: "camera" },
    ];
    const onRoomReady = vi.fn();

    render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[
          { member_id: "member-local", name: "Alice" },
          { member_id: "member-remote", name: "Bob" },
        ]}
        onError={vi.fn()}
        onRoomReady={onRoomReady}
        onMonitorVideoElement={vi.fn()}
      />,
    );

    expect(await screen.findByText("Connected")).toBeTruthy();
    expect(globalThis.fetch).toHaveBeenCalledWith(
      "/call/rooms/AB12CD/livekit-token",
      expect.objectContaining({ method: "POST" }),
    );
    expect(screen.getByText("Alice (you)")).toBeTruthy();
    expect(screen.getByText("Bob")).toBeTruthy();
    expect(screen.getByTestId("track-member-local")).toBeTruthy();
    expect(screen.getByTestId("track-member-remote")).toBeTruthy();
    expect(screen.getByTestId("room-audio")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Mute microphone" }));
    fireEvent.click(screen.getByRole("button", { name: "Turn camera off" }));
    await waitFor(() => {
      expect(mocks.localParticipant.setMicrophoneEnabled).toHaveBeenCalledWith(false);
      expect(mocks.localParticipant.setCameraEnabled).toHaveBeenCalledWith(false);
      expect(onRoomReady).toHaveBeenCalledWith(mocks.room);
    });
  });

  it("shows exactly one verification status per remote participant and no raw score", async () => {
    const localParticipant = { identity: "member-local", isLocal: true, name: "Local" };
    const bob = { identity: "member-bob", isLocal: false, name: "Bob" };
    const carol = { identity: "member-carol", isLocal: false, name: "Carol" };
    const dave = { identity: "member-dave", isLocal: false, name: "Dave" };
    mocks.participants = [localParticipant, bob, carol, dave];

    render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[
          { member_id: "member-local", name: "Alice", identity_verification_status: "verified" },
          { member_id: "member-bob", name: "Bob", identity_verification_status: "verified" },
          { member_id: "member-carol", name: "Carol", identity_verification_status: "verified" },
          { member_id: "member-dave", name: "Dave", identity_verification_status: "incomplete" },
        ]}
        monitoring={{
          "member-bob": {
            verification_result: { status: "verified", reason: "fused_score_passed" },
            behavioral_deviation: 0.12,
          },
          "member-carol": {
            verification_result: { status: "checking", reason: "verification_window_open" },
          },
        }}
        onError={vi.fn()}
        onRoomReady={vi.fn()}
        onMonitorVideoElement={vi.fn()}
      />,
    );

    expect((await screen.findByTestId("verification-member-bob")).textContent).toBe("Verified");
    expect(screen.getByTestId("verification-member-carol").textContent).toBe("Checking");
    // No server result yet, but the identity gate already applies.
    expect(screen.getByTestId("verification-member-dave").textContent).toBe("High risk");
    expect(screen.queryByTestId("verification-member-local")).toBeNull();
    expect(screen.getAllByRole("status").filter(el => el.dataset.status)).toHaveLength(3);
    expect(screen.queryByText(/0\.12|%/)).toBeNull();
  });

  it("colours and labels the tile pill from the trust dashboard badge", async () => {
    mocks.participants = [
      { identity: "member-local", isLocal: true, name: "Local" },
      { identity: "member-bob", isLocal: false, name: "Bob" },
    ];
    render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[
          { member_id: "member-local", name: "Alice", identity_verification_status: "verified" },
          { member_id: "member-bob", name: "Bob", identity_verification_status: "verified" },
        ]}
        monitoring={{
          "member-bob": {
            // The dashboard wins over the coarser status.
            verification_result: { status: "verified", reason: "fused_score_passed" },
            trust_dashboard: { overall: 0.64, badge: "yellow", label: "Uncertain", signals: {} },
          },
        }}
        onError={vi.fn()}
        onRoomReady={vi.fn()}
        onMonitorVideoElement={vi.fn()}
      />,
    );

    const pill = await screen.findByTestId("verification-member-bob");
    expect(pill.textContent).toBe("Uncertain");
    expect(pill.dataset.status).toBe("yellow");
    expect(pill.className).toContain("pill-warning");
    expect(screen.queryByText(/64/)).toBeNull();
  });

  it("never renders a tile for the server-side monitoring bot", async () => {
    const localParticipant = { identity: "member-local", isLocal: true, name: "Local" };
    const monitorBot = {
      identity: "deepshield-monitor-AB12CD",
      isLocal: false,
      name: "DeepShield monitoring",
    };
    mocks.participants = [localParticipant, monitorBot];
    mocks.tracks = [{ participant: localParticipant, publication: {}, source: "camera" }];

    const { container } = render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[{ member_id: "member-local", name: "Alice" }]}
        onError={vi.fn()}
        onRoomReady={vi.fn()}
        onMonitorVideoElement={vi.fn()}
      />,
    );

    expect(await screen.findByText("Alice (you)")).toBeTruthy();
    expect(screen.queryByText("DeepShield monitoring")).toBeNull();
    expect(screen.queryByText("Camera off")).toBeNull();
    expect(container.querySelectorAll(".cr-media-tile")).toHaveLength(1);
  });

  it("shows a disconnected state and releases its room reference on unmount", async () => {
    mocks.connectionState = "disconnected";
    const onRoomReady = vi.fn();
    const { unmount } = render(
      <LiveKitCallMedia
        roomId="AB12CD"
        members={[]}
        onError={vi.fn()}
        onRoomReady={onRoomReady}
        onMonitorVideoElement={vi.fn()}
      />,
    );

    expect(await screen.findByText("Disconnected")).toBeTruthy();
    await waitFor(() => expect(onRoomReady).toHaveBeenCalledWith(mocks.room));
    unmount();
    expect(onRoomReady).toHaveBeenLastCalledWith(null);
  });
});
