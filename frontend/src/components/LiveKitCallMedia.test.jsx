// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LiveKitCallMedia from "./LiveKitCallMedia";
import { tileBadge } from "../utils/tileBadge";

const mocks = vi.hoisted(() => ({
  connectionState: "connected",
  participants: [],
  tracks: [],
  room: { disconnect: vi.fn() },
  localParticipant: {
    setMicrophoneEnabled: vi.fn(),
    setCameraEnabled: vi.fn(),
  },
}));

vi.mock("@livekit/components-react", () => ({
  LiveKitRoom: ({ children }) => <div data-testid="livekit-room">{children}</div>,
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

const local = { identity: "member-local", isLocal: true, name: "Local" };
const remote = { identity: "member-remote", isLocal: false, name: "Remote" };

function renderMedia(props = {}) {
  return render(
    <LiveKitCallMedia
      roomId="AB12CD"
      members={[
        { member_id: "member-local", name: "Alice", state: "green" },
        { member_id: "member-remote", name: "Bob", state: "green" },
      ]}
      ownState="green"
      onError={vi.fn()}
      onRoomReady={vi.fn()}
      onMonitorVideoElement={vi.fn()}
      onRecheck={vi.fn()}
      {...props}
    />,
  );
}

function tile(identity) {
  return document.querySelector(`[data-participant-id="${identity}"]`);
}

describe("LiveKitCallMedia", () => {
  beforeEach(() => {
    mocks.connectionState = "connected";
    mocks.participants = [local, remote];
    mocks.tracks = [
      { participant: local, publication: {}, source: "camera" },
      { participant: remote, publication: {}, source: "camera" },
    ];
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

  it("requests a room token, renders both videos, and offers no camera-off button", async () => {
    const onRoomReady = vi.fn();
    renderMedia({ onRoomReady });

    expect(await screen.findByText("Connected")).toBeTruthy();
    expect(globalThis.fetch).toHaveBeenCalledWith(
      "/call/rooms/AB12CD/livekit-token",
      expect.objectContaining({ method: "POST" }),
    );
    expect(screen.getByText("Alice (you)")).toBeTruthy();
    expect(screen.getByText("Bob")).toBeTruthy();
    expect(screen.getByTestId("track-member-local")).toBeTruthy();
    expect(screen.getByTestId("track-member-remote")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Turn camera off" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Mute microphone" }));
    await waitFor(() => {
      expect(mocks.localParticipant.setMicrophoneEnabled).toHaveBeenCalledWith(false);
      expect(onRoomReady).toHaveBeenCalledWith(mocks.room);
    });
  });

  it("puts a badge on every tile from the member's state, keyed by member_id", async () => {
    renderMedia({
      ownState: "yellow",
      members: [
        { member_id: "member-local", name: "Alice", state: "green" },
        { member_id: "member-remote", name: "Bob", state: "red" },
      ],
    });
    await screen.findByText("Connected");
    // Own tile uses the own socket's state, not the (stale) roster entry.
    expect(within(tile("member-local")).getByTestId("tile-badge").textContent).toBe("Being checked");
    expect(within(tile("member-remote")).getByTestId("tile-badge").textContent).toBe("Failed");
  });

  it("shows a participant who is not in the DeepShield room as Unverified (grey)", async () => {
    renderMedia({ members: [{ member_id: "member-local", name: "Alice", state: "green" }] });
    await screen.findByText("Connected");
    const badge = within(tile("member-remote")).getByTestId("tile-badge");
    expect(badge.textContent).toBe("Unverified");
    expect(badge.className).toContain("grey");
    // Nothing to re-check for someone DeepShield doesn't know.
    expect(within(tile("member-remote")).queryByRole("button", { name: "Re-check" })).toBeNull();
  });

  it("shows the re-check-failed flag on a remote tile", async () => {
    renderMedia({
      members: [
        { member_id: "member-local", name: "Alice", state: "green" },
        { member_id: "member-remote", name: "Bob", state: "yellow", flag: "recheck_failed" },
      ],
    });
    await screen.findByText("Connected");
    expect(within(tile("member-remote")).getByTestId("tile-flag").textContent).toBe("Re-check failed");
    expect(within(tile("member-local")).queryByTestId("tile-flag")).toBeNull();
  });

  it("has a Re-check button on remote tiles only, which calls onRecheck with the member_id", async () => {
    const onRecheck = vi.fn();
    renderMedia({ onRecheck });
    await screen.findByText("Connected");
    expect(within(tile("member-local")).queryByRole("button", { name: "Re-check" })).toBeNull();
    fireEvent.click(within(tile("member-remote")).getByRole("button", { name: "Re-check" }));
    expect(onRecheck).toHaveBeenCalledWith("member-remote");
  });

  it("disables Re-check while one is pending and for red or offline members", async () => {
    const { unmount } = renderMedia({ recheckPending: { "member-remote": true } });
    await screen.findByText("Connected");
    expect(within(tile("member-remote")).getByRole("button", { name: "Re-check sent" }).disabled).toBe(true);
    unmount();

    renderMedia({
      members: [
        { member_id: "member-local", name: "Alice", state: "green" },
        { member_id: "member-remote", name: "Bob", state: "offline" },
      ],
    });
    await screen.findByText("Connected");
    expect(within(tile("member-remote")).getByRole("button", { name: "Re-check" }).disabled).toBe(true);
  });

  it("shows a disconnected state and releases its room reference on unmount", async () => {
    mocks.connectionState = "disconnected";
    mocks.participants = [];
    const onRoomReady = vi.fn();
    const { unmount } = renderMedia({ members: [], onRoomReady });

    expect(await screen.findByText("Disconnected")).toBeTruthy();
    await waitFor(() => expect(onRoomReady).toHaveBeenCalledWith(mocks.room));
    unmount();
    expect(onRoomReady).toHaveBeenLastCalledWith(null);
  });

  it("reports a token failure so the page can fall back to its own camera", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false, status: 503, json: async () => ({ detail: "livekit_not_configured" }),
    });
    const onError = vi.fn();
    renderMedia({ onError });
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(onError).toHaveBeenCalledWith(expect.objectContaining({ status: 503 }));
  });
});

describe("tileBadge", () => {
  it("maps member states to the four badges", () => {
    expect(tileBadge("green")).toEqual({ kind: "green", label: "Verified" });
    expect(tileBadge("yellow")).toEqual({ kind: "yellow", label: "Being checked" });
    expect(tileBadge("red")).toEqual({ kind: "red", label: "Failed" });
    for (const state of ["offline", "stale", null, undefined]) {
      expect(tileBadge(state)).toEqual({ kind: "grey", label: "Unverified" });
    }
  });
});
