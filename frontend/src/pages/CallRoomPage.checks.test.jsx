// @vitest-environment jsdom
// Liveness checks in the call room: the published camera is held for the
// whole check (both attempts) and always released, and a failed check never
// ends the call.
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import CallRoomPage from "./CallRoomPage";

const freeze = vi.hoisted(() => ({
  begin: vi.fn(async () => true),
  end: vi.fn(async () => true),
  dispose: vi.fn(async () => true),
  frameSource: vi.fn(() => null),
  isFrozen: vi.fn(() => false),
}));

vi.mock("../utils/checkFreeze", () => ({
  createCheckFreeze: (options) => {
    freeze.options = options;
    return freeze;
  },
}));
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
    this.sent = [];
    activeSocket = this;
    queueMicrotask(() => this.onopen?.());
  }

  send(data) { this.sent.push(JSON.parse(data)); }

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

async function renderCallRoom() {
  const view = render(
    <MemoryRouter initialEntries={["/call/ROOM1"]}>
      <Routes>
        <Route path="/call/:roomId" element={<CallRoomPage />} />
      </Routes>
    </MemoryRouter>,
  );
  await act(async () => Promise.resolve());
  return view;
}

const challenge = (extra = {}) => ({
  type: "challenge",
  check_id: "chk-1",
  attempt: 1,
  max_attempts: 2,
  prompt: "blink_smile",
  timeout_seconds: 20,
  duration_seconds: 4,
  remaining_seconds: 20,
  ...extra,
});

beforeEach(() => {
  globalThis.WebSocket = MockWebSocket;
  Object.values(freeze).forEach(fn => fn?.mockClear?.());
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  activeSocket = undefined;
});

describe("CallRoomPage liveness checks", () => {
  it("holds the camera when a check starts and keeps it across the second attempt", async () => {
    await renderCallRoom();

    sendMessage(challenge());
    expect(freeze.begin).toHaveBeenLastCalledWith("chk-1", 20000);

    sendMessage(challenge({ attempt: 2, prompt: "smile_nod", remaining_seconds: 19 }));
    expect(freeze.begin).toHaveBeenLastCalledWith("chk-1", 19000);
    expect(screen.getByText("Second try, with a different action.")).toBeTruthy();
    expect(freeze.end).not.toHaveBeenCalled();
  });

  it("releases the camera on the final result and a failed check is not fatal", async () => {
    await renderCallRoom();
    sendMessage(challenge());

    sendMessage({ type: "status", state: "unknown", liveness_status: "failed", liveness_reason: "challenge_failed" });

    expect(freeze.end).toHaveBeenCalledWith("result");
    expect(screen.queryByText("Verification failed — you must re-verify to rejoin")).toBeNull();
    expect(activeSocket.readyState).toBe(MockWebSocket.OPEN);
  });

  it("keeps an occlusion check held until its final attempt", async () => {
    await renderCallRoom();
    sendMessage({
      type: "occlusion_challenge", check_id: "chk-o", challenge_id: "a1", attempt: 1,
      prompt: "cover_mouth", instruction: "Cover your mouth with your hand.",
      timeout_seconds: 20, duration_seconds: 8, next_frame_sequence: 1, remaining_seconds: 20,
    });
    expect(freeze.begin).toHaveBeenLastCalledWith("chk-o", 20000);

    sendMessage({ type: "occlusion_result", challenge_id: "a1", status: "failed", attempt: 1, final: false });
    expect(freeze.end).not.toHaveBeenCalled();

    sendMessage({ type: "occlusion_result", challenge_id: "a2", status: "occlusion_verified", attempt: 2, final: true });
    expect(freeze.end).toHaveBeenCalledWith("result");
  });

  it("releases the camera when the socket closes and when the page goes away", async () => {
    const view = await renderCallRoom();
    sendMessage(challenge());

    act(() => activeSocket.close(1006));
    expect(freeze.end).toHaveBeenCalledWith("disconnected");

    view.unmount();
    expect(freeze.dispose).toHaveBeenCalled();
  });

  it("answers the check from the raw camera while the published video is held", async () => {
    vi.useFakeTimers();
    const raw = { readyState: 4, videoWidth: 640, videoHeight: 480 };
    freeze.frameSource.mockReturnValue(raw);
    const drawn = [];
    const getContext = vi.spyOn(HTMLCanvasElement.prototype, "getContext")
      .mockReturnValue({ drawImage: (source) => drawn.push(source) });
    const toDataURL = vi.spyOn(HTMLCanvasElement.prototype, "toDataURL")
      .mockReturnValue("data:image/jpeg;base64,AAAA");

    await renderCallRoom();
    sendMessage(challenge());
    act(() => { vi.advanceTimersByTime(250); });

    expect(drawn.length).toBeGreaterThan(0);
    expect(drawn.every(source => source === raw)).toBe(true);
    getContext.mockRestore();
    toDataURL.mockRestore();
    freeze.frameSource.mockReturnValue(null);
  });

  it("shows a live preview of the raw camera in the check overlay while held", async () => {
    vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(() => Promise.resolve());
    await renderCallRoom();
    sendMessage(challenge());
    expect(screen.queryByTestId("check-preview")).toBeNull();

    const rawStream = { id: "raw-camera-clone" };
    act(() => freeze.options.onChange(rawStream));
    expect(screen.getByTestId("check-preview").srcObject).toBe(rawStream);

    act(() => freeze.options.onChange(null));
    expect(screen.queryByTestId("check-preview")).toBeNull();
  });

  it("ignores other participants' check messages quietly", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await renderCallRoom();
    sendMessage({ type: "check_started", member_id: "m-b", check_id: "x", kind: "liveness", attempt: 1, started_at: 1, deadline_at: 21 });
    sendMessage({ type: "check_ended", member_id: "m-b", check_id: "x", kind: "liveness", outcome: "passed" });
    expect(warn).not.toHaveBeenCalledWith(
      "[call] unknown message type from server:", expect.anything(), expect.anything(),
    );
    warn.mockRestore();
  });
});
