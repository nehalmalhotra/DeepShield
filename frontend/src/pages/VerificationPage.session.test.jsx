// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { useEffect } from "react";

import VerificationPage from "./VerificationPage";

vi.mock("../components/NavBar", () => ({ default: () => null }));
// The gaze step passes at once: these tests are about the action steps.
vi.mock("../components/GazeChallenge", () => ({
  default: function GazePassesAtOnce({ onPass }) {
    useEffect(() => { onPass("gaze-session", []); }, [onPass]);
    return null;
  },
}));

function jsonResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
    headers: { get: () => null },
  };
}

const challenge = (countdown) => ({
  session_id: "enrollment-session",
  prompt_count: 3,
  countdown_seconds: countdown,
  skip_allowed: false,
  evidence_retention_seconds: 86400,
});

async function startActions(fetchMock) {
  localStorage.setItem("ds_token", "test-token");
  vi.stubGlobal("fetch", fetchMock);
  render(<MemoryRouter><VerificationPage /></MemoryRouter>);
  await screen.findByText("Consent for verification");
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
}

beforeEach(() => {
  // A live camera that never draws (jsdom): heartbeats then carry no frame.
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockRejectedValue(new Error("no camera")) },
  });
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "log").mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ended enrollment sessions", () => {
  it("a continuity break reported by a heartbeat ends the session with Start over", async () => {
    let challenges = 0;
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") {
        challenges += 1;
        return jsonResponse(challenge(60));          // no reveal during the test
      }
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url === "/enroll/monitor") {
        return jsonResponse({
          ok: true, continuity_ok: false, session_dead: true,
          dead_reason: "continuity_broken", continuity_reason: "consecutive_no_face count=3",
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    await startActions(fetchMock);

    const startOver = await screen.findByRole("button", { name: "Start over" }, { timeout: 4000 });
    expect(screen.getByText("Your face was out of view for too long, so this session ended.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Try again/ })).toBeNull();

    fireEvent.click(startOver);
    await screen.findByText("Consent for verification");
    await waitFor(() => expect(challenges).toBe(2));
  }, 10000);

  it("an ordinary step failure keeps retrying and never offers Start over", async () => {
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") return jsonResponse(challenge(1));
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url === "/enroll/monitor") return jsonResponse({ ok: true, continuity_ok: true, session_dead: false });
      if (url.startsWith("/enroll/reveal?")) {
        return jsonResponse({ prompt: "blink_smile", attempt: 1, revealed_at: Date.now(), response_window_ms: 600 });
      }
      if (url === "/enroll/verify-prompt") {
        return jsonResponse({ ok: false, detail: "Liveness failed for prompt: blink_smile", attempt: 1, session_dead: false, dead_reason: null });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    await startActions(fetchMock);

    await screen.findByRole("button", { name: "Try again with a new action" }, { timeout: 5000 });
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
  }, 10000);

  it("a step that lost continuity says so and is retried with a new action", async () => {
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") return jsonResponse(challenge(1));
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url === "/enroll/monitor") return jsonResponse({ ok: true, continuity_ok: true, session_dead: false });
      if (url.startsWith("/enroll/reveal?")) {
        return jsonResponse({ prompt: "blink_smile", attempt: 1, revealed_at: Date.now(), response_window_ms: 600 });
      }
      if (url === "/enroll/verify-prompt") {
        return jsonResponse({
          ok: false, detail: "continuity_lost", continuity_reason: "consecutive_no_face count=5",
          attempt: 1, session_dead: false, dead_reason: null,
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    await startActions(fetchMock);

    await screen.findByRole("button", { name: "Try again with a new action" }, { timeout: 5000 });
    expect(screen.getByText("We lost your face — let's try that step again.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
  }, 10000);

  it("a step failed by a second face says so and is retried with a new action", async () => {
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url === "/enroll/challenge") return jsonResponse(challenge(1));
      if (url === "/enroll/consent" && options.method === "POST") return jsonResponse({ ok: true });
      if (url === "/enroll/monitor") {
        return jsonResponse({ ok: true, continuity_ok: true, session_dead: false, multiple_faces: true });
      }
      if (url.startsWith("/enroll/reveal?")) {
        return jsonResponse({ prompt: "blink_smile", attempt: 1, revealed_at: Date.now(), response_window_ms: 600 });
      }
      if (url === "/enroll/verify-prompt") {
        return jsonResponse({
          ok: false, detail: "continuity_lost", continuity_reason: "multiple_faces count=2",
          attempt: 1, session_dead: false, dead_reason: null,
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    await startActions(fetchMock);

    await screen.findByRole("button", { name: "Try again with a new action" }, { timeout: 5000 });
    expect(screen.getByText(/Another face was in view\. Make sure only you are in the frame, then/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
  }, 10000);
});
