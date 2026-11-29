// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import GazeChallenge from "./GazeChallenge";

function jsonResponse(data, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => data };
}

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

const calls = (fetchMock, prefix) =>
  fetchMock.mock.calls.filter(([url]) => url.startsWith(prefix));

beforeEach(() => {
  localStorage.setItem("ds_token", "test-token");
  // No camera in jsdom: the capture loop never starts, which is fine here.
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockRejectedValue(new Error("no camera")) },
  });
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "log").mockImplementation(() => {});
  vi.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("GazeChallenge Ready button", () => {
  it("starts exactly one reveal and one verify however often Ready is clicked", async () => {
    const reveal = deferred();
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 2 });
      if (url.startsWith("/enroll/gaze-reveal?")) return reveal.promise;
      if (url === "/enroll/gaze-verify") {
        return jsonResponse({ ok: false, detail: "Gaze did not track to target", attempt: 1, max_attempts: 5, attempts_remaining: 4 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GazeChallenge onPass={vi.fn()} dotCount={2} />);

    const ready = await screen.findByRole("button", { name: "Ready" });
    fireEvent.click(ready);
    fireEvent.click(ready);
    fireEvent.click(ready);
    expect(calls(fetchMock, "/enroll/gaze-reveal?")).toHaveLength(1);
    expect(ready.disabled).toBe(true);

    await act(async () => reveal.resolve(jsonResponse({ x: 1, y: 0, attempt: 1, max_attempts: 5 })));
    await screen.findByText("Look at the dot…");
    await screen.findByRole("button", { name: "Retry" }, { timeout: 3000 });

    expect(calls(fetchMock, "/enroll/gaze-reveal?")).toHaveLength(1);
    expect(calls(fetchMock, "/enroll/gaze-verify")).toHaveLength(1);
    expect(screen.getByText(/4 attempts left/)).toBeTruthy();
  });

  it("recovers after a failed attempt: Retry, then one new reveal and verify", async () => {
    let verifies = 0;
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 1 });
      if (url.startsWith("/enroll/gaze-reveal?")) return jsonResponse({ x: -1, y: 0, attempt: verifies + 1, max_attempts: 5 });
      if (url === "/enroll/gaze-verify") {
        verifies += 1;
        return verifies === 1
          ? jsonResponse({ ok: false, detail: "Gaze did not track to target", attempt: 1, max_attempts: 5, attempts_remaining: 4 })
          : jsonResponse({ ok: true, detail: "Gaze tracked to target", attempt: 2, max_attempts: 5, attempts_remaining: 3 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onPass = vi.fn();
    render(<GazeChallenge onPass={onPass} dotCount={1} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    const retry = await screen.findByRole("button", { name: "Retry" }, { timeout: 3000 });
    fireEvent.click(retry);
    const ready = await screen.findByRole("button", { name: "Ready" });
    fireEvent.click(ready);
    fireEvent.click(ready);

    await waitFor(() => expect(onPass).toHaveBeenCalledTimes(1), { timeout: 4000 });
    expect(onPass).toHaveBeenCalledWith("g1", expect.any(Array));
    expect(calls(fetchMock, "/enroll/gaze-reveal?")).toHaveLength(2);
    expect(calls(fetchMock, "/enroll/gaze-verify")).toHaveLength(2);
  }, 10000);

  it("a dead session restarts on a fresh session and hands off only that one", async () => {
    const lateVerify = deferred();
    let sessions = 0;
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) {
        sessions += 1;
        return jsonResponse({ session_id: `g${sessions}`, dot_count: 1 });
      }
      if (url.startsWith("/enroll/gaze-reveal?session_id=g1")) {
        return jsonResponse({ x: null, y: null, error: "gaze_session_dead", dead_reason: "attempts_exhausted" });
      }
      if (url.startsWith("/enroll/gaze-reveal?session_id=g2")) return jsonResponse({ x: 1, y: 1, attempt: 1, max_attempts: 5 });
      if (url === "/enroll/gaze-verify") return lateVerify.promise;
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onPass = vi.fn();
    render(<GazeChallenge onPass={onPass} dotCount={1} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start a new check" }));
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText("Checking…", undefined, { timeout: 3000 });
    expect(calls(fetchMock, "/enroll/gaze-reveal?session_id=g2")).toHaveLength(1);

    await act(async () => lateVerify.resolve(
      jsonResponse({ ok: true, detail: "Gaze tracked to target", attempt: 1, max_attempts: 5 }),
    ));
    await waitFor(() => expect(onPass).toHaveBeenCalledTimes(1), { timeout: 3000 });
    expect(onPass).toHaveBeenCalledWith("g2", expect.any(Array));
  }, 10000);
});
