// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import GazeChallenge from "./GazeChallenge";

// An attempt is a 0.5 s fixation dot plus a 2 s target dot.
vi.setConfig({ testTimeout: 15000 });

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
        return jsonResponse({ ok: false, detail: "Gaze did not track to target", sequence: 1, max_sequences: 2, sequences_remaining: 1, sequence_failed: true, next_index: 0 });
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

    await act(async () => reveal.resolve(jsonResponse({ x: 1, y: 0, sequence: 1, max_sequences: 2, sequences_remaining: 2 })));
    await screen.findByText("Look at the dot…");
    await screen.findByRole("button", { name: "Start again from dot 1" }, { timeout: 5000 });

    expect(calls(fetchMock, "/enroll/gaze-reveal?")).toHaveLength(1);
    expect(calls(fetchMock, "/enroll/gaze-verify")).toHaveLength(1);
    expect(screen.getByText(/1 try left\. The next try starts again from dot 1/)).toBeTruthy();
  });

  it("recovers after a failed attempt: Retry, then one new reveal and verify", async () => {
    let verifies = 0;
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 1 });
      if (url.startsWith("/enroll/gaze-reveal?")) return jsonResponse({ x: -1, y: 0, sequence: verifies + 1, max_sequences: 2 });
      if (url === "/enroll/gaze-verify") {
        verifies += 1;
        return verifies === 1
          ? jsonResponse({ ok: false, detail: "Gaze did not track to target", sequence: 1, max_sequences: 2, sequences_remaining: 1, sequence_failed: true, next_index: 0 })
          : jsonResponse({ ok: true, detail: "Gaze tracked to target", sequence: 2, max_sequences: 2, sequences_remaining: 1, sequence_failed: false, next_index: 1 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onPass = vi.fn();
    render(<GazeChallenge onPass={onPass} dotCount={1} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    const retry = await screen.findByRole("button", { name: "Start again from dot 1" }, { timeout: 5000 });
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
      if (url.startsWith("/enroll/gaze-reveal?session_id=g2")) return jsonResponse({ x: 1, y: 1, sequence: 1, max_sequences: 2 });
      if (url === "/enroll/gaze-verify") return lateVerify.promise;
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onPass = vi.fn();
    render(<GazeChallenge onPass={onPass} dotCount={1} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start a new check" }));
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText("Checking…", undefined, { timeout: 5000 });
    expect(calls(fetchMock, "/enroll/gaze-reveal?session_id=g2")).toHaveLength(1);

    await act(async () => lateVerify.resolve(
      jsonResponse({ ok: true, detail: "Gaze tracked to target", sequence: 1, max_sequences: 2, sequences_remaining: 2, next_index: 1 }),
    ));
    await waitFor(() => expect(onPass).toHaveBeenCalledTimes(1), { timeout: 5000 });
    expect(onPass).toHaveBeenCalledWith("g2", expect.any(Array));
  }, 10000);
});

describe("GazeChallenge session limit", () => {
  it("reports too_many_attempts when the server refuses a new gaze session", async () => {
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) {
        return jsonResponse({ detail: "too_many_gaze_attempts" }, 429);
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onFail = vi.fn();
    render(<GazeChallenge onPass={vi.fn()} onFail={onFail} dotCount={3} />);

    await waitFor(() => expect(onFail).toHaveBeenCalledWith("too_many_attempts"));
    expect(onFail).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: "Ready" })).toBeNull();
  });
});

describe("GazeChallenge per-sequence retries", () => {
  const revealIndices = (fetchMock) => calls(fetchMock, "/enroll/gaze-reveal?")
    .map(([url]) => Number(new URL(url, "http://x").searchParams.get("index")));

  it("a miss on dot 3 restarts the whole sequence from dot 1", async () => {
    const verdicts = [
      { ok: true, detail: "Gaze tracked to target", sequence: 1, max_sequences: 2, sequences_remaining: 2, sequence_failed: false, next_index: 1 },
      { ok: true, detail: "Gaze tracked to target", sequence: 1, max_sequences: 2, sequences_remaining: 2, sequence_failed: false, next_index: 2 },
      { ok: false, detail: "Gaze did not track to target", sequence: 1, max_sequences: 2, sequences_remaining: 1, sequence_failed: true, next_index: 0 },
    ];
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 3 });
      if (url.startsWith("/enroll/gaze-reveal?")) return jsonResponse({ x: 1, y: 0, sequence: 1, max_sequences: 2 });
      if (url === "/enroll/gaze-verify") return jsonResponse(verdicts.shift());
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GazeChallenge onPass={vi.fn()} dotCount={3} />);

    for (let dot = 1; dot <= 2; dot += 1) {
      fireEvent.click(await screen.findByRole("button", { name: "Ready" }, { timeout: 5000 }));
      await screen.findByText(`Gaze check ${dot + 1} of 3`, undefined, { timeout: 6000 });
    }
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start again from dot 1" }, { timeout: 6000 }));

    await screen.findByText("Gaze check 1 of 3");
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await waitFor(() => expect(revealIndices(fetchMock)).toEqual([0, 1, 2, 0]));
  }, 25000);

  it("a try that did not count retries the same dot", async () => {
    const verdicts = [
      { ok: true, detail: "Gaze tracked to target", sequence: 1, max_sequences: 2, sequences_remaining: 2, sequence_failed: false, next_index: 1 },
      { ok: false, detail: "face_the_camera", sequence: 1, max_sequences: 2, sequences_remaining: 2, sequence_failed: false, next_index: 1 },
    ];
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 3 });
      if (url.startsWith("/enroll/gaze-reveal?")) return jsonResponse({ x: -1, y: 0, sequence: 1, max_sequences: 2 });
      if (url === "/enroll/gaze-verify") return jsonResponse(verdicts.shift());
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GazeChallenge onPass={vi.fn()} dotCount={3} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText("Gaze check 2 of 3", undefined, { timeout: 6000 });
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText(/That try did not count.$/, undefined, { timeout: 6000 });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(screen.getByText("Gaze check 2 of 3")).toBeTruthy();
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await waitFor(() => expect(revealIndices(fetchMock)).toEqual([0, 1, 1]));
  }, 20000);

  it("an abandoned reveal reported by the server restarts from dot 1", async () => {
    let reveals = 0;
    const fetchMock = vi.fn(async (url) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 3 });
      if (url.startsWith("/enroll/gaze-reveal?")) {
        reveals += 1;
        return reveals === 1
          ? jsonResponse({ x: null, y: null, error: "gaze_sequence_failed", reason: "reveal_abandoned", next_index: 0, sequence: 2, max_sequences: 2, sequences_remaining: 1 })
          : jsonResponse({ x: 1, y: 0, sequence: 2, max_sequences: 2 });
      }
      if (url === "/enroll/gaze-verify") return jsonResponse({ ok: true, sequence: 2, next_index: 1 });
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GazeChallenge onPass={vi.fn()} dotCount={3} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText(/That dot was not answered in time — 1 try left/);
    fireEvent.click(screen.getByRole("button", { name: "Start again from dot 1" }));
    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await waitFor(() => expect(revealIndices(fetchMock)).toEqual([0, 0]));
  });
});

describe("GazeChallenge capture timing", () => {
  it("sends a fixation baseline, the moment the target appeared, and 15+ frames", async () => {
    let captured = 0;
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: () => {} });
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockImplementation(
      () => `data:image/jpeg;base64,frame${(captured += 1)}`,
    );
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [] }) },
    });
    let body = null;
    const fetchMock = vi.fn(async (url, options = {}) => {
      if (url.startsWith("/enroll/gaze-challenge?")) return jsonResponse({ session_id: "g1", dot_count: 2 });
      if (url.startsWith("/enroll/gaze-reveal?")) return jsonResponse({ x: -1, y: 1, sequence: 1, max_sequences: 2 });
      if (url === "/enroll/gaze-verify") {
        body = JSON.parse(options.body);
        return jsonResponse({ ok: false, detail: "face_the_camera", sequence: 1, max_sequences: 2, sequences_remaining: 2, sequence_failed: false, next_index: 0 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<GazeChallenge onPass={vi.fn()} dotCount={2} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    await screen.findByText(/That try did not count/, {}, { timeout: 6000 });

    expect(body.frames.length).toBeGreaterThanOrEqual(15);
    expect(body.timestamps).toHaveLength(body.frames.length);
    const before = body.timestamps.filter(ts => ts < body.target_shown_at).length;
    const after = body.timestamps.length - before;
    expect(before).toBeGreaterThanOrEqual(3);   // ~0.5 s of fixation
    expect(after).toBeGreaterThanOrEqual(15);   // ~2 s on the target
  });
});

describe("GazeChallenge calibration run", () => {
  it("opens a calibration session, moves on after a failed dot and starts the next by itself", async () => {
    const fetchMock = vi.fn(async (url) => {
      if (url === "/enroll/gaze-calibration") return jsonResponse({ session_id: "cal", dot_count: 2, calibration: true });
      if (url.startsWith("/enroll/gaze-reveal?")) {
        const index = Number(new URL(url, "http://x").searchParams.get("index"));
        return jsonResponse({ x: 0, y: index === 0 ? -1 : 1, revealed_at: Date.now(), attempt: 1 });
      }
      if (url === "/enroll/gaze-verify") return jsonResponse({ ok: false, detail: "Gaze did not track to target", attempt: 1 });
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const onPass = vi.fn();
    render(<GazeChallenge onPass={onPass} calibration dotCount={32} />);

    fireEvent.click(await screen.findByRole("button", { name: "Ready" }));
    // Dot 1 fails, dot 2 starts without another click, then the run ends.
    await waitFor(() => expect(onPass).toHaveBeenCalledWith("cal", expect.any(Array)), { timeout: 12000 });
    expect(calls(fetchMock, "/enroll/gaze-challenge")).toHaveLength(0);
    expect(calls(fetchMock, "/enroll/gaze-reveal?").map(([url]) => url)).toEqual([
      "/enroll/gaze-reveal?session_id=cal&index=0",
      "/enroll/gaze-reveal?session_id=cal&index=1",
    ]);
    expect(calls(fetchMock, "/enroll/gaze-verify")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
  }, 20000);
});
