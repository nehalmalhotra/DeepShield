import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createCheckFreeze, FREEZE_DEADLINE_GRACE_MS } from "./checkFreeze";

function mediaTrack(name) {
  const track = {
    name,
    readyState: "live",
    stop: vi.fn(() => { track.readyState = "ended"; }),
    getSettings: () => ({ width: 640, height: 480 }),
    clone: vi.fn(() => mediaTrack(`${name}-clone`)),
  };
  return track;
}

function setup({ replaceFails = 0, restartFails = false, visibility = "visible" } = {}) {
  const camera = mediaTrack("camera");
  const frozen = mediaTrack("frozen");
  let failures = replaceFails;
  const localTrack = {
    mediaStreamTrack: camera,
    isMuted: false,
    replaceTrack: vi.fn(async (next, userProvided) => {
      if (failures > 0 && next !== frozen) {
        failures -= 1;
        throw new Error("replace failed");
      }
      if (failures > 0 && next === frozen && replaceFails === Infinity) throw new Error("no sender");
      localTrack.mediaStreamTrack = next;
      localTrack.userProvided = userProvided;
    }),
    restartTrack: vi.fn(async () => {
      if (restartFails) throw new Error("restart failed");
      localTrack.mediaStreamTrack = mediaTrack("restarted");
    }),
    mute: vi.fn(async () => { localTrack.isMuted = true; }),
  };
  const listeners = {};
  const doc = {
    visibilityState: visibility,
    addEventListener: vi.fn((type, fn) => { listeners[type] = fn; }),
    removeEventListener: vi.fn((type) => { delete listeners[type]; }),
  };
  const draws = [];
  const createCanvas = () => ({
    getContext: () => ({ drawImage: (...args) => draws.push(args) }),
    captureStream: () => ({ getVideoTracks: () => [frozen] }),
  });
  const videos = [];
  const createVideo = () => {
    const video = { readyState: 4, play: vi.fn(async () => {}) };
    videos.push(video);
    return video;
  };
  const preview = { readyState: 4, videoWidth: 640, videoHeight: 480 };
  const changes = [];
  const freeze = createCheckFreeze({
    onChange: (stream) => changes.push(stream),
    getLocalVideoTrack: () => localTrack,
    getPreviewVideo: () => preview,
    doc,
    createCanvas,
    createVideo,
    createMediaStream: (tracks) => ({ tracks }),
    log: { info() {}, warn() {}, error() {} },
  });
  return { freeze, localTrack, camera, frozen, doc, listeners, draws, videos, changes };
}

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe("createCheckFreeze", () => {
  it("holds the published track in place without stopping the camera", async () => {
    const { freeze, localTrack, camera, frozen, videos } = setup();

    expect(await freeze.begin("chk-1", 20000)).toBe(true);

    expect(localTrack.replaceTrack).toHaveBeenCalledWith(frozen, true);
    expect(localTrack.mediaStreamTrack).toBe(frozen);
    expect(camera.stop).not.toHaveBeenCalled();
    expect(freeze.isFrozen()).toBe(true);
    // The check is answered from a clone of the raw camera.
    expect(camera.clone).toHaveBeenCalledTimes(1);
    expect(freeze.frameSource()).toBe(videos[0]);
    expect(videos[0].srcObject.tracks[0].name).toBe("camera-clone");
  });

  it("offers the raw camera stream for a live self-preview while held", async () => {
    const { freeze, changes } = setup();
    await freeze.begin("chk-1", 20000);
    expect(changes).toHaveLength(1);
    expect(changes[0].tracks[0].name).toBe("camera-clone");
    await freeze.end("result");
    expect(changes).toEqual([changes[0], null]);
  });

  it("keeps sending the held frame while frozen", async () => {
    const { freeze, draws } = setup();
    await freeze.begin("chk-1", 20000);
    const before = draws.length;
    vi.advanceTimersByTime(1000);
    expect(draws.length).toBeGreaterThanOrEqual(before + 9);
  });

  it("restores the camera, hands it back to the SDK and cleans up on end", async () => {
    const { freeze, localTrack, camera, frozen } = setup();
    await freeze.begin("chk-1", 20000);

    expect(await freeze.end("result")).toBe(true);

    expect(localTrack.replaceTrack).toHaveBeenLastCalledWith(camera, false);
    expect(localTrack.mediaStreamTrack).toBe(camera);
    expect(frozen.stop).toHaveBeenCalled();
    expect(camera.clone.mock.results[0].value.stop).toHaveBeenCalled();
    expect(freeze.isFrozen()).toBe(false);
    expect(freeze.frameSource()).toBeNull();
    expect(await freeze.end("again")).toBe(false); // idempotent
  });

  it("a second attempt of the same check keeps the same held frame", async () => {
    const { freeze, localTrack } = setup();
    await freeze.begin("chk-1", 20000);
    await freeze.begin("chk-1", 20000);
    expect(localTrack.replaceTrack).toHaveBeenCalledTimes(1);
    // ...and gets a fresh deadline: still frozen past the first one.
    vi.advanceTimersByTime(15000);
    await freeze.begin("chk-1", 20000);
    await vi.advanceTimersByTimeAsync(10000);
    expect(freeze.isFrozen()).toBe(true);
  });

  it("never stays frozen past the check's deadline", async () => {
    const { freeze, localTrack, camera } = setup();
    await freeze.begin("chk-1", 8000);
    await vi.advanceTimersByTimeAsync(8000 + FREEZE_DEADLINE_GRACE_MS - 1);
    expect(freeze.isFrozen()).toBe(true);
    await vi.advanceTimersByTimeAsync(1);
    expect(freeze.isFrozen()).toBe(false);
    expect(localTrack.mediaStreamTrack).toBe(camera);
  });

  it("restores the camera when the tab is hidden", async () => {
    const { freeze, localTrack, camera, doc, listeners } = setup();
    await freeze.begin("chk-1", 20000);
    doc.visibilityState = "hidden";
    listeners.visibilitychange();
    await vi.advanceTimersByTimeAsync(0);
    expect(freeze.isFrozen()).toBe(false);
    expect(localTrack.mediaStreamTrack).toBe(camera);
  });

  it("does not freeze a hidden tab, a muted camera or one that is not ready", async () => {
    expect(await setup({ visibility: "hidden" }).freeze.begin("c", 20000)).toBe(false);

    const muted = setup();
    muted.localTrack.isMuted = true;
    expect(await muted.freeze.begin("c", 20000)).toBe(false);
    expect(muted.localTrack.replaceTrack).not.toHaveBeenCalled();
  });

  it("a failed hold leaves the live camera in place", async () => {
    const { freeze, localTrack, camera } = setup({ replaceFails: Infinity });
    expect(await freeze.begin("chk-1", 20000)).toBe(false);
    expect(freeze.isFrozen()).toBe(false);
    expect(localTrack.mediaStreamTrack).toBe(camera);
  });

  it("restarts the camera when putting it back fails, and mutes as a last resort", async () => {
    const restart = setup({ replaceFails: 1 });
    await restart.freeze.begin("chk-1", 20000);
    await restart.freeze.end("result");
    expect(restart.localTrack.restartTrack).toHaveBeenCalled();
    expect(restart.localTrack.mediaStreamTrack.name).toBe("restarted");

    const mute = setup({ replaceFails: 1, restartFails: true });
    await mute.freeze.begin("chk-1", 20000);
    await mute.freeze.end("result");
    expect(mute.localTrack.mute).toHaveBeenCalled();
    expect(mute.localTrack.isMuted).toBe(true);
  });

  it("an end that races a begin still ends unfrozen", async () => {
    const { freeze, localTrack, camera } = setup();
    const began = freeze.begin("chk-1", 20000);
    const ended = freeze.end("disconnected");
    await Promise.all([began, ended]);
    expect(freeze.isFrozen()).toBe(false);
    expect(localTrack.mediaStreamTrack).toBe(camera);
  });

  it("a new check replaces a stale one", async () => {
    const { freeze, localTrack } = setup();
    await freeze.begin("chk-1", 20000);
    await freeze.begin("chk-2", 20000);
    expect(localTrack.replaceTrack).toHaveBeenCalledTimes(3); // hold, restore, hold
    expect(freeze.isFrozen()).toBe(true);
  });

  it("dispose restores and stops listening", async () => {
    const { freeze, localTrack, camera, doc } = setup();
    await freeze.begin("chk-1", 20000);
    await freeze.dispose();
    expect(localTrack.mediaStreamTrack).toBe(camera);
    expect(doc.removeEventListener).toHaveBeenCalledWith("visibilitychange", expect.any(Function));
    expect(await freeze.begin("chk-2", 20000)).toBe(false);
  });
});
