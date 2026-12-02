// Holds this participant's PUBLISHED camera video on its last frame while a
// liveness check runs, so the others in the call see a short stall instead
// of the prompted action, and puts the live camera back afterwards.
//
// How (livekit-client 2.x): the published LocalVideoTrack's source is
// swapped in place with LocalTrack.replaceTrack(). The publication and its
// track SID stay the same, so nothing is republished and the server's
// monitor keeps its verification window. replaceTrack(frozen, true) marks
// the canvas track as user-provided, which also tells the SDK NOT to stop
// the camera track it replaces; restoring with replaceTrack(original, false)
// hands the camera back to the SDK and stops the canvas track.
//
// The check itself is answered from a clone of the raw camera track
// (frameSource()): every element attached to the LiveKit track would show
// the held frame too. This is the one deliberate exception to judging the
// received video (docs/ws-protocol.md, "Checks in progress").
//
// Never stay frozen: the live camera is restored on end() (check over),
// when the check's deadline passes, when the tab is hidden, on any error,
// and on dispose(). If putting the camera track back fails, the track is
// restarted (a new camera capture); if that fails too, it is muted, so the
// others see the camera off rather than a held face.

export const FREEZE_FPS = 10;
export const FREEZE_REDRAW_MS = 100;
export const FREEZE_DEADLINE_GRACE_MS = 2000;
const FALLBACK_DEADLINE_MS = 20000;

export function createCheckFreeze({
  getLocalVideoTrack,
  getPreviewVideo,
  doc = globalThis.document,
  createCanvas = () => doc.createElement("canvas"),
  createVideo = () => doc.createElement("video"),
  createMediaStream = (tracks) => new MediaStream(tracks),
  timers = globalThis,
  log = console,
  // Called with the raw camera clone's MediaStream while the video is held
  // (for a live self-preview during the check), and with null afterwards.
  onChange = () => {},
} = {}) {
  let active = null;
  let disposed = false;
  // begin/end run one at a time, in order: a restore never races a freeze.
  let chain = Promise.resolve();
  const serial = (operation) => {
    const run = chain.then(operation, operation);
    chain = run.catch(() => {});
    return run;
  };

  const onVisibilityChange = () => {
    if (doc?.visibilityState === "hidden") end("tab_hidden");
  };
  doc?.addEventListener?.("visibilitychange", onVisibilityChange);

  function armDeadline(state, deadlineMs) {
    timers.clearTimeout(state.deadlineTimer);
    const ms = Number.isFinite(deadlineMs) && deadlineMs > 0 ? deadlineMs : FALLBACK_DEADLINE_MS;
    state.deadlineTimer = timers.setTimeout(() => end("deadline"), ms + FREEZE_DEADLINE_GRACE_MS);
  }

  async function doBegin(checkId, deadlineMs) {
    if (disposed) return false;
    if (active && active.checkId === checkId) {
      // The check's next attempt: keep the same held frame, new deadline.
      armDeadline(active, deadlineMs);
      return true;
    }
    if (active) await doEnd("superseded");
    if (doc?.visibilityState === "hidden") return false;

    const track = getLocalVideoTrack?.();
    const original = track?.mediaStreamTrack;
    const preview = getPreviewVideo?.();
    if (
      !track || !original || original.readyState === "ended" || track.isMuted
      || !preview || preview.readyState < 2
    ) {
      return false; // camera off or not ready: nothing to hold
    }

    const settings = original.getSettings?.() || {};
    const width = preview.videoWidth || settings.width || 640;
    const height = preview.videoHeight || settings.height || 480;
    const still = createCanvas();
    still.width = width;
    still.height = height;
    still.getContext("2d").drawImage(preview, 0, 0, width, height);
    const out = createCanvas();
    out.width = width;
    out.height = height;
    const outContext = out.getContext("2d");
    outContext.drawImage(still, 0, 0);
    const frozen = out.captureStream(FREEZE_FPS).getVideoTracks()[0];

    const tap = original.clone();
    const tapVideo = createVideo();
    tapVideo.muted = true;
    tapVideo.playsInline = true;
    tapVideo.srcObject = createMediaStream([tap]);
    Promise.resolve(tapVideo.play?.()).catch(() => {});

    const state = {
      checkId, track, original, frozen, tap, tapVideo, swapped: false,
      // Redraw the same still so the encoder keeps sending frames: the
      // others see a held picture, not a stream that stopped.
      redrawTimer: timers.setInterval(() => outContext.drawImage(still, 0, 0), FREEZE_REDRAW_MS),
      deadlineTimer: null,
    };
    active = state;
    armDeadline(state, deadlineMs);
    try {
      await track.replaceTrack(frozen, true);
      state.swapped = true;
      onChange(tapVideo.srcObject);
      return true;
    } catch (error) {
      log.warn?.("[freeze] could not hold the camera video:", error);
      await doEnd("error");
      return false;
    }
  }

  async function restoreCamera(state) {
    const { track, original, frozen } = state;
    if (!state.swapped || track.mediaStreamTrack !== frozen) return; // never held, or replaced since
    try {
      if (original.readyState === "ended") {
        await track.restartTrack();
      } else {
        await track.replaceTrack(original, false);
      }
      return;
    } catch (error) {
      log.warn?.("[freeze] could not restore the camera, restarting it:", error);
    }
    try {
      await track.restartTrack();
      return;
    } catch (error) {
      log.error?.("[freeze] camera restart failed, muting instead of staying frozen:", error);
    }
    try {
      await track.mute();
    } catch (error) {
      log.error?.("[freeze] could not mute the held camera:", error);
    }
  }

  async function doEnd(reason) {
    const state = active;
    if (!state) return false;
    active = null;
    timers.clearInterval(state.redrawTimer);
    timers.clearTimeout(state.deadlineTimer);
    await restoreCamera(state);
    try { state.frozen?.stop?.(); } catch { /* already stopped */ }
    try { state.tap?.stop?.(); } catch { /* already stopped */ }
    state.tapVideo.srcObject = null;
    if (state.swapped) onChange(null);
    log.info?.(`[freeze] live camera restored (${reason})`);
    return true;
  }

  function begin(checkId, deadlineMs) {
    return serial(() => doBegin(checkId, deadlineMs));
  }

  function end(reason = "ended") {
    return serial(() => doEnd(reason));
  }

  return {
    begin,
    end,
    isFrozen: () => active !== null,
    /** The raw camera while a check runs (answer the check from this). */
    frameSource: () => (active && active.tapVideo.readyState >= 2 ? active.tapVideo : null),
    dispose() {
      disposed = true;
      doc?.removeEventListener?.("visibilitychange", onVisibilityChange);
      return end("dispose");
    },
  };
}
