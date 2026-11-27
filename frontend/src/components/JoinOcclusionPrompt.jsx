import { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { canStart, challengeTiming, secondsLeft } from "../utils/challengeFlow";

/*
 * The join check's occlusion prompt (docs/ws-protocol.md §10).
 *
 * Same flow as an in-call challenge: the prompt and a countdown, a Start
 * button, then CAPTURE_INTERVAL_MS frames for duration_seconds, handed to
 * onDone(frames). The server's deadline (timeout_seconds, 20 s) runs from
 * when /call/join-verify answered, so time spent before Start counts. If the
 * countdown runs out first, onDone([]) is called and the server decides.
 *
 * Owns its own camera (the gaze check's has been released by now). Frames
 * are FRAME_WIDTH wide, like the call page's, so the occlusion detector sees
 * the same input at join as in a call.
 */

const FRAME_WIDTH = 320;
const CAPTURE_INTERVAL_MS = 100;        // ~10 fps
const DEFAULT_TIMEOUT_SEC = 20;
const FALLBACK_DURATION_SEC = 8;

export default function JoinOcclusionPrompt({ challenge, receivedAt, onDone }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const framesRef = useRef([]);
  const timersRef = useRef([]);
  const doneRef = useRef(false);
  const onDoneRef = useRef(onDone);
  useEffect(() => { onDoneRef.current = onDone; }, [onDone]);

  const [timing] = useState(() => challengeTiming(challenge, receivedAt, {
    defaultTimeoutSec: DEFAULT_TIMEOUT_SEC,
    fallbackDurationSec: FALLBACK_DURATION_SEC,
  }));
  const [now, setNow] = useState(() => Date.now());
  const [cameraReady, setCameraReady] = useState(false);
  const [phase, setPhase] = useState("ready");   // ready | recording | sending

  const finish = useCallback((frames) => {
    if (doneRef.current) return;
    doneRef.current = true;
    timersRef.current.forEach(clearInterval);
    timersRef.current.forEach(clearTimeout);
    timersRef.current = [];
    setPhase("sending");
    onDoneRef.current?.(frames);
  }, []);

  /* ── Camera ── */
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: "user" }, audio: false,
        });
        streamRef.current = stream;
        if (!mounted) {
          stream.getTracks().forEach(t => t.stop());
          return;
        }
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();
        if (mounted) setCameraReady(true);
      } catch (err) {
        console.error("Camera error:", err);
      }
    })();
    return () => {
      mounted = false;
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, []);

  /* ── Countdown; out of time before Start -> let the server decide ── */
  useEffect(() => {
    const tick = setInterval(() => {
      const t = Date.now();
      setNow(t);
      if (t >= timing.deadlineAt) finish([]);
    }, 250);
    return () => clearInterval(tick);
  }, [timing, finish]);

  useEffect(() => () => {
    timersRef.current.forEach(clearInterval);
    timersRef.current.forEach(clearTimeout);
  }, []);

  const grabFrame = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return null;
    canvas.width = FRAME_WIDTH;
    canvas.height = Math.round(FRAME_WIDTH * (video.videoHeight || 480) / (video.videoWidth || 640));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    try {
      return canvas.toDataURL("image/jpeg", 0.7);
    } catch {
      return null;
    }
  };

  const handleStart = () => {
    if (phase !== "ready" || !canStart(timing, Date.now())) return;
    setPhase("recording");
    framesRef.current = [];
    const capture = setInterval(() => {
      const frame = grabFrame();
      if (frame) framesRef.current.push(frame);
    }, CAPTURE_INTERVAL_MS);
    const stop = setTimeout(() => {
      clearInterval(capture);
      finish([...framesRef.current]);
    }, timing.durationMs);
    timersRef.current = [capture, stop];
  };

  const remaining = secondsLeft(timing, now);
  const startable = canStart(timing, now);
  const durationSec = Math.round(timing.durationMs / 100) / 10;

  return (
    <div className="cp-card" style={{ textAlign: "center", maxWidth: 520, margin: "0 auto" }}>
      <div className="cp-label">Hand check</div>
      <div style={{ position: "relative", aspectRatio: "4 / 3", borderRadius: 12, overflow: "hidden",
                    background: "rgba(0,0,0,.35)", margin: "8px 0 16px" }}>
        <video ref={videoRef} playsInline muted autoPlay
               style={{ width: "100%", height: "100%", objectFit: "cover", transform: "scaleX(-1)" }} />
      </div>
      <canvas ref={canvasRef} style={{ display: "none" }} />

      <div className="cp-title">{challenge.instruction || "Cover part of your face with your hand."}</div>

      {phase === "ready" && (
        <>
          <div className="cp-text" style={{ fontSize: 40, fontWeight: 700 }} aria-live="polite">{remaining}</div>
          {startable ? (
            <>
              <p className="cp-text">
                Face the camera, press Start, then do it and take your hand away
                again. Recording takes {durationSec} s.
              </p>
              <button className="cp-btn" onClick={handleStart} disabled={!cameraReady}>
                {cameraReady ? "Start" : "Starting camera…"}
              </button>
            </>
          ) : (
            <p className="cp-text">Not enough time left to record.</p>
          )}
        </>
      )}
      {phase === "recording" && <p className="cp-text">Recording… do it now, facing the camera.</p>}
      {phase === "sending" && (
        <>
          <div className="cp-spinner" />
          <div className="cp-text">Verifying…</div>
        </>
      )}
    </div>
  );
}

JoinOcclusionPrompt.propTypes = {
  challenge: PropTypes.shape({
    prompt: PropTypes.string,
    instruction: PropTypes.string,
    timeout_seconds: PropTypes.number,
    remaining_seconds: PropTypes.number,
    duration_seconds: PropTypes.number,
  }).isRequired,
  receivedAt: PropTypes.number.isRequired,
  onDone: PropTypes.func.isRequired,
};
