import { useState, useEffect, useRef, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import { promptLabel } from "../utils/promptLabels";
import { getEnrollmentCaptureSize } from "../utils/enrollmentCapture";

/* ─── Styles ──────────────────────────────────────────────────────────────── */
const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600&display=swap');

  :root {
    --bg: #060d16;
    --card: rgba(13,21,36,0.9);
    --border: rgba(255,255,255,0.08);
    --cyan: #00bcd4;
    --cyan-dim: rgba(0,188,212,0.12);
    --green: #00e676;
    --red: #e53935;
    --amber: #ffb74d;
    --text: #e8eaf0;
    --muted: #7a8fa8;
    --dimmer: #3d5068;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  .vp { min-height: 100vh; background: var(--bg); color: var(--text);
        font-family: 'Crimson Pro', Georgia, serif; overflow-x: hidden; }
  .vp::before {
    content: ''; position: fixed; top: -10%; left: 50%; transform: translateX(-50%);
    width: 80%; height: 50%;
    background: radial-gradient(ellipse, rgba(0,212,255,.1) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
  }
  /* Gaze stage: the whole page is locked to one viewport-height column
     (NavBar + hero + camera + status card) with NO page scroll, so the
     "GAZE CHECK n OF 3" card and Ready/Retry buttons are always visible
     alongside the camera on a normal ~768-900px-tall laptop screen. */
  .vp--gaze { height: 100vh; overflow: hidden; display: flex; flex-direction: column; }

  .vp-inner { position: relative; z-index: 1; max-width: 860px; margin: 0 auto; padding: 32px 24px 80px; }
  .vp-inner--gaze { flex: 1; min-height: 0; display: flex; flex-direction: column; padding: 16px 24px 20px; width: 100%; }

  .vp-hero { text-align: center; margin-bottom: 36px; }
  .vp-hero--gaze { margin-bottom: 10px; flex: 0 0 auto; }
  .vp-hero h1 { font-family: 'Cinzel', serif; font-size: clamp(26px,4vw,40px); font-weight: 600; color: #fff; margin-bottom: 8px; }
  .vp-hero--gaze h1 { font-size: clamp(18px,2.4vw,26px); margin-bottom: 4px; }
  .vp-hero p  { font-size: 16px; color: var(--muted); font-weight: 300; }
  .vp-hero--gaze p { font-size: 13px; }
  .vp-grid { display: grid; grid-template-columns: 1fr 340px; gap: 24px; }
  @media(max-width:700px){ .vp-grid { grid-template-columns: 1fr; } }

  /* Single column, and — unlike a plain grid row — a flex column that can
     actually SHRINK (min-height:0) so the camera box below is free to
     size itself against the real remaining space instead of overflowing
     the viewport. */
  .vp-grid--gaze {
    display: flex; flex-direction: column; align-items: center;
    flex: 1; min-height: 0; gap: 14px;
  }
  .panel--gaze { flex: 0 0 auto; width: 100%; max-width: 480px; }

  .cam-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; position: relative; }
  .cam-card canvas { width: 100%; display: block; border-radius: 14px; transform: scaleX(-1); }
  /* Fixed 4:3 box (matches the 640x480 capture) that fills whatever
     vertical space the flex column above actually has left — bounded by
     explicit max-width/max-height caps so it can never grow past a
     sensible on-screen size or push the card below off-screen. flex
     lets it shrink (min-height:0 is required for that in a flex column);
     aspect-ratio + width:auto then derive the width FROM the resolved
     height, so the box is never distorted. */
  .cam-card--gaze {
    flex: 1 1 0; min-height: 0; width: auto;
    max-width: min(720px, 92vw);
    max-height: 60vh;
    aspect-ratio: 4 / 3;
    margin: 0 auto;
  }
  /* object-fit: cover is the safety net if the live camera doesn't hand
     back exactly 4:3 frames — it fills the fixed box without distortion
     (cropping instead of stretching), so the dot-overlay math below (a
     plain % of this same box) still lines up with what's on screen. */
  .cam-card--gaze canvas { height: 100%; object-fit: cover; }
  .cam-label { position: absolute; top: 12px; left: 12px; display: flex; align-items: center; gap: 6px; background: rgba(0,0,0,.55); border: 1px solid rgba(255,255,255,.1); border-radius: 20px; padding: 4px 12px; font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: var(--cyan); }
  .live-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); animation: blinkanim 1.4s infinite; }
  @keyframes blinkanim { 0%,100%{opacity:1} 50%{opacity:.3} }

  .panel { display: flex; flex-direction: column; gap: 16px; }
  .prompt-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 28px 24px; text-align: center; flex: 1; }
  .prompt-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase; color: var(--cyan); margin-bottom: 10px; }
  .prompt-text { font-family: 'Cinzel', serif; font-size: 20px; color: #fff; line-height: 1.3; margin-bottom: 12px; }
  .prompt-instruction { font-size: 14px; color: var(--muted); line-height: 1.6; margin-bottom: 18px; font-weight: 300; }
  .prompt-instruction strong { color: var(--text); font-weight: 400; }
  .prompt-progress { font-size: 13px; color: var(--dimmer); margin-bottom: 20px; }

  .countdown { font-family: 'Cinzel', serif; font-size: 64px; font-weight: 700; color: var(--cyan); line-height: 1; margin-bottom: 8px; text-shadow: 0 0 30px rgba(0,188,212,.5); }
  .countdown-sub { font-size: 13px; color: var(--muted); }

  .start-btn, .ready-btn { display: inline-flex; align-items: center; gap: 8px; padding: 13px 32px; border: none; border-radius: 8px; cursor: pointer; font-family: 'Cinzel', serif; font-size: 14px; font-weight: 600; letter-spacing: .08em; transition: all .2s; background: var(--cyan); color: #020d14; }
  .start-btn:hover:not(:disabled), .ready-btn:hover:not(:disabled) { background: #00e5ff; box-shadow: 0 6px 24px rgba(0,188,212,.4); transform: translateY(-1px); }
  .start-btn:disabled, .ready-btn:disabled { opacity: .4; cursor: not-allowed; transform: none; }

  .retry-btn { display: inline-flex; align-items: center; gap: 6px; padding: 10px 24px; border: 1px solid var(--red); border-radius: 8px; background: transparent; color: var(--red); cursor: pointer; font-family: 'Cinzel', serif; font-size: 13px; font-weight: 600; letter-spacing: .06em; transition: all .2s; margin-right: 10px; }
  .retry-btn:hover { background: rgba(229,57,53,.1); }
  .skip-btn { display: inline-flex; align-items: center; gap: 6px; padding: 10px 24px; border: 1px solid var(--dimmer); border-radius: 8px; background: transparent; color: var(--muted); cursor: pointer; font-family: 'Cinzel', serif; font-size: 13px; font-weight: 600; letter-spacing: .06em; transition: all .2s; }
  .skip-btn:hover { background: rgba(255,255,255,.04); color: var(--text); }

  .result-inline { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 16px 0; }
  .result-inline .icon { font-size: 36px; }
  .result-inline .msg { font-size: 16px; font-weight: 400; }
  .result-inline .detail { font-size: 13px; color: var(--muted); }

  .spinner { width: 32px; height: 32px; border: 3px solid var(--dimmer); border-top-color: var(--cyan); border-radius: 50%; animation: spin .8s linear infinite; margin: 0 auto 12px; }
  @keyframes spin { to { transform: rotate(360deg); } }

  .results-card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }
  .results-title { font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 14px; }
  .result-row { display: flex; align-items: center; gap: 10px; padding: 9px 0; border-bottom: 1px solid rgba(255,255,255,.04); font-size: 14px; }
  .result-row:last-child { border-bottom: none; }
  .result-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .result-dot.ok { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .result-dot.fail { background: var(--red); box-shadow: 0 0 6px var(--red); }
  .result-name { flex: 1; color: var(--text); }
  .result-badge { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; font-weight: 600; }
  .result-badge.ok { color: var(--green); }
  .result-badge.fail { color: var(--red); }

  .overlay { position: fixed; inset: 0; z-index: 100; background: rgba(6,13,22,.92); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; }
  .overlay-card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 40px 36px; max-width: 420px; text-align: center; }
  .overlay-card h2 { font-family: 'Cinzel', serif; font-size: 22px; color: #fff; margin-bottom: 16px; }
  .overlay-card p { font-size: 15px; color: var(--muted); line-height: 1.7; margin-bottom: 28px; font-weight: 300; }
  .consent-check { display: flex; align-items: flex-start; gap: 10px; text-align: left; margin: 0 0 20px; color: var(--text); font-size: 14px; line-height: 1.5; }
  .consent-check input { flex: 0 0 auto; margin-top: 4px; accent-color: var(--cyan); }
  .consent-error { color: #ff8a80; font-size: 13px; margin: 0 0 16px; }

  .direction-reveal { font-family: 'Cinzel', serif; font-size: 28px; font-weight: 700; color: var(--cyan); margin-bottom: 12px; text-shadow: 0 0 20px rgba(0,188,212,.4); }

  .loading { text-align:center; padding:80px 24px; font-family:'Cinzel',serif; font-size:22px; color:#fff; }

  .gaze-dot {
    /* Sized relative to the (now bounded, max ~720px) video box via a vw
       clamp rather than a flat px value, so it stays large/high-contrast
       whether the box is at its max size or shrunk on a short viewport. */
    position: absolute; width: clamp(22px, 4.5vw, 36px); height: clamp(22px, 4.5vw, 36px);
    border-radius: 50%;
    background: var(--cyan); border: 3px solid #fff;
    box-shadow: 0 0 24px 8px rgba(0,188,212,.85);
    transform: translate(-50%, -50%);
    transition: left .45s cubic-bezier(.4,0,.2,1), top .45s cubic-bezier(.4,0,.2,1);
    z-index: 5; pointer-events: none;
  }
  .gaze-dot::after {
    content: ''; position: absolute; inset: -9px; border-radius: 50%;
    border: 2px solid rgba(0,188,212,.5); animation: gazepulse 1.2s ease-out infinite;
  }
  @keyframes gazepulse { 0%{ transform:scale(.6); opacity:1; } 100%{ transform:scale(1.8); opacity:0; } }
`;

// Per step: COUNTDOWN ("Get ready", the action is not known yet) ->
// /enroll/reveal -> CAPTURING at once for the server's response window ->
// CHECKING -> RESULT. There is no Ready button; the server enforces the
// window, so the capture must start the moment the action is revealed.
const PHASE = {
  INTRO: "intro", COUNTDOWN: "countdown",
  CAPTURING: "capturing", CHECKING: "checking", RESULT: "result", DONE: "done",
};

// Reveal / verify errors after which this enrollment session can't go on.
const DEAD_SESSION_ERRORS = new Set(["session_dead"]);
// Stop capturing slightly before the window ends so the upload lands in it.
const CAPTURE_MARGIN_MS = 150;

const ACTION_FAILURE_MESSAGES = {
  "No face landmarks detected": "Face not detected. Move closer, face the camera, and use bright, even lighting.",
  response_window_expired: "Too slow — the response window closed before the capture arrived.",
  frames_outside_response_window: "The capture did not line up with the response window.",
  capture_timing_required: "The capture was missing timing data.",
  not_revealed: "That action had already been answered.",
  verify_required: "The last action is still open. Wait a few seconds, then try again.",
  continuity_broken: "Your face was out of view for too long, so this session ended.",
  "Face encoding failed: no_frontal_face": "Face the camera straight on at the start and end of the action.",
  face_mismatch: "The face did not match the enrolled user. This session has ended.",
  session_dead: "This verification session has ended.",
  skipped: "Skipped (development only) — counted as a failure.",
};

const createEnrollmentRequestId = () => (
  globalThis.crypto?.randomUUID?.()
  || `enrollment-${Date.now()}-${Math.random().toString(16).slice(2)}`
);

// Dots to follow before the action prompts. The gaze step itself lives in
// <GazeChallenge>, which owns its own camera, gaze session and dot overlay.
const GAZE_DOT_COUNT = 3;
const MAX_ACTION_FRAMES_PER_REQUEST = 96;

export default function VerificationPage() {
  const navigate = useNavigate();
  const token = typeof window !== "undefined" ? localStorage.getItem("ds_token") : null;

  const [sessionId, setSessionId] = useState(null);
  const [promptCount, setPromptCount] = useState(0);
  const [countdownSeconds, setCountdownSeconds] = useState(3);
  const [skipAllowed, setSkipAllowed] = useState(false);
  // The action revealed for the current attempt: {prompt, instruction,
  // param, attempt, response_window_ms}.
  const [currentAction, setCurrentAction] = useState(null);
  const [sessionDead, setSessionDead] = useState(false);
  // Bumped by "Start over" (ended sessions only) to load a fresh session.
  const [challengeRound, setChallengeRound] = useState(0);
  const [loading, setLoading] = useState(true);
  const [evidenceRetentionSeconds, setEvidenceRetentionSeconds] = useState(null);
  const [consentGiven, setConsentGiven] = useState(false);
  const [consentBusy, setConsentBusy] = useState(false);
  const [consentError, setConsentError] = useState(null);
  const [challengeError, setChallengeError] = useState(null);
  const [monitoring, setMonitoring] = useState(false);
  const [index, setIndex] = useState(0);
  const [phase, setPhase] = useState(PHASE.INTRO);
  const [countdownVal, setCountdownVal] = useState(0);
  const [captureTimer, setCaptureTimer] = useState(0);
  const [results, setResults] = useState([]);
  // Source of truth for finalization. `results` (state) is what the UI
  // renders, but it's only guaranteed current AFTER React re-renders —
  // advanceOrFinish() used to read the `results` state variable through
  // its own useCallback closure, which for the FINAL prompt was captured
  // one render behind (submitFrames doesn't depend on `results` or
  // `advanceOrFinish`, so its closure held whichever `advanceOrFinish` —
  // and thus whichever stale `results` — existed when that submitFrames
  // instance was created, before the last setResults call landed). A ref
  // is updated synchronously, so reading resultsRef.current always sees
  // every prompt that's been recorded, including the one that just
  // finished, regardless of render/closure timing.
  const resultsRef = useRef([]);
  const [lastResult, setLastResult] = useState(null);
  const [revealShownAt, setRevealShownAt] = useState(null);
  const [sessionIntegrity, setSessionIntegrity] = useState(null);

  // stage gates which card renders: the gaze dots run first, then the
  // existing random action prompts. Falls open to "actions" if the gaze
  // challenge never loads, so a backend hiccup here doesn't block enrollment.
  const [stage, setStage] = useState("consent");

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const framesRef = useRef([]);
  const timestampsRef = useRef([]);
  const monotonicTimestampsRef = useRef([]);
  const frameSequenceIndicesRef = useRef([]);
  const frameSequenceRef = useRef(0);
  const currentAttemptRef = useRef(0);
  // performance.now() when the reveal response arrived; frame monotonic
  // times are checked against it server-side.
  const revealMonotonicRef = useRef(null);
  const captureEndTimerRef = useRef(null);
  const revealInFlightRef = useRef(false);
  const lastCaptureRef = useRef(0);
  const animRef = useRef(null);
  const streamRef = useRef(null);
  const capturingRef = useRef(false);

  const authHeaders = () => ({
    Authorization: `Bearer ${localStorage.getItem("ds_token") || ""}`,
  });

  // Monitor capture streams one bounded frame at a time to the server.
  const monitorCanvasRef = useRef(null);
  const cameraReadyRef = useRef(false);
  const cameraLostRef = useRef(false);
  const cameraLossReportedRef = useRef(false);

  /* ── Fetch challenge ── */
  useEffect(() => {
    if (!token) {
      navigate("/login", { replace: true });
      return;
    }

    fetch("/enroll/challenge", { headers: authHeaders() })
      .then(async response => {
        const d = await response.json().catch(() => ({}));
        if (!response.ok) {
          if (response.status === 401) {
            navigate("/login", { replace: true });
            return;
          }
          if (response.status === 404 && d.detail === "user_not_found") {
            setChallengeError("Your account profile was not found. Sign in again to restore your account before enrolling.");
            return;
          }
          throw new Error(d.detail || "Could not load the enrollment challenge.");
        }
        if (d.detail === "missing_token" || d.detail === "invalid_token" || d.detail === "token_expired") {
          navigate("/login", { replace: true });
          return;
        }
        setSessionId(d.session_id || null);
        setPromptCount(d.prompt_count || 0);
        setCountdownSeconds(d.countdown_seconds || 3);
        setSkipAllowed(d.skip_allowed === true);
        setEvidenceRetentionSeconds(d.evidence_retention_seconds || null);
      })
      .catch(error => {
        console.error("Enrollment challenge error:", error);
        setChallengeError("Could not load the enrollment challenge. Please try again.");
      })
      .finally(() => setLoading(false));
  }, [navigate, token, challengeRound]);

  /* ── Camera + canvas loop (action prompts only — the gaze step runs its
        own camera inside <GazeChallenge>, so only one stream is ever live) ── */
  useEffect(() => {
    if (stage !== "actions") return;
    let mounted = true;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
        streamRef.current = stream;
        cameraReadyRef.current = false;
        cameraLostRef.current = false;
        cameraLossReportedRef.current = false;
        if (!mounted) return;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();
        cameraReadyRef.current = true;
        for (const track of stream.getVideoTracks()) {
          track.addEventListener("ended", () => {
            cameraReadyRef.current = false;
            cameraLostRef.current = true;
          });
        }
        const ctx = canvas.getContext("2d");

        // Create off-screen canvas for monitor captures
        const mCanvas = document.createElement("canvas");
        mCanvas.width = 480; mCanvas.height = 360;
        monitorCanvasRef.current = mCanvas;

        const loop = () => {
          if (!mounted) return;
          const captureSize = getEnrollmentCaptureSize(
            video.videoWidth,
            video.videoHeight,
          );
          canvas.width = captureSize.width;
          canvas.height = captureSize.height;
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          if (capturingRef.current) {
            const now = performance.now();
            if (now - lastCaptureRef.current > 140) {
              try {
                if (framesRef.current.length < MAX_ACTION_FRAMES_PER_REQUEST) {
                  const frameIndex = frameSequenceRef.current;
                  framesRef.current.push(canvas.toDataURL("image/jpeg", 0.65));
                  timestampsRef.current.push(Date.now());
                  monotonicTimestampsRef.current.push(now);
                  frameSequenceIndicesRef.current.push(frameIndex);
                  frameSequenceRef.current += 1;
                }
              } catch { /* ignore */ }
              lastCaptureRef.current = now;
            }
          }
          animRef.current = requestAnimationFrame(loop);
        };
        loop();
      } catch (err) {
        console.error("Camera error:", err);
        cameraReadyRef.current = false;
        cameraLostRef.current = true;
      }
    })();
    return () => {
      mounted = false;
      if (animRef.current) cancelAnimationFrame(animRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, [stage]);

  // The server has ended this session: stop capturing and heartbeats, and
  // show why with "Start over" (the only way on from an ended session).
  const endSession = useCallback((reason) => {
    clearTimeout(captureEndTimerRef.current);
    capturingRef.current = false;
    setMonitoring(false);
    setSessionDead(true);
    setLastResult({ ok: false, dead: true, detail: reason });
    setPhase(current => (current === PHASE.DONE ? current : PHASE.RESULT));
  }, []);

  /* ── Independent server-side monitoring heartbeat (1 frame/sec) ── */
  useEffect(() => {
    if (!monitoring || !sessionId) return;
    const id = setInterval(() => {
      const video = videoRef.current;
      const mCanvas = monitorCanvasRef.current;
      let frame = null;
      if (video && mCanvas && video.readyState >= 2 && !cameraLostRef.current) {
        const ctx = mCanvas.getContext("2d");
        mCanvas.width = 480;
        mCanvas.height = Math.round(480 * (video.videoHeight || 480) / (video.videoWidth || 640));
        ctx.drawImage(video, 0, 0, mCanvas.width, mCanvas.height);
        cameraReadyRef.current = true;
        cameraLossReportedRef.current = false;
      } else if (cameraReadyRef.current || cameraLostRef.current) {
        if (cameraLossReportedRef.current) return;
        cameraLossReportedRef.current = true;
      } else {
        return;
      }
      try {
        if (!cameraLostRef.current && video?.readyState >= 2) {
          frame = mCanvas.toDataURL("image/jpeg", 0.6);
        }
        const requestId = createEnrollmentRequestId();
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 2500);
        fetch("/enroll/monitor", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Request-ID": requestId,
            ...authHeaders(),
          },
          body: JSON.stringify({ session_id: sessionId, frame }),
          signal: controller.signal,
        })
          .then(async response => {
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
              const error = new Error(data.detail || "monitor_upload_failed");
              error.status = response.status;
              error.requestId = response.headers.get("X-Request-ID") || requestId;
              throw error;
            }
            // The server ended the session (continuity broke, face mismatch):
            // stop at once and offer a fresh session instead of more retries.
            if (data.session_dead) endSession(data.dead_reason || "session_dead");
          })
          .catch(error => {
            console.error("Enrollment monitor upload failed:", {
              requestId: error.requestId || requestId,
              status: error.status || null,
              message: error.message,
            });
          })
          .finally(() => {
            clearTimeout(timeout);
          });
      } catch (error) {
        console.error("Enrollment monitor frame capture failed:", error);
      }
    }, 1000);
    return () => clearInterval(id);
  }, [monitoring, sessionId, endSession]);

  /* ── "Get ready" countdown, then late reveal, then capture at once ── */
  useEffect(() => {
    if (phase !== PHASE.COUNTDOWN) return;
    if (countdownVal > 0) {
      const id = setTimeout(() => setCountdownVal(v => v - 1), 1000);
      return () => clearTimeout(id);
    }

    // A reveal must never fire twice (an effect re-run, StrictMode's double invoke).
    if (revealInFlightRef.current) return;
    revealInFlightRef.current = true;
    fetch(`/enroll/reveal?session_id=${sessionId}&index=${index}`, { headers: authHeaders() })
      .then(r => r.json())
      .then(d => {
        revealInFlightRef.current = false;
        if (d.error) {
          const dead = DEAD_SESSION_ERRORS.has(d.error);
          console.warn(`[verify] reveal refused index=${index}: ${d.error} (${d.dead_reason || ""})`);
          setSessionDead(dead);
          setLastResult({ ok: false, detail: d.dead_reason || d.error, dead });
          setPhase(PHASE.RESULT);
          return;
        }
        // Capture starts now: the server's response window is running.
        revealMonotonicRef.current = performance.now();
        framesRef.current = [];
        timestampsRef.current = [];
        monotonicTimestampsRef.current = [];
        frameSequenceIndicesRef.current = [];
        frameSequenceRef.current = 0;
        currentAttemptRef.current = d.attempt;
        lastCaptureRef.current = 0;
        capturingRef.current = true;
        setCurrentAction(d);
        setRevealShownAt(d.revealed_at || Date.now());
        const windowMs = d.response_window_ms || 4000;
        setCaptureTimer(Math.ceil(windowMs / 1000));
        setPhase(PHASE.CAPTURING);
        captureEndTimerRef.current = setTimeout(() => {
          capturingRef.current = false;
          submitFramesRef.current();
        }, Math.max(500, windowMs - CAPTURE_MARGIN_MS));
      })
      .catch(() => {
        revealInFlightRef.current = false;
        setLastResult({ ok: false, detail: "Could not reach the server to reveal the action." });
        setPhase(PHASE.RESULT);
      });
  }, [phase, countdownVal, index, sessionId]);

  /* ── Seconds left in the response window (display only) ── */
  useEffect(() => {
    if (phase !== PHASE.CAPTURING || captureTimer <= 0) return;
    const id = setTimeout(() => setCaptureTimer(v => v - 1), 1000);
    return () => clearTimeout(id);
  }, [phase, captureTimer]);

  useEffect(() => () => clearTimeout(captureEndTimerRef.current), []);

  const submitFrames = useCallback(() => {
    const key = currentAction ? promptLabel(currentAction.prompt) : "Liveness challenge";
    const frames = [...framesRef.current];
    const timestamps = [...timestampsRef.current];
    const monotonicTimestamps = [...monotonicTimestampsRef.current];
    const frameIndices = [...frameSequenceIndicesRef.current];
    const attemptNumber = currentAttemptRef.current;
    const frameIds = frameIndices.map(
      frameIndex => `${sessionId}:${index}:${attemptNumber}:${frameIndex}`
    );
    const requestId = createEnrollmentRequestId();
    framesRef.current = [];
    timestampsRef.current = [];
    monotonicTimestampsRef.current = [];
    frameSequenceIndicesRef.current = [];

    setPhase(PHASE.CHECKING);

    const body = {
      frames, timestamps,
      monotonic_timestamps: monotonicTimestamps,
      frame_ids: frameIds,
      frame_indices: frameIndices,
      attempt_number: attemptNumber,
      session_id: sessionId,
      prompt_index: index,
      reveal_shown_at: revealShownAt,
      reveal_received_monotonic_ms: revealMonotonicRef.current,
    };

    fetch("/enroll/verify-prompt", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": requestId,
        ...authHeaders(),
      },
      body: JSON.stringify(body),
    })
      .then(async response => {
        let data;
        try {
          data = await response.json();
        } catch {
          data = {};
        }
        if (!response.ok) {
          const error = new Error(data.detail || "verification_request_failed");
          error.status = response.status;
          error.requestId = response.headers.get("X-Request-ID") || requestId;
          throw error;
        }
        return data;
      })
      .then(data => {
        const ok = !!data.ok;
        const dead = !!data.session_dead;
        console.log(
          `[verify] step=${index} attempt=${data.attempt} ok=${ok} ` +
          `detail=${data.detail || ""} session_dead=${dead}`
        );
        setSessionDead(dead);
        setLastResult({
          ok,
          dead,
          detail: (dead && data.dead_reason) ? data.dead_reason : (data.detail || ""),
        });
        // Update the ref synchronously (source of truth for finalization)
        // alongside the state (source of truth for rendering) — see the
        // resultsRef declaration above for why the ref is what
        // advanceOrFinish() must read from. A retried step replaces its row.
        resultsRef.current = [
          ...resultsRef.current.filter(r => r.index !== index),
          { index, prompt: key, ok },
        ];
        setResults(resultsRef.current);
        if (data.session) setSessionIntegrity(data.session);
        setPhase(PHASE.RESULT);
        if (ok) setTimeout(() => advanceOrFinish(), 1500);
      })
      .catch(error => {
        const failedRequestId = error.requestId || requestId;
        console.error("Enrollment prompt verification request failed:", {
          requestId: failedRequestId,
          status: error.status || null,
          message: error.message,
        });
        const detail = error.status === 413
          ? "The captured request exceeded the upload limit."
          : error.status === 422
            ? "The captured frame data was rejected."
            : error.status
              ? `Verification request failed (${error.status}): ${error.message}. Request ID: ${failedRequestId}`
              : `Connection failed before a response. Request ID: ${failedRequestId}`;
        resultsRef.current = [
          ...resultsRef.current.filter(r => r.index !== index),
          { index, prompt: key, ok: false },
        ];
        setLastResult({ ok: false, detail });
        setResults(resultsRef.current);
        setPhase(PHASE.RESULT);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, currentAction, sessionId, revealShownAt]);

  // The capture-end timeout fires from the closure that existed at reveal
  // time; read the current submitFrames through a ref.
  const submitFramesRef = useRef(submitFrames);
  useEffect(() => { submitFramesRef.current = submitFrames; }, [submitFrames]);

  const advanceOrFinish = useCallback(() => {
    const nextIndex = index + 1;
    if (nextIndex >= promptCount) {
      setMonitoring(false);
      setPhase(PHASE.DONE);
      setTimeout(() => {
        // Read from the ref, not the `results` state closure — see the
        // resultsRef declaration for why the state variable can be one
        // render behind on the final prompt.
        const allResults = resultsRef.current;
        const passed = allResults.filter(r => r.ok).length;

        if (allResults.length !== promptCount) {
          // Should be structurally impossible (advanceOrFinish only ever
          // runs after a result was just recorded for the current index,
          // or after a Skip of an already-recorded failure), but log
          // loudly rather than silently shipping a mismatched profile.
          console.warn(
            `[verify] results count (${allResults.length}) does not match prompt count (${promptCount}) before navigating to /profile`,
            allResults
          );
        }
        console.log("[verify] finalized results before navigating to /profile:", allResults);

        navigate("/profile", { state: { total: promptCount, passed, prompts: allResults, session: sessionIntegrity } });
      }, 1500);
    } else {
      setIndex(nextIndex);
      setCurrentAction(null);
      setRevealShownAt(null);
      setLastResult(null);
      setCountdownVal(countdownSeconds);
      setPhase(PHASE.COUNTDOWN);
    }
  }, [index, promptCount, countdownSeconds, navigate, sessionIntegrity]);

  // A failed step with an attempt left: a new countdown, then the server
  // reveals a NEW action for the same step.
  const handleRetry = () => {
    setLastResult(null);
    setCurrentAction(null);
    setCountdownVal(countdownSeconds);
    setPhase(PHASE.COUNTDOWN);
  };

  // Development only (the server refuses it otherwise): the step is
  // recorded as failed and this session can no longer complete enrollment.
  const handleSkip = () => {
    fetch("/enroll/skip-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ session_id: sessionId, prompt_index: index }),
    })
      .catch(() => {})
      .finally(() => {
        resultsRef.current = [
          ...resultsRef.current.filter(r => r.index !== index),
          { index, prompt: `Step ${index + 1} (skipped)`, ok: false },
        ];
        setResults(resultsRef.current);
        advanceOrFinish();
      });
  };

  // Ended sessions only (the button is not rendered otherwise): throw the
  // dead session away and start a new one from consent.
  const handleStartOver = () => {
    clearTimeout(captureEndTimerRef.current);
    capturingRef.current = false;
    resultsRef.current = [];
    setResults([]);
    setIndex(0);
    setCurrentAction(null);
    setLastResult(null);
    setSessionDead(false);
    setSessionIntegrity(null);
    setMonitoring(false);
    setConsentGiven(false);
    setSessionId(null);
    setLoading(true);
    setStage("consent");
    setPhase(PHASE.INTRO);
    setChallengeRound(n => n + 1);
  };

  const handleStartVerification = async () => {
    if (!consentGiven || !sessionId) return;
    setConsentBusy(true);
    setConsentError(null);
    try {
      const response = await fetch("/enroll/consent", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ session_id: sessionId, consent: true }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.detail || "Could not record enrollment consent.");
      }
      setStage("gaze");
    } catch (error) {
      setConsentError(error.message || "Could not record enrollment consent.");
    } finally {
      setConsentBusy(false);
    }
  };

  const startActionPrompts = useCallback(() => {
    setMonitoring(true);
    setStage("actions");
    setCountdownVal(countdownSeconds);
    setPhase(PHASE.COUNTDOWN);
  }, [countdownSeconds]);

  // Enrollment discards the gaze session id: here the dots only have to be
  // followed. It is /call/join-verify (not /enroll/*) that later takes a
  // passed gaze session as its gate.
  const handleGazePass = useCallback(() => startActionPrompts(), [startActionPrompts]);

  const handleGazeFail = useCallback((reason) => {
    console.warn(`[gaze] gaze step unavailable (${reason})`);
    const messages = {
      no_session: "Could not start the gaze check. Please try again.",
      network: "The gaze check could not be reached. Please try again.",
      reveal_failed: "Could not load the next gaze target. Please try again.",
    };
    setConsentError(messages[reason] || "The next enrollment step could not be completed. Please try again.");
    setStage("consent");
  }, []);

  /* ─── Render ── */
  if (loading) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading">Preparing liveness check…</div></div>);
  if (challengeError) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading" role="alert" style={{ color: "#e53935" }}>{challengeError}</div></div>);
  if (!promptCount) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading" style={{ color: "#e53935" }}>No prompts available — is the backend running?</div></div>);

  // The action stays hidden until the server reveals it.
  const currentLabel = currentAction ? promptLabel(currentAction.prompt) : "Get ready";
  const passed = results.filter(r => r.ok).length;
  const failureText = detail => ACTION_FAILURE_MESSAGES[detail] || detail;

  return (
    <div className={`vp ${stage === "gaze" ? "vp--gaze" : ""}`}>
      <style>{styles}</style>
      <NavBar />

      {stage === "consent" && (
        <div className="overlay">
          <div className="overlay-card">
            <h2>Consent for verification</h2>
            <p>Verification uses your camera for gaze and liveness checks. A successful enrollment stores a face template for future authentication. Failed or incomplete attempts retain limited check metadata for up to {evidenceRetentionSeconds
              ? (evidenceRetentionSeconds % 86400 === 0
                ? `${evidenceRetentionSeconds / 86400} days`
                : `${Math.ceil(evidenceRetentionSeconds / 3600)} hours`)
              : "the configured retention period"}; raw frames, landmarks, and failed-attempt face templates are not retained.</p>
            <label className="consent-check">
              <input
                type="checkbox"
                checked={consentGiven}
                onChange={event => setConsentGiven(event.target.checked)}
              />
              <span>I consent to biometric processing for this enrollment.</span>
            </label>
            {consentError && <div className="consent-error" role="alert">{consentError}</div>}
            <button
              className="start-btn"
              onClick={handleStartVerification}
              disabled={!consentGiven || consentBusy || !sessionId}
            >
              {consentBusy ? "Recording consent…" : "Continue"}
            </button>
          </div>
        </div>
      )}

      <div className={`vp-inner ${stage === "gaze" ? "vp-inner--gaze" : ""}`}>
        <div className={`vp-hero ${stage === "gaze" ? "vp-hero--gaze" : ""}`}>
          <h1>Liveness Verification</h1>
          <p>Follow the on-screen prompts to confirm you are a real person</p>
        </div>

        <div className={`vp-grid ${stage === "gaze" ? "vp-grid--gaze" : ""}`}>
          {stage === "consent" ? null : stage === "gaze" ? (
            <GazeChallenge
              dotCount={GAZE_DOT_COUNT}
              enrollmentSessionId={sessionId}
              onPass={handleGazePass}
              onFail={handleGazeFail}
            />
          ) : (
          <>
          <div className="cam-card">
            <canvas ref={canvasRef} />
            <video ref={videoRef} style={{ display: "none" }} playsInline muted autoPlay />
            <div className="cam-label"><div className="live-dot" />Live Camera</div>
          </div>

          <div className="panel">
            {phase === PHASE.DONE ? (
              <div className="prompt-card">
                <div style={{ color: "var(--green)", fontSize: 40, marginBottom: 12 }}>✓</div>
                <div className="prompt-text">Verification Complete</div>
                <p style={{ color: "var(--muted)", fontSize: 15 }}>{passed} / {promptCount} checks passed. Redirecting…</p>
              </div>
            ) : (
              <div className="prompt-card">
                <div className="prompt-label">
                  Step {index + 1} of {promptCount}
                  {currentAction?.attempt > 1 ? ` · attempt ${currentAction.attempt}` : ""}
                </div>
                <div className="prompt-text">{phase === PHASE.COUNTDOWN ? "Get ready" : currentLabel}</div>

                {phase === PHASE.COUNTDOWN && (
                  <>
                    <div className="countdown">{countdownVal > 0 ? countdownVal : "…"}</div>
                    <div className="countdown-sub">Face the camera — the action appears when the countdown ends</div>
                  </>
                )}

                {phase === PHASE.CAPTURING && (
                  <>
                    <div className="countdown">{captureTimer}</div>
                    <div className="countdown-sub">Do it now</div>
                  </>
                )}

                {phase === PHASE.CHECKING && (<div style={{ padding: "20px 0" }}><div className="spinner" /><div className="countdown-sub">Checking…</div></div>)}

                {phase === PHASE.RESULT && lastResult && (
                  <div className="result-inline">
                    <div className="icon" style={{ color: lastResult.ok ? "var(--green)" : "var(--red)" }}>{lastResult.ok ? "✓" : "✗"}</div>
                    <div className="msg" style={{ color: lastResult.ok ? "var(--green)" : "var(--red)" }}>{lastResult.ok ? "Passed!" : "Not detected — try again"}</div>
                    {lastResult.detail && !lastResult.ok && (
                      <div className="detail">{failureText(lastResult.detail)}</div>
                    )}
                    {!lastResult.ok && (sessionDead || lastResult.dead ? (
                      <div style={{ marginTop: 12 }}>
                        <div className="detail">This verification session has ended. Start over to begin a new one.</div>
                        <button className="retry-btn" onClick={handleStartOver}>Start over</button>
                      </div>
                    ) : (
                      <div style={{ marginTop: 12 }}>
                        <button className="retry-btn" onClick={handleRetry}>
                          Try again with a new action
                        </button>
                        {skipAllowed && (
                          <button className="skip-btn" onClick={handleSkip} title="Development only: counts as a failure">
                            Skip (dev)
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {results.length > 0 && (
              <div className="results-card">
                <div className="results-title">Results</div>
                {results.map((r, i) => (
                  <div className="result-row" key={i}>
                    <div className={`result-dot ${r.ok ? "ok" : "fail"}`} />
                    <div className="result-name">{r.prompt}</div>
                    <div className={`result-badge ${r.ok ? "ok" : "fail"}`}>{r.ok ? "Pass" : "Fail"}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
          </>
          )}
        </div>
      </div>
    </div>
  );
}
