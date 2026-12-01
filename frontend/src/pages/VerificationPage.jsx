import { useState, useEffect, useRef, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import Stepper from "../components/Stepper";
import { CheckIcon, CloseIcon } from "../components/icons";
import { promptLabel } from "../utils/promptLabels";
import { getEnrollmentCaptureSize } from "../utils/enrollmentCapture";

/* ─── Styles ──────────────────────────────────────────────────────────────── */
const styles = `
  .vp { flex: 1; background: var(--ds-bg); color: var(--ds-text); font-family: var(--font-sans);
        --ds-cam-chrome: 236px; }
  .vp-inner { max-width: 1180px; margin: 0 auto; padding: var(--sp-6) var(--sp-6) var(--sp-8); }

  /* Header: title on the left, stepper on the right (stacks when narrow). */
  .vp-head { display: flex; align-items: center; justify-content: space-between; gap: var(--sp-6);
             flex-wrap: wrap; margin-bottom: var(--sp-6); }
  .vp-head h1 { margin: 0; font-size: var(--fs-24); font-weight: 600; letter-spacing: -0.01em; }
  .vp-head p { margin: 2px 0 0; font-size: var(--fs-14); color: var(--ds-muted); }

  .stepper { display: flex; align-items: center; gap: var(--sp-2); list-style: none; margin: 0; padding: 0; }
  .stepper li { display: flex; align-items: center; gap: var(--sp-2); font-size: var(--fs-14); line-height: 24px;
                color: var(--ds-muted); white-space: nowrap; }
  .stepper li + li::before { content: ""; width: 28px; height: 1px; background: var(--ds-border); margin-right: var(--sp-1); }
  .stepper .num { display: grid; place-items: center; width: 24px; height: 24px; border-radius: 50%;
                  border: 1px solid var(--ds-border-strong); font-size: var(--fs-12); font-weight: 600; }
  .stepper li.current { color: var(--ds-text); font-weight: 500; }
  .stepper li.current .num { background: var(--ds-accent); border-color: var(--ds-accent); color: #fff; }
  .stepper li.done .num { background: var(--ds-success-soft); border-color: transparent; color: var(--ds-success); }
  @media (max-width: 640px) { .stepper .label { display: none; } .stepper li.current .label { display: inline; } }

  /* Actions stage: camera left, instruction panel right. */
  .vp-grid { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: var(--sp-6); align-items: start; }
  @media (max-width: 900px) { .vp-grid { grid-template-columns: 1fr; } }

  .cam-card { position: relative; overflow: hidden; width: 100%; aspect-ratio: 4 / 3; justify-self: center;
              max-width: calc((100dvh - var(--ds-cam-chrome) - var(--banner-offset, 0px)) * 4 / 3);
              min-width: min(320px, 100%);
              background: #05080c; border: 1px solid var(--ds-border); border-radius: var(--r-lg); }
  .cam-card canvas { width: 100%; height: 100%; display: block; object-fit: cover; transform: scaleX(-1); }
  .cam-label { position: absolute; top: 12px; left: 12px; display: flex; align-items: center; gap: 6px;
               padding: 4px 10px; border-radius: var(--r-full); background: rgba(8,11,15,.68);
               backdrop-filter: blur(6px); color: #fff; font-size: var(--fs-12); font-weight: 500; }
  .live-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ds-danger); }
  .cam-alert { position: absolute; left: 50%; bottom: 12px; transform: translateX(-50%);
               padding: 6px 12px; border-radius: var(--r-full); background: rgba(8,11,15,.78);
               color: #fff; font-size: var(--fs-12); font-weight: 500; white-space: nowrap; }
  .face-guide { position: absolute; left: 50%; top: 48%; width: 44%; height: 70%;
                transform: translate(-50%, -50%); border-radius: 50%;
                border: 2px dashed rgba(255,255,255,.28); pointer-events: none; }

  .panel { display: flex; flex-direction: column; gap: var(--sp-4); }
  .prompt-card { background: var(--ds-surface); border: 1px solid var(--ds-border);
                 border-radius: var(--r-lg); padding: var(--sp-6); }
  .prompt-label { font-size: var(--fs-14); font-weight: 500; color: var(--ds-muted); margin-bottom: var(--sp-2); }
  .prompt-text { font-size: var(--fs-24); font-weight: 600; line-height: 1.25; letter-spacing: -0.01em;
                 color: var(--ds-text); margin-bottom: var(--sp-4); }

  .countdown { display: grid; place-items: center; width: 112px; height: 112px; margin: var(--sp-2) 0 var(--sp-3);
               border-radius: 50%; border: 4px solid var(--ds-accent);
               font-size: var(--fs-40); font-weight: 600; font-variant-numeric: tabular-nums; color: var(--ds-text); }
  .countdown.go { border-color: var(--ds-success); }
  .countdown-sub { font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.5; }
  .checking { display: flex; align-items: center; gap: var(--sp-3); padding: var(--sp-2) 0; }

  .result-inline { display: flex; flex-direction: column; gap: var(--sp-2); }
  .result-head { display: flex; align-items: center; gap: var(--sp-3); }
  .result-icon { display: grid; place-items: center; width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0; }
  .result-icon.ok { background: var(--ds-success-soft); color: var(--ds-success); }
  .result-icon.fail { background: var(--ds-danger-soft); color: var(--ds-danger); }
  .result-inline .msg { font-size: var(--fs-16); font-weight: 500; }
  .result-inline .msg.ok { color: var(--ds-success); }
  .result-inline .detail { font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.5; }
  .result-actions { display: flex; gap: var(--sp-2); flex-wrap: wrap; margin-top: var(--sp-3); }

  .results-card { background: var(--ds-surface); border: 1px solid var(--ds-border);
                  border-radius: var(--r-lg); padding: var(--sp-4) var(--sp-6); }
  .results-title { font-size: var(--fs-14); font-weight: 600; margin-bottom: var(--sp-2); }
  .result-row { display: flex; align-items: center; gap: var(--sp-3); padding: var(--sp-2) 0;
                border-bottom: 1px solid var(--ds-border); font-size: var(--fs-14); }
  .result-row:last-child { border-bottom: none; }
  .result-name { flex: 1; color: var(--ds-text); }

  .done-card { text-align: left; }
  .done-card .result-icon { width: 48px; height: 48px; margin-bottom: var(--sp-4); }

  /* Consent */
  .consent-wrap { display: flex; justify-content: center; padding-top: var(--sp-4); }
  .consent-card { width: 100%; max-width: 520px; background: var(--ds-surface); border: 1px solid var(--ds-border);
                  border-radius: var(--r-lg); padding: var(--sp-8); }
  .consent-card h2 { margin: 0 0 var(--sp-2); font-size: var(--fs-20); font-weight: 600; }
  .consent-card .lead { margin: 0 0 var(--sp-4); font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.6; }
  .consent-list { list-style: none; margin: 0 0 var(--sp-6); padding: 0; display: grid; gap: var(--sp-3); }
  .consent-list li { display: flex; gap: var(--sp-3); font-size: var(--fs-14); line-height: 1.5; color: var(--ds-text); }
  .consent-list svg { flex-shrink: 0; margin-top: 1px; color: var(--ds-accent); }
  .consent-check { display: flex; align-items: flex-start; gap: var(--sp-3); margin: 0 0 var(--sp-4);
                   padding: var(--sp-3) var(--sp-4); border: 1px solid var(--ds-border); border-radius: var(--r-sm);
                   background: var(--ds-bg); color: var(--ds-text); font-size: var(--fs-14); line-height: 1.5; cursor: pointer; }
  .consent-check input { flex: 0 0 auto; width: 16px; height: 16px; margin-top: 2px; accent-color: var(--ds-accent); }
  .consent-error { color: var(--ds-danger); font-size: var(--fs-14); margin: 0 0 var(--sp-4); }

  .loading { display: flex; flex-direction: column; align-items: center; gap: var(--sp-4);
             text-align: center; padding: var(--sp-16) var(--sp-6); font-size: var(--fs-16); color: var(--ds-muted); }
  .loading.error { color: var(--ds-danger); }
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
  // A no-face streak or heartbeat gap during the step: only this step
  // fails, and it is retried with a new action.
  continuity_lost: "We lost your face — let's try that step again.",
  continuity_lost_multiple_faces: "Another face was in view. Make sure only you are in the frame, then try that step again.",
  continuity_broken: "Your face was out of view for too long, so this session ended.",
  "Face encoding failed: no_frontal_face": "Face the camera straight on at the start and end of the action.",
  "Face encoding failed: multiple_faces_detected": "Another face was in view. Make sure only you are in the frame.",
  "Face match failed": "Your face did not match. Face the camera and try that step again.",
  "Face match failed after occlusion": "Your face did not match after the hand was removed. Try that step again.",
  face_mismatch: "The face did not match on three steps in a row, so this session ended.",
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
const ENROLL_STEPS = ["Consent", "Gaze check", "Actions", "Done"];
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
  // Last heartbeat saw a second face large enough to count (server-decided).
  const [multipleFaces, setMultipleFaces] = useState(false);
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
            // null = heartbeat not processed (server busy): keep the last value.
            if (typeof data.multiple_faces === "boolean") setMultipleFaces(data.multiple_faces);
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
    return () => {
      clearInterval(id);
      setMultipleFaces(false);
    };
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
        // A continuity break caused by a second face in view gets its own
        // message, not "we lost your face".
        const detail = data.detail === "continuity_lost"
          && String(data.continuity_reason || "").startsWith("multiple_faces")
          ? "continuity_lost_multiple_faces"
          : (data.detail || "");
        setLastResult({
          ok,
          dead,
          detail: (dead && data.dead_reason) ? data.dead_reason : detail,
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
  if (loading) return (
    <div className="vp"><style>{styles}</style><NavBar />
      <div className="loading"><div className="spinner" aria-hidden="true" />Preparing liveness check…</div>
    </div>
  );
  if (challengeError) return (
    <div className="vp"><style>{styles}</style><NavBar />
      <div className="loading error" role="alert">{challengeError}</div>
    </div>
  );
  if (!promptCount) return (
    <div className="vp"><style>{styles}</style><NavBar />
      <div className="loading error">No prompts available — is the backend running?</div>
    </div>
  );

  // The action stays hidden until the server reveals it.
  const currentLabel = currentAction ? promptLabel(currentAction.prompt) : "Get ready";
  const passed = results.filter(r => r.ok).length;
  const failureText = detail => ACTION_FAILURE_MESSAGES[detail] || detail;
  const retention = evidenceRetentionSeconds
    ? (evidenceRetentionSeconds % 86400 === 0
      ? `${evidenceRetentionSeconds / 86400} days`
      : `${Math.ceil(evidenceRetentionSeconds / 3600)} hours`)
    : "the configured retention period";
  const stepIndex = stage === "consent" ? 0 : stage === "gaze" ? 1 : phase === PHASE.DONE ? 4 : 2;

  return (
    <div className="vp">
      <style>{styles}</style>
      <NavBar />

      <div className="vp-inner">
        <div className="vp-head">
          <div>
            <h1>Liveness verification</h1>
            <p>Follow the on-screen prompts to confirm you are a real person.</p>
          </div>
          <Stepper steps={ENROLL_STEPS} current={stepIndex} />
        </div>

        {stage === "consent" && (
          <div className="consent-wrap">
            <div className="consent-card">
              <h2>Consent for verification</h2>
              <p className="lead">
                Verification uses your camera for gaze and liveness checks. Here is what is kept:
              </p>
              <ul className="consent-list">
                <li><CheckIcon size={18} /><span>A successful enrollment stores a face template for future authentication.</span></li>
                <li><CheckIcon size={18} /><span>Failed or incomplete attempts retain limited check metadata for up to {retention}.</span></li>
                <li><CheckIcon size={18} /><span>Raw frames, landmarks, and failed-attempt face templates are not retained.</span></li>
              </ul>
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
                className="btn btn-primary btn-lg btn-block start-btn"
                onClick={handleStartVerification}
                disabled={!consentGiven || consentBusy || !sessionId}
              >
                {consentBusy ? "Recording consent…" : "Continue"}
              </button>
            </div>
          </div>
        )}

        {stage === "gaze" && (
          <GazeChallenge
            dotCount={GAZE_DOT_COUNT}
            enrollmentSessionId={sessionId}
            onPass={handleGazePass}
            onFail={handleGazeFail}
          />
        )}

        {stage !== "consent" && stage !== "gaze" && (
          <div className="vp-grid">
            <div className="cam-card">
              <canvas ref={canvasRef} />
              <video ref={videoRef} style={{ display: "none" }} playsInline muted autoPlay />
              <div className="cam-label"><div className="live-dot" />Live camera</div>
              <div className="face-guide" aria-hidden="true" />
              {multipleFaces && (
                <div className="cam-alert" role="alert">Only you should be in view</div>
              )}
            </div>

            <div className="panel">
              {phase === PHASE.DONE ? (
                <div className="prompt-card done-card">
                  <div className="result-icon ok"><CheckIcon size={26} strokeWidth={2.25} /></div>
                  <div className="prompt-text">Verification complete</div>
                  <p className="countdown-sub">{passed} / {promptCount} checks passed. Redirecting…</p>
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
                      <div className="countdown go">{captureTimer}</div>
                      <div className="countdown-sub">Do it now</div>
                    </>
                  )}

                  {phase === PHASE.CHECKING && (
                    <div className="checking"><div className="spinner" aria-hidden="true" /><div className="countdown-sub">Checking…</div></div>
                  )}

                  {phase === PHASE.RESULT && lastResult && (
                    <div className="result-inline">
                      <div className="result-head">
                        <div className={`result-icon ${lastResult.ok ? "ok" : "fail"}`}>
                          {lastResult.ok ? <CheckIcon size={18} strokeWidth={2.25} /> : <CloseIcon size={18} strokeWidth={2.25} />}
                        </div>
                        <div className={`msg ${lastResult.ok ? "ok" : ""}`}>{lastResult.ok ? "Passed!" : "Not detected — try again"}</div>
                      </div>
                      {lastResult.detail && !lastResult.ok && (
                        <div className="detail">{failureText(lastResult.detail)}</div>
                      )}
                      {!lastResult.ok && (sessionDead || lastResult.dead ? (
                        <>
                          <div className="detail">This verification session has ended. Start over to begin a new one.</div>
                          <div className="result-actions">
                            <button className="btn btn-primary retry-btn" onClick={handleStartOver}>Start over</button>
                          </div>
                        </>
                      ) : (
                        <div className="result-actions">
                          <button className="btn btn-primary retry-btn" onClick={handleRetry}>
                            Try again with a new action
                          </button>
                          {skipAllowed && (
                            <button className="btn btn-secondary skip-btn" onClick={handleSkip} title="Development only: counts as a failure">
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
                      <div className="result-name">{r.prompt}</div>
                      <span className={`pill ${r.ok ? "pill-success" : "pill-danger"}`}>{r.ok ? "Pass" : "Fail"}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
