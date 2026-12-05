import { useState, useEffect, useRef, useCallback } from "react";
import PropTypes from "prop-types";
import { CheckIcon, CloseIcon } from "./icons";
import { authFetch } from "../utils/session";

/*
 * Self-contained "follow the dot" gaze check.
 *
 * Owns its own camera, canvas and frame buffer, and drives the three-call
 * backend flow exactly as the enrollment page did before this was extracted:
 *
 *   GET  /enroll/gaze-challenge?dot_count=N   -> { session_id, dot_count }
 *   GET  /enroll/gaze-reveal?session_id&index -> { x, y }   (per dot)
 *   POST /enroll/gaze-verify  {session_id, index, frames, timestamps}
 *
 * All three go out with the JWT in `Authorization: Bearer <ds_token>`.
 *
 * Calls onPass(sessionId) once every dot has passed, and onFail(reason) if
 * the check can't run at all (no session / reveal unusable / network) so the
 * caller can decide whether to fail open or hard.
 */

const gazeStyles = `
  /* One centred column, as before the redesign: the camera box is centred
     on the page and the instruction card (with Ready) sits centred below
     it. The dots are a % of this box, so each one is a symmetric move away
     from where the eyes start (the Ready button). The redesign's side
     panel put Ready ~400px right of the box's centre, so the first
     (baseline) frames looked right of every dot and a screen-right dot
     was a move to the LEFT.
     The box stays 4:3 (the 640x480 capture) and its WIDTH is capped from
     the viewport height (--ds-cam-chrome = the page around it, --gz-below
     = the card under it), so it is never distorted and the dot overlay
     always lines up with what is on screen. */
  .gz { --gz-below: 132px;
        display: flex; flex-direction: column; align-items: center; gap: var(--sp-4);
        width: 100%; font-family: var(--font-sans); }

  /* overflow stays visible so a corner/edge dot (centred ON the box edge)
     is drawn whole instead of clipped to a quarter; the canvas rounds its
     own corners. */
  .gz-cam {
    position: relative; overflow: visible; width: 100%; aspect-ratio: 4 / 3;
    max-width: min(720px, calc((100dvh - var(--ds-cam-chrome, 240px) - var(--gz-below)
               - var(--banner-offset, 0px)) * 4 / 3));
    min-width: min(320px, 100%);
    background: #05080c; border: 1px solid var(--ds-border); border-radius: var(--r-lg);
  }
  .gz-cam canvas {
    width: 100%; height: 100%; display: block; border-radius: inherit;
    object-fit: cover; transform: scaleX(-1);
  }
  .gz-camlabel {
    position: absolute; top: 12px; left: 12px; display: flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: var(--r-full); background: rgba(8,11,15,.68);
    backdrop-filter: blur(6px); color: #fff; font-size: var(--fs-12); font-weight: 500;
  }
  .gz-livedot { width: 6px; height: 6px; border-radius: 50%; background: var(--ds-danger); }
  .gz-guide { position: absolute; left: 50%; top: 48%; width: 44%; height: 70%;
              transform: translate(-50%, -50%); border-radius: 50%;
              border: 2px dashed rgba(255,255,255,.28); pointer-events: none; z-index: 2; }

  .gz-card {
    width: 100%; max-width: 520px; text-align: center;
    background: var(--ds-surface); border: 1px solid var(--ds-border);
    border-radius: var(--r-lg); padding: var(--sp-4) var(--sp-6);
  }
  .gz-label { font-size: var(--fs-14); font-weight: 500; color: var(--ds-muted); margin-bottom: var(--sp-2); }
  .gz-progress { display: flex; gap: 6px; max-width: 180px; margin: 0 auto var(--sp-3); }
  .gz-progress span { flex: 1; height: 4px; border-radius: 2px; background: var(--ds-border); }
  .gz-progress span.done { background: var(--ds-success); }
  .gz-progress span.current { background: var(--ds-accent); }
  .gz-title { font-size: var(--fs-20); font-weight: 600; line-height: 1.25; color: var(--ds-text);
              letter-spacing: -0.01em; margin-bottom: var(--sp-1); }
  .gz-instruction { font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.5; margin-bottom: var(--sp-3); }
  .gz-sub { font-size: var(--fs-14); color: var(--ds-muted); }
  .gz-wait { display: flex; align-items: center; justify-content: center; gap: var(--sp-3);
             min-height: 44px; padding: var(--sp-2) 0; }

  .gz-ready, .gz-retry {
    display: inline-flex; align-items: center; justify-content: center; gap: var(--sp-2);
    min-height: 44px; padding: 0 var(--sp-6); border: 1px solid transparent;
    border-radius: var(--r-sm); cursor: pointer; font-family: var(--font-sans);
    font-size: var(--fs-14); font-weight: 500;
    transition: background-color var(--ease), border-color var(--ease);
  }
  .gz-ready { min-width: 200px; background: var(--ds-accent); color: #fff; }
  .gz-ready:hover:not(:disabled) { background: var(--ds-accent-hover); }
  .gz-ready:disabled { opacity: .45; cursor: not-allowed; }
  .gz-retry { background: var(--ds-accent); color: #fff; }
  .gz-retry:hover { background: var(--ds-accent-hover); }

  .gz-result { display: flex; align-items: flex-start; justify-content: center; gap: var(--sp-3);
               padding: var(--sp-2) 0; text-align: left; }
  .gz-result .gz-icon { flex-shrink: 0; display: grid; place-items: center; width: 32px; height: 32px; border-radius: 50%; }
  .gz-result .gz-icon.ok { background: var(--ds-success-soft); color: var(--ds-success); }
  .gz-result .gz-icon.bad { background: var(--ds-danger-soft); color: var(--ds-danger); }
  .gz-result .gz-msg { font-size: var(--fs-16); font-weight: 500; line-height: 1.4; padding-top: 4px; }
  .gz-result .gz-msg.ok { color: var(--ds-success); }
  .gz-result .gz-msg.bad { color: var(--ds-text); }
  .gz-actions { margin-top: var(--sp-3); }

  .gz-spinner { width: 24px; height: 24px; flex-shrink: 0; border: 3px solid var(--ds-border);
                border-top-color: var(--ds-accent); border-radius: 50%;
                animation: ds-spin .8s linear infinite; }

  .gz-dot {
    position: absolute; width: clamp(22px, 3vw, 32px); height: clamp(22px, 3vw, 32px);
    border-radius: 50%; background: var(--ds-accent); border: 3px solid #fff;
    box-shadow: 0 2px 8px rgba(0,0,0,.5);
    transform: translate(-50%, -50%);
    transition: left .45s cubic-bezier(.4,0,.2,1), top .45s cubic-bezier(.4,0,.2,1);
    z-index: 5; pointer-events: none;
  }
  .gz-dot::after {
    content: ''; position: absolute; inset: -8px; border-radius: 50%;
    border: 2px solid rgba(59,130,246,.6); animation: gzpulse 1.4s ease-out infinite;
  }
  @keyframes gzpulse { 0%{ transform:scale(.7); opacity:1; } 100%{ transform:scale(1.7); opacity:0; } }
`;

const PHASE = { LOADING: "loading", READY: "ready", SHOW: "show", CHECK: "check", RESULT: "result" };
// Per attempt: a centre fixation dot, then the target dot. Frames from the
// fixation phase are the server's gaze baseline (captured before the eyes
// can move toward the target); target_shown_at tells it where the target
// phase starts. ~90 ms between frames gives ~27 frames per attempt.
const GAZE_FIXATION_MS = 500;
const GAZE_DOT_VISIBLE_MS = 2000;
const GAZE_CAPTURE_INTERVAL_MS = 90;

// A dead join-gaze session is replaced locally with a new challenge; a face
// mismatch still kills that session immediately.
const DEAD_SESSION_ERRORS = new Set(["gaze_session_dead", "gaze_attempts_exhausted"]);

const FAILURE_MESSAGES = {
  face_mismatch: "Face did not match the enrolled user",
  face_inconsistent_across_steps: "A different face appeared between dots",
  no_face_detected: "Your face left the frame — keep it in view",
  no_frontal_face: "Face the camera straight on — move only your eyes",
  // Not counted as an attempt: the head was turned too far to judge the eyes.
  face_the_camera: "Face the camera straight on — move only your eyes. That try did not count.",
  multiple_faces_detected: "More than one face in view",
  not_enrolled: "No enrolled face on this account",
  attempts_exhausted: "This gaze check ran out of tries",
  // The previous dot was shown but never answered (a network drop, a tab
  // switch): it counts as a failed dot.
  reveal_abandoned: "That dot was not answered in time",
  gaze_identity_unverified: "The face check could not be completed",
  invalid_timing: "That try could not be timed — check your device clock and try again",
};

function failureMessage(detail) {
  return FAILURE_MESSAGES[detail] || "Not tracked";
}

export default function GazeChallenge({
  onPass,
  onFail,
  dotCount = 3,
  enrollmentSessionId = null,
  // Development calibration run (/enroll/gaze-calibration): every dot is
  // shown once and the run moves on whether it passed or not; after the
  // first Ready, each next dot starts by itself.
  calibration = false,
}) {
  const [phase, setPhase] = useState(PHASE.LOADING);
  const [sessionId, setSessionId] = useState(null);
  const [totalDots, setTotalDots] = useState(dotCount);
  const [index, setIndex] = useState(0);
  const [dot, setDot] = useState(null); // {x,y} in raw-frame convention, each in [-1,1]
  const [result, setResult] = useState(null);
  // Bumped to throw away a dead gaze session and request a fresh one.
  const [challengeRound, setChallengeRound] = useState(0);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const framesRef = useRef([]);
  const timestampsRef = useRef([]);
  const targetShownAtRef = useRef(null);
  const lastCaptureRef = useRef(0);
  const joinFramesRef = useRef([]);
  const lastJoinCaptureRef = useRef(0);
  const capturingRef = useRef(false);
  const animRef = useRef(null);
  const streamRef = useRef(null);

  // One dot attempt at a time: Ready -> reveal -> 1.5 s capture -> ONE verify
  // -> result. attemptBusyRef is the synchronous guard (a second click lands
  // before React re-renders); `revealing` only disables the button.
  const attemptBusyRef = useRef(false);
  const [revealing, setRevealing] = useState(false);
  // Bumped on restart and unmount: a response or timer from an older round
  // (an old gaze session, an unmounted component) is dropped.
  const roundRef = useRef(0);
  const showTimerRef = useRef(null);
  const advanceTimerRef = useRef(null);
  const passedRef = useRef(false);

  const clearAttemptTimers = useCallback(() => {
    clearTimeout(showTimerRef.current);
    clearTimeout(advanceTimerRef.current);
    showTimerRef.current = null;
    advanceTimerRef.current = null;
    capturingRef.current = false;
  }, []);

  useEffect(() => () => {
    roundRef.current += 1;
    clearAttemptTimers();
  }, [clearAttemptTimers]);

  // The caller's handlers are read through refs so this component's effects
  // never re-run just because the parent re-rendered with fresh closures.
  const onPassRef = useRef(onPass);
  const onFailRef = useRef(onFail);
  useEffect(() => { onPassRef.current = onPass; onFailRef.current = onFail; }, [onPass, onFail]);

  /* ── Open the gaze session ── */
  useEffect(() => {
    let cancelled = false;

    const query = new URLSearchParams({ dot_count: String(dotCount) });
    if (enrollmentSessionId) {
      query.set("enrollment_session_id", enrollmentSessionId);
    }

    const url = calibration ? "/enroll/gaze-calibration" : `/enroll/gaze-challenge?${query}`;
    authFetch(url)
      .then(async r => ({ status: r.status, data: await r.json().catch(() => ({})) }))
      .then(({ status, data: d }) => {
        if (cancelled) return;
        if (status === 429) {
          // Too many new gaze sessions for this user (server limit).
          onFailRef.current?.("too_many_attempts");
        } else if (d.session_id && d.dot_count > 0) {
          setSessionId(d.session_id);
          setTotalDots(d.dot_count);
          setPhase(PHASE.READY);
        } else {
          onFailRef.current?.("no_session");
        }
      })
      .catch(() => { if (!cancelled) onFailRef.current?.("network"); });

    return () => { cancelled = true; };
  }, [dotCount, enrollmentSessionId, challengeRound, calibration]);

  /* ── Camera + canvas loop ── */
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
        const canvas = canvasRef.current;
        if (!video || !canvas) return;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();
        const ctx = canvas.getContext("2d");

        const loop = () => {
          if (!mounted) return;
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 480;
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const now = performance.now();
          if (now - lastJoinCaptureRef.current >= 250) {
            try {
              joinFramesRef.current.push(canvas.toDataURL("image/jpeg", 0.7));
              if (joinFramesRef.current.length > 5) joinFramesRef.current.shift();
              lastJoinCaptureRef.current = now;
            } catch (err) {
              console.warn("Could not capture join-verification frame:", err);
            }
          }
          if (capturingRef.current) {
            if (now - lastCaptureRef.current >= GAZE_CAPTURE_INTERVAL_MS) {
              try {
                framesRef.current.push(canvas.toDataURL("image/jpeg", 0.7));
                timestampsRef.current.push(Date.now());
              } catch { /* ignore */ }
              lastCaptureRef.current = now;
            }
          }
          animRef.current = requestAnimationFrame(loop);
        };
        loop();
      } catch (err) {
        console.error("Camera error:", err);
      }
    })();

    return () => {
      mounted = false;
      if (animRef.current) cancelAnimationFrame(animRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, []);

  const advanceOrFinish = useCallback(() => {
    const next = index + 1;
    if (next >= totalDots) {
      // Exactly one hand-off per gaze session: a second call would make the
      // parent run /call/join-verify on an already-claimed session.
      if (passedRef.current) return;
      passedRef.current = true;
      console.log(`[gaze] all ${totalDots} dots passed — gaze step complete`);
      onPassRef.current?.(sessionId, [...joinFramesRef.current]);
    } else {
      console.log(`[gaze] dot ${index} passed — advancing index ${index} -> ${next}`);
      setIndex(next);
      setDot(null);
      setResult(null);
      setPhase(PHASE.READY);
    }
  }, [index, totalDots, sessionId]);

  const submitFrames = useCallback(() => {
    const round = roundRef.current;
    const frames = [...framesRef.current];
    const timestamps = [...timestampsRef.current];
    const targetShownAt = targetShownAtRef.current;
    framesRef.current = [];
    timestampsRef.current = [];
    targetShownAtRef.current = null;
    // Sent only when it splits the capture (fixation frames before, target
    // frames after); otherwise the server falls back to its first frames.
    const timing = (
      Number.isFinite(targetShownAt)
      && timestamps.length > 0
      && timestamps[0] <= targetShownAt
      && targetShownAt <= timestamps[timestamps.length - 1]
    ) ? { target_shown_at: targetShownAt } : {};

    // Frames are captured unmirrored (the canvas pixels drawn from <video>
    // are raw; only the CSS preview is mirrored), so a real frame's base64
    // payload should be tens of thousands of chars. A near-empty capture is
    // a few hundred — this makes that visible without opening devtools.
    const avgLen = frames.length
      ? Math.round(frames.reduce((sum, f) => sum + f.length, 0) / frames.length)
      : 0;
    console.log(`[gaze] POST gaze-verify index=${index} frames=${frames.length} avgBase64Len=${avgLen}`);

    setPhase(PHASE.CHECK);

    authFetch("/enroll/gaze-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, index, frames, timestamps, ...timing }),
    })
      .then(r => r.json())
      .then(data => {
        if (round !== roundRef.current) return;
        const ok = !!data.ok;
        const sequenceLabel = Number.isFinite(data.max_sequences)
          ? `${data.sequence}/${data.max_sequences}`
          : `${data.sequence}`;
        console.log(
          `[gaze] gaze-verify result index=${index} ok=${ok} detail=${data.detail || ""} ` +
          `sequence=${sequenceLabel} sequence_failed=${!!data.sequence_failed} ` +
          `session_dead=${!!data.session_dead}`
        );
        setResult({
          ok,
          detail: (data.session_dead && data.dead_reason) || data.detail || "",
          dead: !!data.session_dead || DEAD_SESSION_ERRORS.has(data.detail),
          // A counted miss ends the sequence: the retry starts again at dot 1
          // with new targets. An uncounted try (face_the_camera) retries this dot.
          restart: !!data.sequence_failed,
          sequencesRemaining: data.sequences_remaining,
        });
        setPhase(PHASE.RESULT);
        if (ok || calibration) {
          // Still busy until the next dot is READY, so Retry/Ready can't race it.
          advanceTimerRef.current = setTimeout(() => {
            advanceTimerRef.current = null;
            if (round !== roundRef.current) return;
            attemptBusyRef.current = false;
            advanceOrFinish();
          }, calibration ? 700 : 1200);
        } else {
          attemptBusyRef.current = false;
        }
      })
      .catch(() => {
        if (round !== roundRef.current) return;
        attemptBusyRef.current = false;
        setResult({ ok: false, detail: "Network error" });
        setPhase(PHASE.RESULT);
      });
  }, [sessionId, index, advanceOrFinish, calibration]);

  // The dot's visibility window ends in a setTimeout, which would otherwise
  // capture whichever submitFrames existed when Ready was pressed.
  const submitFramesRef = useRef(submitFrames);
  useEffect(() => { submitFramesRef.current = submitFrames; }, [submitFrames]);

  const handleReady = useCallback(() => {
    // Exactly one reveal per attempt, however fast or often Ready is clicked.
    if (attemptBusyRef.current || !sessionId) return;
    attemptBusyRef.current = true;
    setRevealing(true);
    const round = roundRef.current;
    const settle = () => {
      attemptBusyRef.current = false;
      setRevealing(false);
    };
    console.log(`[gaze] requesting gaze-reveal index=${index} (dot ${index + 1}/${totalDots})`);
    authFetch(`/enroll/gaze-reveal?session_id=${sessionId}&index=${index}`)
      .then(r => r.json())
      .then(d => {
        if (round !== roundRef.current) return;
        if (DEAD_SESSION_ERRORS.has(d.error)) {
          settle();
          console.warn(`[gaze] session dead at index=${index}: ${d.error} (${d.dead_reason || ""})`);
          // A background face check may have ended the session while this
          // dot was being prepared; its reason is more useful than "dead".
          setResult({ ok: false, detail: d.dead_reason || d.error, dead: true, sequencesRemaining: 0 });
          setPhase(PHASE.RESULT);
          return;
        }
        if (d.error === "gaze_sequence_failed") {
          // The last reveal was never answered: that sequence failed.
          settle();
          console.warn(`[gaze] sequence failed at index=${index}: ${d.reason || ""}`);
          setResult({
            ok: false, detail: d.reason || d.error, dead: false,
            restart: true, sequencesRemaining: d.sequences_remaining,
          });
          setPhase(PHASE.RESULT);
          return;
        }
        if (d.error || d.x == null) {
          settle();
          console.warn(`[gaze] reveal failed for index=${index}:`, d.error || "no target");
          onFailRef.current?.("reveal_failed");
          return;
        }
        console.log(
          `[gaze] revealed dot for index=${index} at (${d.x}, ${d.y})` +
          `${d.repeated ? " (repeat of the outstanding reveal)" : ""}`
        );
        setRevealing(false);
        // Fixation first: the dot starts at the centre, where the eyes are.
        setDot({ x: 0, y: 0, fixation: true });

        framesRef.current = [];
        timestampsRef.current = [];
        targetShownAtRef.current = null;
        lastCaptureRef.current = 0;
        capturingRef.current = true;
        setPhase(PHASE.SHOW);

        // attemptBusyRef stays set: the verify response clears it.
        clearTimeout(showTimerRef.current);
        showTimerRef.current = setTimeout(() => {
          if (round !== roundRef.current) return;
          setDot({ x: d.x, y: d.y });
          targetShownAtRef.current = Date.now();
          showTimerRef.current = setTimeout(() => {
            showTimerRef.current = null;
            capturingRef.current = false;
            if (round !== roundRef.current) return;
            submitFramesRef.current();
          }, GAZE_DOT_VISIBLE_MS);
        }, GAZE_FIXATION_MS);
      })
      .catch(() => {
        if (round !== roundRef.current) return;
        settle();
        onFailRef.current?.("network");
      });
  }, [sessionId, index, totalDots]);

  // Calibration: after the first Ready, each next dot starts by itself.
  useEffect(() => {
    if (!calibration || phase !== PHASE.READY || index === 0 || !sessionId) return undefined;
    const timer = setTimeout(() => handleReady(), 600);
    return () => clearTimeout(timer);
  }, [calibration, phase, index, sessionId, handleReady]);

  // Explicit retry only: the user must press the button, so a failed dot
  // never auto-reposts. After a failed sequence the retry is a fresh
  // sequence from dot 1 (the server reset every dot); after an uncounted
  // try it is the SAME dot again.
  const handleRetry = () => {
    if (attemptBusyRef.current) return;
    const restart = !!result?.restart;
    console.log(`[gaze] explicit retry requested: ${restart ? "new sequence from index=0" : `index=${index}`}`);
    if (restart) {
      setIndex(0);
      setDot(null);
    }
    setResult(null);
    setPhase(PHASE.READY);
  };

  // A dead session restarts from dot 1 on a new server session. Anything
  // still in flight for the old session is dropped (new round).
  const handleRestart = () => {
    console.log("[gaze] gaze session dead — requesting a new challenge");
    roundRef.current += 1;
    clearAttemptTimers();
    attemptBusyRef.current = false;
    passedRef.current = false;
    setRevealing(false);
    setSessionId(null);
    setIndex(0);
    setDot(null);
    setResult(null);
    setPhase(PHASE.LOADING);
    setChallengeRound((n) => n + 1);
  };

  return (
    <div className="gz">
      <style>{gazeStyles}</style>

      <div className="gz-cam">
        <canvas ref={canvasRef} />
        <video ref={videoRef} style={{ display: "none" }} playsInline muted autoPlay />
        <div className="gz-camlabel"><div className="gz-livedot" />Live camera</div>
        <div className="gz-guide" aria-hidden="true" />

        {/*
          The dot is a SIBLING of <canvas>, so it is NOT affected by the
          canvas's own transform: scaleX(-1) — its left/top percentages are
          plain DOM coordinates, i.e. exactly what the user sees.

          The backend's (x, y) is in RAW, UNMIRRORED capture-frame space:
          x=-1 means "toward image-left" in the actual camera frame. Because
          the preview mirrors that frame for a natural self-view, a raw
          image-left point is what appears on the user's SCREEN-RIGHT — so
          screen_x = -raw_x. y is unaffected (no vertical mirroring).
        */}
        {dot && phase !== PHASE.READY && (
          <div
            className="gz-dot"
            style={{
              left: `${((-dot.x + 1) / 2) * 100}%`,
              top: `${((dot.y + 1) / 2) * 100}%`,
            }}
          />
        )}
      </div>

      <div className="gz-card">
        <div className="gz-label">
          {phase === PHASE.LOADING ? "Gaze check" : `Gaze check ${index + 1} of ${totalDots}`}
        </div>
        {phase !== PHASE.LOADING && (
          <div className="gz-progress" aria-hidden="true">
            {Array.from({ length: totalDots }, (_, i) => (
              <span
                key={i}
                className={i < index || (i === index && result?.ok) ? "done" : i === index ? "current" : ""}
              />
            ))}
          </div>
        )}
        <div className="gz-title">Follow the dot</div>

        {phase === PHASE.LOADING && (
          <div className="gz-wait">
            <div className="gz-spinner" />
            <div className="gz-sub">Preparing gaze check…</div>
          </div>
        )}

        {phase === PHASE.READY && (
          <>
            <div className="gz-instruction">Follow the dot with your eyes — keep your head still.</div>
            <button className="gz-ready" onClick={handleReady} disabled={revealing}>Ready</button>
          </>
        )}

        {phase === PHASE.SHOW && (
          <div className="gz-wait"><div className="gz-sub">Look at the dot…</div></div>
        )}

        {phase === PHASE.CHECK && (
          <div className="gz-wait"><div className="gz-spinner" /><div className="gz-sub">Checking…</div></div>
        )}

        {phase === PHASE.RESULT && result && (
          <>
            <div className="gz-result">
              <div className={`gz-icon ${result.ok ? "ok" : "bad"}`}>
                {result.ok ? <CheckIcon size={18} strokeWidth={2.25} /> : <CloseIcon size={18} strokeWidth={2.25} />}
              </div>
              <div className={`gz-msg ${result.ok ? "ok" : "bad"}`}>
                {result.ok
                  ? "Tracked!"
                  : calibration
                    ? `${failureMessage(result.detail)} — logged, moving on`
                    : result.dead
                    ? `${failureMessage(result.detail)} — this check has ended`
                    : result.restart && Number.isFinite(result.sequencesRemaining)
                      ? `${failureMessage(result.detail)} — ${result.sequencesRemaining} ` +
                        `${result.sequencesRemaining === 1 ? "try" : "tries"} left. ` +
                        "The next try starts again from dot 1 with new dots."
                      : result.restart
                        ? `${failureMessage(result.detail)} — the next try starts again from dot 1`
                        : result.detail === "face_the_camera"
                          ? failureMessage(result.detail)
                          : `${failureMessage(result.detail)} — you can retry`}
              </div>
            </div>
            {!result.ok && !calibration && (
              <div className="gz-actions">
                {result.dead
                  ? <button className="gz-retry" onClick={handleRestart}>Start a new check</button>
                  : <button className="gz-retry" onClick={handleRetry}>
                      {result.restart ? "Start again from dot 1" : "Retry"}
                    </button>}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

GazeChallenge.propTypes = {
  onPass: PropTypes.func.isRequired,
  onFail: PropTypes.func,
  dotCount: PropTypes.number,
  enrollmentSessionId: PropTypes.string,
};
