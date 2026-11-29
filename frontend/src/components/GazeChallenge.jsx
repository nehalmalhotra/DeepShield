import { useState, useEffect, useRef, useCallback } from "react";
import PropTypes from "prop-types";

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
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600&display=swap');

  .gz { display: flex; flex-direction: column; align-items: center;
        flex: 1; min-height: 0; gap: 14px; width: 100%;
        font-family: 'Crimson Pro', Georgia, serif; }

  /* Fixed 4:3 box (matches the 640x480 capture) that fills whatever vertical
     space the flex column has left, capped so it can never push the card
     below off-screen. aspect-ratio + width:auto derive the width FROM the
     resolved height, so the preview is never distorted. */
  .gz-cam {
    background: rgba(13,21,36,0.9); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; overflow: hidden; position: relative;
    flex: 1 1 0; min-height: 0; width: auto;
    max-width: min(720px, 92vw); max-height: 60vh;
    aspect-ratio: 4 / 3; margin: 0 auto;
  }
  .gz-cam canvas {
    width: 100%; height: 100%; display: block; border-radius: 14px;
    object-fit: cover; transform: scaleX(-1);
  }
  .gz-camlabel {
    position: absolute; top: 12px; left: 12px; display: flex; align-items: center;
    gap: 6px; background: rgba(0,0,0,.55); border: 1px solid rgba(255,255,255,.1);
    border-radius: 20px; padding: 4px 12px; font-size: 11px; letter-spacing: .1em;
    text-transform: uppercase; color: #00bcd4;
  }
  .gz-livedot { width: 6px; height: 6px; border-radius: 50%; background: #00e676;
                animation: gzblink 1.4s infinite; }
  @keyframes gzblink { 0%,100%{opacity:1} 50%{opacity:.3} }

  .gz-card {
    flex: 0 0 auto; width: 100%; max-width: 480px;
    background: rgba(13,21,36,0.9); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; padding: 28px 24px; text-align: center;
  }
  .gz-label { font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
              color: #00bcd4; margin-bottom: 10px; }
  .gz-title { font-family: 'Cinzel', serif; font-size: 20px; color: #fff;
              line-height: 1.3; margin-bottom: 12px; }
  .gz-instruction { font-size: 14px; color: #7a8fa8; line-height: 1.6;
                    margin-bottom: 18px; font-weight: 300; }
  .gz-sub { font-size: 13px; color: #7a8fa8; }

  .gz-ready {
    display: inline-flex; align-items: center; gap: 8px; padding: 13px 32px;
    border: none; border-radius: 8px; cursor: pointer; font-family: 'Cinzel', serif;
    font-size: 14px; font-weight: 600; letter-spacing: .08em; transition: all .2s;
    background: #00bcd4; color: #020d14;
  }
  .gz-ready:hover:not(:disabled) { background: #00e5ff; box-shadow: 0 6px 24px rgba(0,188,212,.4); transform: translateY(-1px); }
  .gz-ready:disabled { opacity: .4; cursor: not-allowed; transform: none; }

  .gz-retry {
    display: inline-flex; align-items: center; gap: 6px; padding: 10px 24px;
    border: 1px solid #e53935; border-radius: 8px; background: transparent;
    color: #e53935; cursor: pointer; font-family: 'Cinzel', serif; font-size: 13px;
    font-weight: 600; letter-spacing: .06em; transition: all .2s;
  }
  .gz-retry:hover { background: rgba(229,57,53,.1); }

  .gz-result { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 16px 0; }
  .gz-result .gz-icon { font-size: 36px; }
  .gz-result .gz-msg { font-size: 16px; font-weight: 400; }

  .gz-spinner { width: 32px; height: 32px; border: 3px solid #3d5068;
                border-top-color: #00bcd4; border-radius: 50%;
                animation: gzspin .8s linear infinite; margin: 0 auto 12px; }
  @keyframes gzspin { to { transform: rotate(360deg); } }

  .gz-dot {
    position: absolute; width: clamp(22px, 4.5vw, 36px); height: clamp(22px, 4.5vw, 36px);
    border-radius: 50%; background: #00bcd4; border: 3px solid #fff;
    box-shadow: 0 0 24px 8px rgba(0,188,212,.85);
    transform: translate(-50%, -50%);
    transition: left .45s cubic-bezier(.4,0,.2,1), top .45s cubic-bezier(.4,0,.2,1);
    z-index: 5; pointer-events: none;
  }
  .gz-dot::after {
    content: ''; position: absolute; inset: -9px; border-radius: 50%;
    border: 2px solid rgba(0,188,212,.5); animation: gzpulse 1.2s ease-out infinite;
  }
  @keyframes gzpulse { 0%{ transform:scale(.6); opacity:1; } 100%{ transform:scale(1.8); opacity:0; } }
`;

const PHASE = { LOADING: "loading", READY: "ready", SHOW: "show", CHECK: "check", RESULT: "result" };
const GAZE_DOT_VISIBLE_MS = 1500;

// A dead join-gaze session is replaced locally with a new challenge; a face
// mismatch still kills that session immediately.
const DEAD_SESSION_ERRORS = new Set(["gaze_session_dead", "gaze_attempts_exhausted"]);

const FAILURE_MESSAGES = {
  face_mismatch: "Face did not match the enrolled user",
  face_inconsistent_across_steps: "A different face appeared between dots",
  no_face_detected: "Your face left the frame — keep it in view",
  no_frontal_face: "Face the camera straight on — move only your eyes",
  multiple_faces_detected: "More than one face in view",
  not_enrolled: "No enrolled face on this account",
  attempts_exhausted: "This gaze check ran out of attempts",
  gaze_identity_unverified: "The face check could not be completed",
};

function failureMessage(detail) {
  return FAILURE_MESSAGES[detail] || "Not tracked";
}

const authHeaders = () => ({
  Authorization: `Bearer ${localStorage.getItem("ds_token") || ""}`,
});

export default function GazeChallenge({
  onPass,
  onFail,
  dotCount = 3,
  enrollmentSessionId = null,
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

    fetch(`/enroll/gaze-challenge?${query}`, { headers: authHeaders() })
      .then(r => r.json())
      .then(d => {
        if (cancelled) return;
        if (d.session_id && d.dot_count > 0) {
          setSessionId(d.session_id);
          setTotalDots(d.dot_count);
          setPhase(PHASE.READY);
        } else {
          onFailRef.current?.("no_session");
        }
      })
      .catch(() => { if (!cancelled) onFailRef.current?.("network"); });

    return () => { cancelled = true; };
  }, [dotCount, enrollmentSessionId, challengeRound]);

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
            if (now - lastCaptureRef.current > 140) {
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
    framesRef.current = [];
    timestampsRef.current = [];

    // Frames are captured unmirrored (the canvas pixels drawn from <video>
    // are raw; only the CSS preview is mirrored), so a real frame's base64
    // payload should be tens of thousands of chars. A near-empty capture is
    // a few hundred — this makes that visible without opening devtools.
    const avgLen = frames.length
      ? Math.round(frames.reduce((sum, f) => sum + f.length, 0) / frames.length)
      : 0;
    console.log(`[gaze] POST gaze-verify index=${index} frames=${frames.length} avgBase64Len=${avgLen}`);

    setPhase(PHASE.CHECK);

    fetch("/enroll/gaze-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ session_id: sessionId, index, frames, timestamps }),
    })
      .then(r => r.json())
      .then(data => {
        if (round !== roundRef.current) return;
        const ok = !!data.ok;
        const attemptLabel = Number.isFinite(data.max_attempts)
          ? `${data.attempt}/${data.max_attempts}`
          : `${data.attempt}`;
        console.log(
          `[gaze] gaze-verify result index=${index} ok=${ok} detail=${data.detail || ""} ` +
          `attempt=${attemptLabel} session_dead=${!!data.session_dead}`
        );
        setResult({
          ok,
          detail: (data.session_dead && data.dead_reason) || data.detail || "",
          dead: !!data.session_dead || DEAD_SESSION_ERRORS.has(data.detail),
          attemptsRemaining: data.attempts_remaining,
        });
        setPhase(PHASE.RESULT);
        if (ok) {
          // Still busy until the next dot is READY, so Retry/Ready can't race it.
          advanceTimerRef.current = setTimeout(() => {
            advanceTimerRef.current = null;
            if (round !== roundRef.current) return;
            attemptBusyRef.current = false;
            advanceOrFinish();
          }, 1200);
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
  }, [sessionId, index, advanceOrFinish]);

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
    fetch(`/enroll/gaze-reveal?session_id=${sessionId}&index=${index}`, { headers: authHeaders() })
      .then(r => r.json())
      .then(d => {
        if (round !== roundRef.current) return;
        if (DEAD_SESSION_ERRORS.has(d.error)) {
          settle();
          console.warn(`[gaze] session dead at index=${index}: ${d.error} (${d.dead_reason || ""})`);
          // A background face check may have ended the session while this
          // dot was being prepared; its reason is more useful than "dead".
          setResult({ ok: false, detail: d.dead_reason || d.error, dead: true, attemptsRemaining: 0 });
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
        setDot({ x: d.x, y: d.y });

        framesRef.current = [];
        timestampsRef.current = [];
        lastCaptureRef.current = 0;
        capturingRef.current = true;
        setPhase(PHASE.SHOW);

        // attemptBusyRef stays set: the verify response clears it.
        clearTimeout(showTimerRef.current);
        showTimerRef.current = setTimeout(() => {
          showTimerRef.current = null;
          capturingRef.current = false;
          if (round !== roundRef.current) return;
          submitFramesRef.current();
        }, GAZE_DOT_VISIBLE_MS);
      })
      .catch(() => {
        if (round !== roundRef.current) return;
        settle();
        onFailRef.current?.("network");
      });
  }, [sessionId, index, totalDots]);

  // Explicit retry only: the user must press the button, so a failed dot
  // never auto-reposts. Re-enters READY at the SAME index (no increment).
  const handleRetry = () => {
    if (attemptBusyRef.current) return;
    console.log(`[gaze] explicit retry requested for index=${index}`);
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
        <div className="gz-camlabel"><div className="gz-livedot" />Live Camera</div>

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
          {phase === PHASE.LOADING ? "Gaze Check" : `Gaze Check ${index + 1} of ${totalDots}`}
        </div>
        <div className="gz-title">Follow the Dot</div>

        {phase === PHASE.LOADING && (
          <div style={{ padding: "20px 0" }}>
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
          <div style={{ padding: "20px 0" }}><div className="gz-sub">Look at the dot…</div></div>
        )}

        {phase === PHASE.CHECK && (
          <div style={{ padding: "20px 0" }}><div className="gz-spinner" /><div className="gz-sub">Checking…</div></div>
        )}

        {phase === PHASE.RESULT && result && (
          <div className="gz-result">
            <div className="gz-icon" style={{ color: result.ok ? "#00e676" : "#e53935" }}>{result.ok ? "✓" : "✗"}</div>
            <div className="gz-msg" style={{ color: result.ok ? "#00e676" : "#e53935" }}>
              {result.ok
                ? "Tracked!"
                : result.dead
                  ? `${failureMessage(result.detail)} — this check has ended`
                  : Number.isFinite(result.attemptsRemaining)
                    ? `${failureMessage(result.detail)} — ${result.attemptsRemaining} attempt` +
                      `${result.attemptsRemaining === 1 ? "" : "s"} left`
                    : `${failureMessage(result.detail)} — you can retry`}
            </div>
            {!result.ok && (
              <div style={{ marginTop: 12 }}>
                {result.dead
                  ? <button className="gz-retry" onClick={handleRestart}>Start a new check</button>
                  : <button className="gz-retry" onClick={handleRetry}>Retry</button>}
              </div>
            )}
          </div>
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
