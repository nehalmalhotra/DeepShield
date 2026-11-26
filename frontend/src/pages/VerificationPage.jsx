import { useState, useEffect, useRef, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import { promptDuration } from "../utils/promptLabels";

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
  .consent { display: flex; gap: 10px; align-items: flex-start; text-align: left; font-size: 14px; color: var(--muted); line-height: 1.6; margin: -12px 0 24px; cursor: pointer; }
  .consent input { margin-top: 4px; accent-color: var(--cyan); }
  .consent-error { color: #e53935; font-size: 13px; margin: -12px 0 18px; }
  .consent-wait { padding: 40px; text-align: center; color: var(--muted); }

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

const PHASE = {
  INTRO: "intro", INSTRUCTIONS: "instructions", COUNTDOWN: "countdown", REVEAL: "reveal",
  CAPTURING: "capturing", CHECKING: "checking", RESULT: "result", DONE: "done",
};

// Dots to follow before the action prompts. The gaze step itself lives in
// <GazeChallenge>, which owns its own camera, gaze session and dot overlay.
const GAZE_DOT_COUNT = 3;

export default function VerificationPage() {
  const navigate = useNavigate();
  const token = typeof window !== "undefined" ? localStorage.getItem("ds_token") : null;

  const [sessionId, setSessionId] = useState(null);
  const [prompts, setPrompts] = useState([]);
  const [loading, setLoading] = useState(true);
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
  const [revealDirection, setRevealDirection] = useState(null);
  const [revealShownAt, setRevealShownAt] = useState(null);
  const [sessionIntegrity, setSessionIntegrity] = useState(null);

  // stage gates which card renders: the gaze dots run first, then the
  // existing random action prompts. Falls open to "actions" if the gaze
  // challenge never loads, so a backend hiccup here doesn't block enrollment.
  const [stage, setStage] = useState("gaze");

  // Consent comes first: nothing camera-related (gaze step included) starts
  // until the server has recorded consent for this enrollment session.
  const [consentChecked, setConsentChecked] = useState(false);
  const [consented, setConsented] = useState(false);
  const [consentError, setConsentError] = useState("");

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const framesRef = useRef([]);
  const timestampsRef = useRef([]);
  const lastCaptureRef = useRef(0);
  const animRef = useRef(null);
  const streamRef = useRef(null);
  const capturingRef = useRef(false);

  const authHeaders = () => ({
    Authorization: `Bearer ${localStorage.getItem("ds_token") || ""}`,
  });

  // Monitor capture (1 low-res frame/sec, rolling buffer)
  const monitorActive = useRef(false);
  const monitorFramesRef = useRef([]);
  const monitorTimestampsRef = useRef([]);
  const monitorIntervalRef = useRef(null);
  const monitorCanvasRef = useRef(null);

  /* ── Fetch challenge ── */
  useEffect(() => {
    if (!token) {
      navigate("/login", { replace: true });
      return;
    }

    fetch("/enroll/challenge", { headers: authHeaders() })
      .then(r => r.json())
      .then(d => {
        if (d.detail === "missing_token" || d.detail === "invalid_token" || d.detail === "token_expired") {
          navigate("/login", { replace: true });
          return;
        }
        setSessionId(d.session_id || null);
        setPrompts(d.prompts || []);
      })
      .catch(() => setPrompts([]))
      .finally(() => setLoading(false));
  }, [navigate, token]);

  /* ── Camera + canvas loop (action prompts only — the gaze step runs its
        own camera inside <GazeChallenge>, so only one stream is ever live) ── */
  useEffect(() => {
    if (stage !== "actions") return;
    let mounted = true;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
        streamRef.current = stream;
        if (!mounted) return;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();
        const ctx = canvas.getContext("2d");

        // Create off-screen canvas for monitor captures
        const mCanvas = document.createElement("canvas");
        mCanvas.width = 320; mCanvas.height = 240;
        monitorCanvasRef.current = mCanvas;

        const loop = () => {
          if (!mounted) return;
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 480;
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          if (capturingRef.current) {
            const now = performance.now();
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
      } catch (err) { console.error("Camera error:", err); }
    })();
    return () => {
      mounted = false;
      if (animRef.current) cancelAnimationFrame(animRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, [stage]);

  /* ── Monitor capture interval (1/sec while active) ── */
  useEffect(() => {
    if (!monitorActive.current) return;
    const id = setInterval(() => {
      const video = videoRef.current;
      const mCanvas = monitorCanvasRef.current;
      if (!video || !mCanvas || video.readyState < 2) return;
      const ctx = mCanvas.getContext("2d");
      mCanvas.width = 320;
      mCanvas.height = Math.round(320 * (video.videoHeight || 480) / (video.videoWidth || 640));
      ctx.drawImage(video, 0, 0, mCanvas.width, mCanvas.height);
      try {
        monitorFramesRef.current.push(mCanvas.toDataURL("image/jpeg", 0.5));
        monitorTimestampsRef.current.push(Date.now());
      } catch { /* ignore */ }
    }, 1000);
    monitorIntervalRef.current = id;
    return () => clearInterval(id);
  });

  /* ── 3-2-1 countdown ── */
  useEffect(() => {
    if (phase !== PHASE.COUNTDOWN) return;
    if (countdownVal <= 0) {
      const startCapture = () => {
        framesRef.current = [];
        timestampsRef.current = [];
        lastCaptureRef.current = 0;
        capturingRef.current = true;
        setCaptureTimer(promptDuration(prompts[index]));
        setPhase(PHASE.CAPTURING);
      };

      fetch(`/enroll/reveal?session_id=${sessionId}&index=${index}`, { headers: authHeaders() })
          .then(r => r.json())
          .then(d => {
            if (d.error) {
              startCapture();
            } else if (d.param) {
              setRevealDirection(d.param);
              setRevealShownAt(Date.now());
              setPhase(PHASE.REVEAL);
              setTimeout(startCapture, 1500);
            } else {
              setRevealShownAt(d.revealed_at || Date.now());
              startCapture();
            }
          })
          .catch(startCapture);
      return;
    }
    const id = setTimeout(() => setCountdownVal(v => v - 1), 1000);
    return () => clearTimeout(id);
  }, [phase, countdownVal, index, sessionId, prompts]);

  /* ── Capture timer ── */
  useEffect(() => {
    if (phase !== PHASE.CAPTURING) return;
    if (captureTimer <= 0) {
      capturingRef.current = false;
      submitFrames();
      return;
    }
    const id = setTimeout(() => setCaptureTimer(v => v - 1), 1000);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, captureTimer]);

  const submitFrames = useCallback(() => {
    const key = prompts[index]?.instruction || "Liveness challenge";
    const frames = [...framesRef.current];
    const timestamps = [...timestampsRef.current];
    framesRef.current = []; timestampsRef.current = [];

    // Gather monitor frames since last submit
    const monFrames = [...monitorFramesRef.current];
    const monTs = [...monitorTimestampsRef.current];
    monitorFramesRef.current = []; monitorTimestampsRef.current = [];

    setPhase(PHASE.CHECKING);

    const body = {
      frames, timestamps,
      session_id: sessionId,
      prompt_index: index,
      monitor_frames: monFrames,
      monitor_timestamps: monTs,
      reveal_shown_at: revealShownAt,
    };

    fetch("/enroll/verify-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(body),
    })
      .then(r => r.json())
      .then(data => {
        const ok = !!data.ok;
        setLastResult({ ok, detail: data.detail || "" });
        // Update the ref synchronously (source of truth for finalization)
        // alongside the state (source of truth for rendering) — see the
        // resultsRef declaration above for why the ref is what
        // advanceOrFinish() must read from.
        resultsRef.current = [...resultsRef.current, { prompt: key, ok }];
        setResults(resultsRef.current);
        if (data.session) setSessionIntegrity(data.session);
        setPhase(PHASE.RESULT);
        if (ok) setTimeout(() => advanceOrFinish(), 1500);
      })
      .catch(() => {
        resultsRef.current = [...resultsRef.current, { prompt: key, ok: false }];
        setLastResult({ ok: false, detail: "Network error" });
        setResults(resultsRef.current);
        setPhase(PHASE.RESULT);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, prompts, sessionId, revealShownAt]);

  const advanceOrFinish = useCallback(() => {
    const nextIndex = index + 1;
    if (nextIndex >= prompts.length) {
      setPhase(PHASE.DONE);
      setTimeout(() => {
        // Read from the ref, not the `results` state closure — see the
        // resultsRef declaration for why the state variable can be one
        // render behind on the final prompt.
        const allResults = resultsRef.current;
        const passed = allResults.filter(r => r.ok).length;

        if (allResults.length !== prompts.length) {
          // Should be structurally impossible (advanceOrFinish only ever
          // runs after a result was just recorded for the current index,
          // or after a Skip of an already-recorded failure), but log
          // loudly rather than silently shipping a mismatched profile.
          console.warn(
            `[verify] results count (${allResults.length}) does not match prompt count (${prompts.length}) before navigating to /profile`,
            allResults
          );
        }
        console.log("[verify] finalized results before navigating to /profile:", allResults);

        navigate("/profile", { state: { total: prompts.length, passed, prompts: allResults, session: sessionIntegrity } });
      }, 1500);
    } else {
      setIndex(nextIndex);
      setRevealDirection(null);
      setRevealShownAt(null);
      setPhase(PHASE.INSTRUCTIONS);
      setLastResult(null);
    }
  }, [index, prompts, navigate, sessionIntegrity]);

  const handleReady = () => { setCountdownVal(3); setPhase(PHASE.COUNTDOWN); };
  const handleRetry = () => {
    resultsRef.current = resultsRef.current.slice(0, -1);
    setResults(resultsRef.current);
    setLastResult(null);
    setPhase(PHASE.INSTRUCTIONS);
  };
  const handleSkip = () => { advanceOrFinish(); };

  // Dismisses the intro overlay. The gaze stage is already mounted behind it
  // (camera + gaze session open at page load, as before), so this only has to
  // leave the INTRO phase; <GazeChallenge> hands over to the action prompts.
  const handleStartVerification = () => {
    if (!sessionId || !consentChecked) return;
    setConsentError("");
    fetch("/enroll/consent", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, consent: true }),
    })
      .then(async (r) => {
        const d = await r.json().catch(() => ({}));
        if (!r.ok || !d.ok) throw new Error(d.detail || "consent_failed");
        setConsented(true);
        monitorActive.current = true;
        setPhase(PHASE.INSTRUCTIONS);
      })
      .catch(() => setConsentError("Could not record your consent. Please try again."));
  };

  const startActionPrompts = useCallback(() => {
    setStage("actions");
    setPhase(PHASE.INSTRUCTIONS);
  }, []);

  // Enrollment discards the gaze session id: here the dots only have to be
  // followed. It is /call/join-verify (not /enroll/*) that later takes a
  // passed gaze session as its gate.
  const handleGazePass = useCallback(() => startActionPrompts(), [startActionPrompts]);

  // Fail open, exactly as before: a gaze step that cannot run must not block
  // enrollment, so fall straight through to the action prompts.
  const handleGazeFail = useCallback((reason) => {
    console.warn(`[gaze] gaze step unavailable (${reason}) — falling through to action prompts`);
    startActionPrompts();
  }, [startActionPrompts]);

  /* ─── Render ── */
  if (loading) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading">Preparing liveness check…</div></div>);
  if (!prompts.length) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading" style={{ color: "#e53935" }}>No prompts available — is the backend running?</div></div>);

  const currentPrompt = prompts[index] || {};
  const currentLabel = currentPrompt.instruction || "Liveness challenge";
  const instruction = { title: currentLabel, text: "Perform the action clearly while facing the camera." };
  const passed = results.filter(r => r.ok).length;

  return (
    <div className={`vp ${stage === "gaze" ? "vp--gaze" : ""}`}>
      <style>{styles}</style>
      <NavBar />

      {phase === PHASE.INTRO && (
        <div className="overlay">
          <div className="overlay-card">
            <h2>How verification works</h2>
            <p>First, follow a dot around the screen with your eyes. Then you'll get 3 quick challenges — read each instruction and perform the actions clearly while facing the camera. Good lighting helps.</p>
            <label className="consent">
              <input
                type="checkbox"
                checked={consentChecked}
                onChange={(e) => setConsentChecked(e.target.checked)}
              />
              <span>
                I consent to DeepShield using my camera to check liveness and
                storing a face template (a list of numbers, not a photo) of my
                face to verify me on later calls.
              </span>
            </label>
            {consentError && <div className="consent-error">{consentError}</div>}
            <button
              className="start-btn"
              onClick={handleStartVerification}
              disabled={!consentChecked || !sessionId}
            >
              Start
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
          {stage === "gaze" && !consented ? (
            <div className="consent-wait">Waiting for consent…</div>
          ) : stage === "gaze" ? (
            <GazeChallenge
              dotCount={GAZE_DOT_COUNT}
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
                <p style={{ color: "var(--muted)", fontSize: 15 }}>{passed} / {prompts.length} checks passed. Redirecting…</p>
              </div>
            ) : (
              <div className="prompt-card">
                <div className="prompt-label">Step {index + 1} of {prompts.length}</div>
                <div className="prompt-text">{currentLabel}</div>

                {phase === PHASE.INSTRUCTIONS && (
                  <>
                    <div className="prompt-instruction"><strong>{instruction.title}</strong><br />{instruction.text}</div>
                    <button className="ready-btn" onClick={handleReady}>Ready</button>
                  </>
                )}

                {phase === PHASE.COUNTDOWN && (<><div className="countdown">{countdownVal}</div><div className="countdown-sub">Get ready…</div></>)}

                {phase === PHASE.REVEAL && revealDirection && (
                  <div style={{ padding: "16px 0" }}>
                    <div className="direction-reveal">
                      {revealDirection === "left" ? "← YOUR LEFT" : "YOUR RIGHT →"}
                    </div>
                    <div className="countdown-sub">Turn now!</div>
                  </div>
                )}

                {phase === PHASE.CAPTURING && (<><div className="countdown">{captureTimer}</div><div className="countdown-sub">Perform the action now</div></>)}

                {phase === PHASE.CHECKING && (<div style={{ padding: "20px 0" }}><div className="spinner" /><div className="countdown-sub">Checking…</div></div>)}

                {phase === PHASE.RESULT && lastResult && (
                  <div className="result-inline">
                    <div className="icon" style={{ color: lastResult.ok ? "var(--green)" : "var(--red)" }}>{lastResult.ok ? "✓" : "✗"}</div>
                    <div className="msg" style={{ color: lastResult.ok ? "var(--green)" : "var(--red)" }}>{lastResult.ok ? "Passed!" : "Not detected — try again"}</div>
                    {lastResult.detail && !lastResult.ok && <div className="detail">{lastResult.detail}</div>}
                    {!lastResult.ok && (
                      <div style={{ marginTop: 12 }}>
                        <button className="retry-btn" onClick={handleRetry}>Retry</button>
                        <button className="skip-btn" onClick={handleSkip}>Skip</button>
                      </div>
                    )}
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
