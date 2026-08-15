import { useState, useEffect, useRef, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import { getInstruction } from "../utils/promptInstructions";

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

const PROMPT_LABELS = {
  blink_smile: "Blink, then smile", blink_turn_left: "Blink and turn left", blink_turn_right: "Blink and turn right",
  blink_turn: "Blink and turn", blink_nod: "Blink and nod",
  smile_turn_left: "Smile and turn left", smile_turn_right: "Smile and turn right", smile_turn: "Smile and turn", smile_nod: "Smile and nod",
  nod_turn_left: "Nod and turn left", nod_turn_right: "Nod and turn right", nod_turn: "Nod and turn",
  raise_eyebrows_left: "Raise eyebrows (left)", raise_eyebrows_right: "Raise eyebrows (right)",
  raise_eyebrows_smile: "Raise eyebrows and smile", raise_eyebrows_nod: "Raise eyebrows and nod", raise_eyebrows_blink: "Raise eyebrows and blink",
  open_mouth_blink: "Open mouth and blink", open_mouth_smile: "Open mouth and smile",
  open_mouth_turn_left: "Open mouth and turn left", open_mouth_turn_right: "Open mouth and turn right", open_mouth_turn: "Open mouth and turn", open_mouth_nod: "Open mouth and nod",
  nod_smile_together: "Nod and smile together", blink_smile_together: "Blink and smile together",
  raise_eyebrows_smile_together: "Raise eyebrows and smile together", nod_open_mouth_together: "Nod and open mouth together",
  blink_open_mouth_together: "Blink and open mouth together", raise_eyebrows_open_mouth_together: "Raise eyebrows and open mouth",
  blink_raise_eyebrows_together: "Blink and raise eyebrows together",
  smile_hold_2sec: "Smile and hold for 2 seconds", blink_hold_3sec: "Blink continuously for 3 seconds",
  move_closer: "Move closer to the camera", continuous_blink_5sec: "Continuously blink for 5 seconds", slow_smile: "Smile slowly",
};

function promptDuration(key = "") {
  if (key.includes("2sec")) return 2;
  if (key.includes("3sec")) return 3;
  if (key.includes("5sec")) return 5;
  if (key.includes("hold")) return 3;
  return 5;
}

const PHASE = {
  INTRO: "intro", INSTRUCTIONS: "instructions", COUNTDOWN: "countdown", REVEAL: "reveal",
  CAPTURING: "capturing", CHECKING: "checking", RESULT: "result", DONE: "done",
  // Gaze-following ("look at the dot") phase — runs before the action prompts.
  GAZE_READY: "gaze_ready", GAZE_SHOW: "gaze_show", GAZE_CHECK: "gaze_check", GAZE_RESULT: "gaze_result",
};

const GAZE_DOT_VISIBLE_MS = 1500;

export default function VerificationPage() {
  const navigate = useNavigate();
  const aadhaar = typeof window !== "undefined" ? localStorage.getItem("ds_aadhaar") : null;

  const [sessionId, setSessionId] = useState(null);
  const [clientPrompts, setClientPrompts] = useState([]);
  const [prompts, setPrompts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [index, setIndex] = useState(0);
  const [phase, setPhase] = useState(PHASE.INTRO);
  const [countdownVal, setCountdownVal] = useState(0);
  const [captureTimer, setCaptureTimer] = useState(0);
  const [results, setResults] = useState([]);
  const [lastResult, setLastResult] = useState(null);
  const [revealDirection, setRevealDirection] = useState(null);
  const [revealShownAt, setRevealShownAt] = useState(null);
  const [sessionIntegrity, setSessionIntegrity] = useState(null);

  // ── Gaze-following ("look at the dot") phase state ──
  // stage gates which card renders: the gaze dots run first, then the
  // existing random action prompts. Falls open to "actions" if the gaze
  // challenge never loads, so a backend hiccup here doesn't block enrollment.
  const [stage, setStage] = useState("gaze");
  const [gazeSessionId, setGazeSessionId] = useState(null);
  const [gazeDotCount, setGazeDotCount] = useState(0);
  const [gazeIndex, setGazeIndex] = useState(0);
  const [gazeDot, setGazeDot] = useState(null); // {x,y} in backend/raw-frame convention, each in [-1,1]
  const [gazeResult, setGazeResult] = useState(null);
  const gazeShownAtRef = useRef(null);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const framesRef = useRef([]);
  const timestampsRef = useRef([]);
  const lastCaptureRef = useRef(0);
  const animRef = useRef(null);
  const streamRef = useRef(null);
  const capturingRef = useRef(false);

  // Monitor capture (1 low-res frame/sec, rolling buffer)
  const monitorActive = useRef(false);
  const monitorFramesRef = useRef([]);
  const monitorTimestampsRef = useRef([]);
  const monitorIntervalRef = useRef(null);
  const monitorCanvasRef = useRef(null);

  /* ── Fetch challenge ── */
  useEffect(() => {
    fetch("http://127.0.0.1:8000/register/challenge")
      .then(r => r.json())
      .then(d => {
        setSessionId(d.session_id || null);
        setPrompts(d.prompts || []);
        setClientPrompts(d.client_prompts || []);
      })
      .catch(() => setPrompts([]))
      .finally(() => setLoading(false));

    // Gaze challenge is fetched independently (and doesn't gate `loading`):
    // if it fails or hasn't resolved yet, handleStartVerification falls
    // straight through to the action prompts instead of blocking the page.
    fetch("http://127.0.0.1:8000/register/gaze-challenge")
      .then(r => r.json())
      .then(d => {
        if (d.session_id && d.dot_count > 0) {
          setGazeSessionId(d.session_id);
          setGazeDotCount(d.dot_count);
        } else {
          setStage("actions");
        }
      })
      .catch(() => setStage("actions"));
  }, []);

  /* ── Camera + canvas loop ── */
  useEffect(() => {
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
  }, []);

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
      // Check if directional prompt needs reveal
      const cp = clientPrompts[index];
      if (cp && cp.directional) {
        // Fetch reveal from server
        fetch(`http://127.0.0.1:8000/register/reveal?session_id=${sessionId}&index=${index}`)
          .then(r => r.json())
          .then(d => {
            setRevealDirection(d.param);
            setRevealShownAt(Date.now());
            setPhase(PHASE.REVEAL);
            // Auto-advance from reveal to capture after 1.5s
            setTimeout(() => {
              framesRef.current = [];
              timestampsRef.current = [];
              lastCaptureRef.current = 0;
              capturingRef.current = true;
              setCaptureTimer(promptDuration(prompts[index]));
              setPhase(PHASE.CAPTURING);
            }, 1500);
          })
          .catch(() => {
            // Fallback: just start capturing
            framesRef.current = []; timestampsRef.current = []; lastCaptureRef.current = 0;
            capturingRef.current = true;
            setCaptureTimer(promptDuration(prompts[index]));
            setPhase(PHASE.CAPTURING);
          });
      } else {
        framesRef.current = []; timestampsRef.current = []; lastCaptureRef.current = 0;
        capturingRef.current = true;
        setCaptureTimer(promptDuration(prompts[index]));
        setPhase(PHASE.CAPTURING);
      }
      return;
    }
    const id = setTimeout(() => setCountdownVal(v => v - 1), 1000);
    return () => clearTimeout(id);
  }, [phase, countdownVal, clientPrompts, index, sessionId, prompts]);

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
    const key = prompts[index];
    const frames = [...framesRef.current];
    const timestamps = [...timestampsRef.current];
    framesRef.current = []; timestampsRef.current = [];

    // Gather monitor frames since last submit
    const monFrames = [...monitorFramesRef.current];
    const monTs = [...monitorTimestampsRef.current];
    monitorFramesRef.current = []; monitorTimestampsRef.current = [];

    setPhase(PHASE.CHECKING);

    const body = {
      aadhaar, prompt: key, frames, timestamps,
      session_id: sessionId,
      prompt_index: index,
      monitor_frames: monFrames,
      monitor_timestamps: monTs,
      reveal_shown_at: revealShownAt,
    };

    fetch("http://127.0.0.1:8000/register/verify-frames", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    })
      .then(r => r.json())
      .then(data => {
        const ok = !!data.ok;
        setLastResult({ ok, detail: data.detail || "" });
        setResults(prev => [...prev, { prompt: key, ok }]);
        if (data.session) setSessionIntegrity(data.session);
        setPhase(PHASE.RESULT);
        if (ok) setTimeout(() => advanceOrFinish(), 1500);
      })
      .catch(() => {
        setLastResult({ ok: false, detail: "Network error" });
        setResults(prev => [...prev, { prompt: key, ok: false }]);
        setPhase(PHASE.RESULT);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, prompts, aadhaar, sessionId, revealShownAt]);

  const advanceOrFinish = useCallback(() => {
    const nextIndex = index + 1;
    if (nextIndex >= prompts.length) {
      setPhase(PHASE.DONE);
      setTimeout(() => {
        const allResults = results.length >= prompts.length ? results : [...results];
        const passed = allResults.filter(r => r.ok).length;
        navigate("/profile", { state: { total: prompts.length, passed, prompts: allResults, session: sessionIntegrity } });
      }, 1500);
    } else {
      setIndex(nextIndex);
      setRevealDirection(null);
      setRevealShownAt(null);
      setPhase(PHASE.INSTRUCTIONS);
      setLastResult(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, prompts, results, navigate, sessionIntegrity]);

  const handleReady = () => { setCountdownVal(3); setPhase(PHASE.COUNTDOWN); };
  const handleRetry = () => { setResults(prev => prev.slice(0, -1)); setLastResult(null); setPhase(PHASE.INSTRUCTIONS); };
  const handleSkip = () => { advanceOrFinish(); };

  const handleStartVerification = () => {
    monitorActive.current = true;
    if (stage === "gaze" && gazeSessionId && gazeDotCount > 0) {
      setPhase(PHASE.GAZE_READY);
    } else {
      setStage("actions");
      setPhase(PHASE.INSTRUCTIONS);
    }
  };

  /* ── Gaze phase: reveal the next dot, show it, capture frames ── */
  const handleGazeReady = useCallback(() => {
    console.log(`[gaze] requesting gaze-reveal index=${gazeIndex} (dot ${gazeIndex + 1}/${gazeDotCount})`);
    fetch(`http://127.0.0.1:8000/register/gaze-reveal?session_id=${gazeSessionId}&index=${gazeIndex}`)
      .then(r => r.json())
      .then(d => {
        if (d.error || d.x == null) {
          // Gaze step is unusable (expired/invalid session) — fail open,
          // skip straight to the action prompts rather than stalling the user.
          console.warn(`[gaze] reveal failed for index=${gazeIndex}:`, d.error || "no target");
          setStage("actions");
          setPhase(PHASE.INSTRUCTIONS);
          return;
        }
        console.log(`[gaze] revealed dot for index=${gazeIndex} at (${d.x}, ${d.y})`);
        setGazeDot({ x: d.x, y: d.y });
        gazeShownAtRef.current = Date.now();

        framesRef.current = [];
        timestampsRef.current = [];
        lastCaptureRef.current = 0;
        capturingRef.current = true;
        setPhase(PHASE.GAZE_SHOW);

        setTimeout(() => {
          capturingRef.current = false;
          submitGazeFrames();
        }, GAZE_DOT_VISIBLE_MS);
      })
      .catch(() => {
        setStage("actions");
        setPhase(PHASE.INSTRUCTIONS);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gazeSessionId, gazeIndex, gazeDotCount]);

  const submitGazeFrames = useCallback(() => {
    const frames = [...framesRef.current];
    const timestamps = [...timestampsRef.current];
    framesRef.current = [];
    timestampsRef.current = [];

    // Frames are captured unmirrored (the canvas pixels drawn from <video>
    // are raw; only the CSS preview is mirrored via scaleX(-1)), so a real
    // frame's base64 payload should be tens of thousands of chars. A
    // near-empty/blank capture is a few hundred — this line makes that
    // distinction visible without opening devtools' network tab.
    const avgLen = frames.length
      ? Math.round(frames.reduce((sum, f) => sum + f.length, 0) / frames.length)
      : 0;
    console.log(`[gaze] POST gaze-verify index=${gazeIndex} frames=${frames.length} avgBase64Len=${avgLen}`);

    setPhase(PHASE.GAZE_CHECK);

    fetch("http://127.0.0.1:8000/register/gaze-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: gazeSessionId, index: gazeIndex, frames, timestamps }),
    })
      .then(r => r.json())
      .then(data => {
        const ok = !!data.ok;
        console.log(`[gaze] gaze-verify result index=${gazeIndex} ok=${ok} detail=${data.detail || ""}`);
        setGazeResult({ ok, detail: data.detail || "" });
        setPhase(PHASE.GAZE_RESULT);
        if (ok) setTimeout(() => advanceGazeOrFinish(), 1200);
      })
      .catch(() => {
        setGazeResult({ ok: false, detail: "Network error" });
        setPhase(PHASE.GAZE_RESULT);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gazeSessionId, gazeIndex]);

  const advanceGazeOrFinish = useCallback(() => {
    const next = gazeIndex + 1;
    if (next >= gazeDotCount) {
      console.log(`[gaze] all ${gazeDotCount} dots passed — gaze step complete`);
      setStage("actions");
      setPhase(PHASE.INSTRUCTIONS);
    } else {
      console.log(`[gaze] dot ${gazeIndex} passed — advancing index ${gazeIndex} -> ${next}`);
      setGazeIndex(next);
      setGazeDot(null);
      setGazeResult(null);
      setPhase(PHASE.GAZE_READY);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gazeIndex, gazeDotCount]);

  // Explicit retry only: the user must press the button, so a failed dot
  // never auto-reposts on its own — this re-enters GAZE_READY at the SAME
  // gazeIndex (no increment), and the next reveal fetch (handleGazeReady)
  // is only fired by the following user click.
  const handleGazeRetry = () => {
    console.log(`[gaze] explicit retry requested for index=${gazeIndex}`);
    setGazeResult(null);
    setPhase(PHASE.GAZE_READY);
  };

  /* ─── Render ── */
  if (loading) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading">Preparing liveness check…</div></div>);
  if (!prompts.length) return (<div className="vp"><style>{styles}</style><NavBar /><div className="loading" style={{ color: "#e53935" }}>No prompts available — is the backend running?</div></div>);

  const currentKey = prompts[index];
  const currentLabel = PROMPT_LABELS[currentKey] || (currentKey || "").replace(/_/g, " ");
  const instruction = getInstruction(currentKey);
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
            <button className="start-btn" onClick={handleStartVerification}>Start</button>
          </div>
        </div>
      )}

      <div className={`vp-inner ${stage === "gaze" ? "vp-inner--gaze" : ""}`}>
        <div className={`vp-hero ${stage === "gaze" ? "vp-hero--gaze" : ""}`}>
          <h1>Liveness Verification</h1>
          <p>Follow the on-screen prompts to confirm you are a real person</p>
        </div>

        <div className={`vp-grid ${stage === "gaze" ? "vp-grid--gaze" : ""}`}>
          <div className={`cam-card ${stage === "gaze" ? "cam-card--gaze" : ""}`}>
            <canvas ref={canvasRef} />
            <video ref={videoRef} style={{ display: "none" }} playsInline muted autoPlay />
            <div className="cam-label"><div className="live-dot" />Live Camera</div>

            {/*
              Gaze dot overlay. This div is a SIBLING of <canvas>, so it is
              NOT affected by the canvas's own `transform: scaleX(-1)` — its
              left/top percentages are plain screen/DOM coordinates, i.e.
              exactly what the user sees (the mirrored preview is a purely
              visual flip of the video pixels, unrelated to this element's
              own position).

              The backend's (x, y) is in RAW, UNMIRRORED capture-frame space
              (same convention estimate_gaze() uses server-side): x=-1 means
              "toward image-left" in the actual camera frame. Because the
              preview mirrors that frame for a natural self-view, a raw
              image-left point is what appears on the user's SCREEN-RIGHT.
              So: drawing the dot at screen-right (DOM left ~100%) means the
              user must look toward the raw frame's left (negative gaze_x) —
              i.e. screen_x = -raw_x. y is unaffected (no vertical mirroring).
            */}
            {stage === "gaze" && gazeDot && phase !== PHASE.GAZE_READY && (
              <div
                className="gaze-dot"
                style={{
                  left: `${((-gazeDot.x + 1) / 2) * 100}%`,
                  top: `${((gazeDot.y + 1) / 2) * 100}%`,
                }}
              />
            )}
          </div>

          <div className={`panel ${stage === "gaze" ? "panel--gaze" : ""}`}>
            {stage === "gaze" && (
              <div className="prompt-card">
                <div className="prompt-label">Gaze Check {gazeIndex + 1} of {gazeDotCount}</div>
                <div className="prompt-text">Follow the Dot</div>

                {phase === PHASE.GAZE_READY && (
                  <>
                    <div className="prompt-instruction">Follow the dot with your eyes — keep your head still.</div>
                    <button className="ready-btn" onClick={handleGazeReady}>Ready</button>
                  </>
                )}

                {phase === PHASE.GAZE_SHOW && (
                  <div style={{ padding: "20px 0" }}><div className="countdown-sub">Look at the dot…</div></div>
                )}

                {phase === PHASE.GAZE_CHECK && (
                  <div style={{ padding: "20px 0" }}><div className="spinner" /><div className="countdown-sub">Checking…</div></div>
                )}

                {phase === PHASE.GAZE_RESULT && gazeResult && (
                  <div className="result-inline">
                    <div className="icon" style={{ color: gazeResult.ok ? "var(--green)" : "var(--red)" }}>{gazeResult.ok ? "✓" : "✗"}</div>
                    <div className="msg" style={{ color: gazeResult.ok ? "var(--green)" : "var(--red)" }}>{gazeResult.ok ? "Tracked!" : "Not tracked — try again"}</div>
                    {!gazeResult.ok && (
                      <div style={{ marginTop: 12 }}>
                        <button className="retry-btn" onClick={handleGazeRetry}>Retry</button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {stage === "actions" && phase === PHASE.DONE ? (
              <div className="prompt-card">
                <div style={{ color: "var(--green)", fontSize: 40, marginBottom: 12 }}>✓</div>
                <div className="prompt-text">Verification Complete</div>
                <p style={{ color: "var(--muted)", fontSize: 15 }}>{passed} / {prompts.length} checks passed. Redirecting…</p>
              </div>
            ) : stage === "actions" && (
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
                    <div className="result-name">{PROMPT_LABELS[r.prompt] || r.prompt.replace(/_/g, " ")}</div>
                    <div className={`result-badge ${r.ok ? "ok" : "fail"}`}>{r.ok ? "Pass" : "Fail"}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
