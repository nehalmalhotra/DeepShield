import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";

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
    --text: #e8eaf0;
    --muted: #7a8fa8;
    --dimmer: #3d5068;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  .vp { min-height: 100vh; background: var(--bg); color: var(--text);
        font-family: 'Crimson Pro', Georgia, serif; overflow-x: hidden; }

  /* glow */
  .vp::before {
    content: '';
    position: fixed; top: -10%; left: 50%; transform: translateX(-50%);
    width: 80%; height: 50%;
    background: radial-gradient(ellipse, rgba(0,212,255,.1) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
  }

  .vp-inner { position: relative; z-index: 1;
              max-width: 860px; margin: 0 auto; padding: 32px 24px 80px; }

  /* hero */
  .vp-hero { text-align: center; margin-bottom: 36px; }
  .vp-hero h1 { font-family: 'Cinzel', serif; font-size: clamp(26px,4vw,40px);
                font-weight: 600; color: #fff; margin-bottom: 8px; }
  .vp-hero p  { font-size: 16px; color: var(--muted); font-weight: 300; }

  /* layout */
  .vp-grid { display: grid; grid-template-columns: 1fr 340px; gap: 24px; }
  @media(max-width:700px){ .vp-grid { grid-template-columns: 1fr; } }

  /* camera card */
  .cam-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; overflow: hidden; position: relative;
  }
  .cam-card canvas { width: 100%; display: block; border-radius: 14px; }
  .cam-label {
    position: absolute; top: 12px; left: 12px;
    display: flex; align-items: center; gap: 6px;
    background: rgba(0,0,0,.55); border: 1px solid rgba(255,255,255,.1);
    border-radius: 20px; padding: 4px 12px;
    font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: var(--cyan);
  }
  .live-dot {
    width: 6px; height: 6px; border-radius: 50%; background: var(--green);
    animation: blink 1.4s infinite;
  }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

  /* prompt panel */
  .panel {
    display: flex; flex-direction: column; gap: 16px;
  }

  /* current prompt */
  .prompt-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 28px 24px; text-align: center; flex: 1;
  }
  .prompt-label {
    font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
    color: var(--cyan); margin-bottom: 10px;
  }
  .prompt-text {
    font-family: 'Cinzel', serif; font-size: 22px; color: #fff;
    line-height: 1.3; margin-bottom: 18px;
  }
  .prompt-progress {
    font-size: 13px; color: var(--dimmer); margin-bottom: 24px;
  }

  /* countdown */
  .countdown {
    font-family: 'Cinzel', serif; font-size: 64px; font-weight: 700;
    color: var(--cyan); line-height: 1; margin-bottom: 8px;
    text-shadow: 0 0 30px rgba(0,188,212,.5);
  }
  .countdown-sub { font-size: 13px; color: var(--muted); }

  /* start btn */
  .start-btn {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 13px 32px; border: none; border-radius: 8px; cursor: pointer;
    font-family: 'Cinzel', serif; font-size: 14px; font-weight: 600;
    letter-spacing: .08em; transition: all .2s;
    background: var(--cyan); color: #020d14;
  }
  .start-btn:hover:not(:disabled) {
    background: #00e5ff;
    box-shadow: 0 6px 24px rgba(0,188,212,.4); transform: translateY(-1px);
  }
  .start-btn:disabled { opacity: .4; cursor: not-allowed; transform: none; }

  /* results list */
  .results-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 20px;
  }
  .results-title {
    font-size: 11px; letter-spacing: .12em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 14px;
  }
  .result-row {
    display: flex; align-items: center; gap: 10px;
    padding: 9px 0; border-bottom: 1px solid rgba(255,255,255,.04);
    font-size: 14px;
  }
  .result-row:last-child { border-bottom: none; }
  .result-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .result-dot.ok  { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .result-dot.fail { background: var(--red);  box-shadow: 0 0 6px var(--red); }
  .result-name { flex: 1; color: var(--text); }
  .result-badge {
    font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    font-weight: 600;
  }
  .result-badge.ok  { color: var(--green); }
  .result-badge.fail { color: var(--red); }

  /* done banner */
  .done-banner {
    background: var(--card); border: 1px solid rgba(0,230,118,.2);
    border-radius: 14px; padding: 36px 24px; text-align: center;
  }
  .done-icon {
    width: 60px; height: 60px; border-radius: 50%;
    border: 1.5px solid rgba(0,230,118,.4);
    background: rgba(0,230,118,.08);
    display: flex; align-items: center; justify-content: center;
    color: var(--green); margin: 0 auto 16px;
  }
  .done-banner h2 { font-family:'Cinzel',serif; font-size:22px; color:#fff; margin-bottom:8px; }
  .done-banner p  { font-size:15px; color:var(--muted); font-weight:300; }

  /* loading */
  .loading { text-align:center; padding:80px 24px;
             font-family:'Cinzel',serif; font-size:22px; color:#fff; }
`;

/* ─── Prompt labels ───────────────────────────────────────────────────────── */
const PROMPT_LABELS = {
  blink_smile: "Blink, then smile",
  blink_turn_left: "Blink and turn left",
  blink_turn_right: "Blink and turn right",
  blink_nod: "Blink and nod",
  smile_turn_left: "Smile and turn left",
  smile_turn_right: "Smile and turn right",
  smile_nod: "Smile and nod",
  nod_turn_left: "Nod and turn left",
  nod_turn_right: "Nod and turn right",
  raise_eyebrows_left: "Raise eyebrows (left)",
  raise_eyebrows_right: "Raise eyebrows (right)",
  raise_eyebrows_smile: "Raise eyebrows and smile",
  raise_eyebrows_nod: "Raise eyebrows and nod",
  raise_eyebrows_blink: "Raise eyebrows and blink",
  open_mouth_blink: "Open mouth and blink",
  open_mouth_smile: "Open mouth and smile",
  open_mouth_turn_left: "Open mouth and turn left",
  open_mouth_turn_right: "Open mouth and turn right",
  open_mouth_nod: "Open mouth and nod",
  nod_smile_together: "Nod and smile together",
  blink_smile_together: "Blink and smile together",
  raise_eyebrows_smile_together: "Raise eyebrows and smile together",
  nod_open_mouth_together: "Nod and open mouth together",
  blink_open_mouth_together: "Blink and open mouth together",
  raise_eyebrows_open_mouth_together: "Raise eyebrows and open mouth",
  blink_raise_eyebrows_together: "Blink and raise eyebrows together",
  smile_hold_2sec: "Smile and hold for 2 seconds",
  blink_hold_3sec: "Blink continuously for 3 seconds",
  move_closer: "Move closer to the camera",
  continuous_blink_5sec: "Continuously blink for 5 seconds",
  slow_smile: "Smile slowly",
};

function promptDuration(key = "") {
  if (key.includes("2sec")) return 2;
  if (key.includes("3sec")) return 3;
  if (key.includes("5sec")) return 5;
  if (key.includes("hold")) return 3;
  return 5;
}

/* ─── Icons ──────────────────────────────────────────────────────────────── */
const CheckIcon = () => (
  <svg width="28" height="28" viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
);
const PlayIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg>
);

/* ─── Component ──────────────────────────────────────────────────────────── */
export default function VerificationPage() {
  const navigate  = useNavigate();
  const aadhaar   = typeof window !== "undefined" ? localStorage.getItem("ds_aadhaar") : null;

  const [prompts,  setPrompts]  = useState([]);
  const [loading,  setLoading]  = useState(true);
  const [index,    setIndex]    = useState(0);
  const [running,  setRunning]  = useState(false);
  const [timer,    setTimer]    = useState(0);
  const [results,  setResults]  = useState([]);
  const [done,     setDone]     = useState(false);
  const [sending,  setSending]  = useState(false);

  const videoRef        = useRef(null);
  const canvasRef       = useRef(null);
  const framesRef       = useRef([]);
  const lastCaptureRef  = useRef(0);
  const animRef         = useRef(null);
  const streamRef       = useRef(null);

  /* ── Fetch prompts ── */
  useEffect(() => {
    fetch("http://127.0.0.1:8000/register/challenge")
      .then(r => r.json())
      .then(d => setPrompts(d.prompts || []))
      .catch(() => alert("Failed to load liveness prompts. Is the backend running?"))
      .finally(() => setLoading(false));
  }, []);

  /* ── Camera + canvas loop ── */
  useEffect(() => {
    let mounted = true;

    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: "user" },
          audio: false,
        });
        streamRef.current = stream;
        if (!mounted) return;

        const video  = videoRef.current;
        const canvas = canvasRef.current;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();

        const ctx = canvas.getContext("2d");

        const loop = () => {
          if (!mounted) return;
          canvas.width  = video.videoWidth  || 640;
          canvas.height = video.videoHeight || 480;
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

          /* capture frame every ~150 ms while running */
          if (running) {
            const now = performance.now();
            if (now - lastCaptureRef.current > 140) {
              try {
                framesRef.current.push(canvas.toDataURL("image/jpeg", 0.7));
              } catch { /* ignore */ }
              lastCaptureRef.current = now;
            }
          }
          animRef.current = requestAnimationFrame(loop);
        };
        loop();
      } catch (err) {
        console.error("Camera error:", err);
        alert("Camera access denied or unavailable.");
      }
    })();

    return () => {
      mounted = false;
      if (animRef.current) cancelAnimationFrame(animRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, [running]);

  /* ── Countdown ── */
  useEffect(() => {
    if (!running || timer <= 0) return;
    const id = setInterval(() => setTimer(t => t - 1), 1000);
    return () => clearInterval(id);
  }, [running, timer]);

  /* ── When timer hits 0, submit frames ── */
  useEffect(() => {
    if (!running || timer !== 0) return;

    const key    = prompts[index];
    const frames = [...framesRef.current];
    framesRef.current = [];

    setSending(true);

    fetch("http://127.0.0.1:8000/register/verify-frames", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ aadhaar, prompt: key, frames }),
    })
      .then(r => r.json())
      .then(data => {
        const ok = !!data.ok;
        setResults(prev => [...prev, { prompt: key, ok }]);

        const nextIndex = index + 1;
        if (nextIndex >= prompts.length) {
          setDone(true);
          /* slight delay so user sees final result, then redirect */
          setTimeout(() => navigate("/"), 2500);
        } else {
          setIndex(nextIndex);
        }
      })
      .catch(() => {
        setResults(prev => [...prev, { prompt: key, ok: false }]);
        if (index + 1 >= prompts.length) {
          setDone(true);
        } else {
          setIndex(i => i + 1);
        }
      })
      .finally(() => {
        setRunning(false);
        setTimer(0);
        setSending(false);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [timer, running]);

  const startPrompt = () => {
    const key = prompts[index];
    framesRef.current     = [];
    lastCaptureRef.current = 0;
    setTimer(promptDuration(key));
    setRunning(true);
  };

  /* ─── Render ── */
  if (loading) {
    return (
      <div className="vp">
        <style>{styles}</style>
        <NavBar />
        <div className="loading">Preparing liveness check…</div>
      </div>
    );
  }

  if (!prompts.length) {
    return (
      <div className="vp">
        <style>{styles}</style>
        <NavBar />
        <div className="loading" style={{ color: "#e53935" }}>
          No prompts available — is the backend running?
        </div>
      </div>
    );
  }

  const currentKey   = prompts[index];
  const currentLabel = PROMPT_LABELS[currentKey] || currentKey;
  const passed       = results.filter(r => r.ok).length;

  return (
    <div className="vp">
      <style>{styles}</style>
      <NavBar />

      <div className="vp-inner">
        {/* Hero */}
        <div className="vp-hero">
          <h1>Liveness Verification</h1>
          <p>Follow the on-screen prompts to confirm you are a real person</p>
        </div>

        <div className="vp-grid">
          {/* ── Camera ── */}
          <div className="cam-card">
            <canvas ref={canvasRef} />
            <video ref={videoRef} style={{ display: "none" }} playsInline muted autoPlay />
            <div className="cam-label">
              <div className="live-dot" />
              Live Camera
            </div>
          </div>

          {/* ── Right panel ── */}
          <div className="panel">
            {done ? (
              <div className="done-banner">
                <div className="done-icon"><CheckIcon /></div>
                <h2>Verification Complete</h2>
                <p>
                  {passed} / {prompts.length} checks passed.<br />
                  Redirecting…
                </p>
              </div>
            ) : (
              <div className="prompt-card">
                <div className="prompt-label">Current Prompt</div>
                <div className="prompt-text">{currentLabel}</div>
                <div className="prompt-progress">
                  Step {index + 1} of {prompts.length}
                </div>

                {running ? (
                  <>
                    <div className="countdown">{timer}</div>
                    <div className="countdown-sub">Perform the action now</div>
                  </>
                ) : sending ? (
                  <div className="countdown-sub" style={{ marginBottom: 16 }}>
                    Analysing…
                  </div>
                ) : (
                  <button className="start-btn" onClick={startPrompt}>
                    <PlayIcon /> Start
                  </button>
                )}
              </div>
            )}

            {/* Results log */}
            {results.length > 0 && (
              <div className="results-card">
                <div className="results-title">Results</div>
                {results.map((r, i) => (
                  <div className="result-row" key={i}>
                    <div className={`result-dot ${r.ok ? "ok" : "fail"}`} />
                    <div className="result-name">
                      {PROMPT_LABELS[r.prompt] || r.prompt}
                    </div>
                    <div className={`result-badge ${r.ok ? "ok" : "fail"}`}>
                      {r.ok ? "Pass" : "Fail"}
                    </div>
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