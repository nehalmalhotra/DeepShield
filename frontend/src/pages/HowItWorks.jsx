import { useState, useEffect, useRef } from "react";
import NavBar from "../components/NavBar";

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600;1,300;1,400&display=swap');

  :root {
    --bg-primary: #0a0d12;
    --bg-secondary: #0e1218;
    --bg-card: #111620;
    --bg-card-hover: #151b26;
    --bg-layer: #0d1420;
    --border: rgba(255,255,255,0.07);
    --border-accent: rgba(0,188,212,0.3);
    --text-primary: #e8eaf0;
    --text-secondary: #8a9bb0;
    --text-muted: #556070;
    --accent-cyan: #00bcd4;
    --accent-cyan-dim: rgba(0,188,212,0.12);
    --accent-green: #00e676;
    --accent-green-dim: rgba(0,230,118,0.12);
    --accent-purple: #a78bfa;
    --accent-purple-dim: rgba(167,139,250,0.12);
    --accent-orange: #ffb74d;
    --accent-orange-dim: rgba(255,183,77,0.12);
    --accent-gold: #c9a84c;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  .hiw-page {
    background-color: #0a0e1a;
    background-size: 25px 25px, 25px 25px;
    position: relative;
    min-height: 100vh;
    font-family: 'Crimson Pro', Georgia, serif;
    color: var(--text-primary);
    overflow-x: hidden;
  }
  .hiw-page::before {
  content: '';
  position: fixed;
  top: -10%;
  left: 50%;
  transform: translateX(-50%);
  width: 80%;
  height: 50%;
  background: radial-gradient(ellipse, rgba(0, 212, 255, 0.12) 0%, transparent 70%);
  pointer-events: none;
  z-index: 0;
}

  
  /* HERO */
  .hero {
    text-align: center;
    padding: 80px 24px 60px;
    position: relative;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: 0; left: 50%; transform: translateX(-50%);
    width: 700px; height: 300px;
    background: radial-gradient(ellipse, rgba(0,188,212,0.05) 0%, transparent 70%);
    pointer-events: none;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 16px;
    border: 1px solid var(--border-accent);
    border-radius: 20px;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: var(--accent-cyan);
    text-transform: uppercase;
    margin-bottom: 28px;
  }
  .pill-dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent-cyan);
    animation: pulse 2s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }
  .hero h1 {
    font-family: 'Cinzel', serif;
    font-size: clamp(38px, 6vw, 76px);
    font-weight: 700;
    line-height: 1.05;
    letter-spacing: 0.01em;
    color: #fff;
    margin-bottom: 18px;
  }
  .hero-divider {
    width: 48px; height: 2px;
    background: var(--accent-cyan);
    margin: 18px auto 28px;
  }
  .hero p {
    max-width: 580px;
    margin: 0 auto;
    font-size: 17px;
    color: var(--text-secondary);
    line-height: 1.75;
    font-weight: 300;
  }

  /* DASHBOARD PANEL */
  .dashboard-section {
    max-width: 860px;
    margin: 0 auto 80px;
    padding: 0 24px;
  }
  .dashboard-panel {
    background: var(--bg-layer);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 28px 32px;
    position: relative;
    overflow: hidden;
  }
  .dashboard-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
    opacity: 0.4;
  }
  .dashboard-top {
    display: flex;
    align-items: center;
    gap: 32px;
    margin-bottom: 28px;
  }
  /* Authenticity Score */
  .score-ring {
    flex-shrink: 0;
    position: relative;
    width: 100px; height: 100px;
  }
  .score-ring svg {
    transform: rotate(-90deg);
  }
  .score-inner {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }
  .score-value {
    font-family: 'Cinzel', serif;
    font-size: 22px;
    font-weight: 700;
    color: var(--accent-cyan);
    line-height: 1;
  }
  .score-label {
    font-size: 8px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    text-align: center;
    margin-top: 2px;
  }
  .score-live {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    letter-spacing: 0.1em;
    color: var(--accent-green);
    margin-top: 6px;
    position: absolute;
    bottom: -22px;
    left: 50%;
    transform: translateX(-50%);
    white-space: nowrap;
  }
  .score-live-dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent-green);
    animation: pulse 1.5s infinite;
  }
  .overall-score {
    position: absolute;
    bottom: -38px; left: 50%;
    transform: translateX(-50%);
    font-size: 9px;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    white-space: nowrap;
  }
  /* Signal bars group */
  .signals-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    flex: 1;
  }
  .signal-item {}
  .signal-label {
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
  }
  .signal-bars {
    display: flex;
    align-items: flex-end;
    gap: 2px;
    height: 36px;
    margin-bottom: 8px;
  }
  .bar {
    flex: 1;
    border-radius: 2px 2px 0 0;
    animation: barAnimate 1.5s ease-in-out infinite alternate;
  }
  @keyframes barAnimate {
    from { transform: scaleY(0.7); }
    to { transform: scaleY(1); }
  }
  .signal-status {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    letter-spacing: 0.08em;
    color: var(--accent-green);
  }
  .status-dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent-green);
  }
  /* Verified badge */
  .verified-badge {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }
  .verified-icon {
    width: 40px; height: 40px;
    border-radius: 50%;
    border: 1.5px solid var(--accent-cyan);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent-cyan);
  }
  .verified-text {
    font-family: 'Cinzel', serif;
    font-size: 13px;
    letter-spacing: 0.1em;
    color: var(--accent-cyan);
  }
  .verified-sub {
    font-size: 12px;
    color: var(--text-muted);
    letter-spacing: 0.05em;
  }

  /* PIPELINE SECTION */
  .pipeline-section {
    max-width: 900px;
    margin: 0 auto;
    padding: 0 24px 100px;
  }
  .section-tag {
    text-align: center;
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent-cyan);
    margin-bottom: 14px;
  }
  .pipeline-section h2 {
    font-family: 'Cinzel', serif;
    font-size: clamp(26px, 4vw, 42px);
    font-weight: 600;
    color: #fff;
    text-align: center;
    margin-bottom: 56px;
  }

  /* LAYER CARDS */
  .layer-card {
    background: var(--bg-layer);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 32px;
    margin-bottom: 20px;
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 32px;
    transition: border-color 0.3s;
    position: relative;
    overflow: hidden;
  }
  .layer-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
  }
  .layer-card.cyan::before { background: var(--accent-cyan); }
  .layer-card.green::before { background: var(--accent-green); }
  .layer-card.purple::before { background: var(--accent-purple); }
  .layer-card.orange::before { background: var(--accent-orange); }
  .layer-card:hover { border-color: rgba(255,255,255,0.12); }

  .layer-left {}
  .layer-header {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    margin-bottom: 18px;
  }
  .layer-icon {
    width: 44px; height: 44px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
  }
  .layer-card.cyan .layer-icon { background: var(--accent-cyan-dim); color: var(--accent-cyan); }
  .layer-card.green .layer-icon { background: var(--accent-green-dim); color: var(--accent-green); }
  .layer-card.purple .layer-icon { background: var(--accent-purple-dim); color: var(--accent-purple); }
  .layer-card.orange .layer-icon { background: var(--accent-orange-dim); color: var(--accent-orange); }
  .layer-num {
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
  .layer-card.cyan .layer-num { color: var(--accent-cyan); }
  .layer-card.green .layer-num { color: var(--accent-green); }
  .layer-card.purple .layer-num { color: var(--accent-purple); }
  .layer-card.orange .layer-num { color: var(--accent-orange); }
  .layer-title {
    font-family: 'Cinzel', serif;
    font-size: 20px;
    font-weight: 600;
    color: #fff;
    margin-bottom: 4px;
    line-height: 1.2;
  }
  .layer-subtitle {
    font-size: 13px;
    letter-spacing: 0.04em;
  }
  .layer-card.cyan .layer-subtitle { color: var(--accent-cyan); }
  .layer-card.green .layer-subtitle { color: var(--accent-green); }
  .layer-card.purple .layer-subtitle { color: var(--accent-purple); }
  .layer-card.orange .layer-subtitle { color: var(--accent-orange); }
  .layer-desc {
    font-size: 15px;
    color: var(--text-secondary);
    line-height: 1.75;
    font-weight: 300;
    max-width: 560px;
  }
  .layer-desc a, .layer-desc strong {
    font-weight: 400;
    text-decoration: none;
  }
  .layer-card.cyan .layer-desc a { color: var(--accent-cyan); }
  .layer-card.green .layer-desc a { color: var(--accent-green); }
  .layer-card.purple .layer-desc a { color: var(--accent-purple); }
  .layer-card.orange .layer-desc a { color: var(--accent-orange); }

  /* LIVE SIGNAL PANEL */
  .live-panel {
    min-width: 190px;
    background: rgba(0,0,0,0.25);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .live-panel-title {
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 4px;
  }
  .live-panel-bars {
    display: flex;
    align-items: flex-end;
    gap: 2px;
    height: 32px;
    margin-bottom: 10px;
  }
  .panel-divider {
    height: 1px;
    background: var(--border);
    margin: 2px 0;
  }
  .panel-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .panel-key {
    font-size: 11px;
    color: var(--text-muted);
    letter-spacing: 0.04em;
  }
  .panel-val {
    font-size: 12px;
    font-family: 'Cinzel', serif;
    letter-spacing: 0.06em;
  }
  .layer-card.cyan .panel-val { color: var(--accent-cyan); }
  .layer-card.green .panel-val { color: var(--accent-green); }
  .layer-card.purple .panel-val { color: var(--accent-purple); }
  .layer-card.orange .panel-val { color: var(--accent-orange); }

  /* FADE IN */
  .fade-in {
    opacity: 0;
    transform: translateY(20px);
    transition: opacity 0.6s ease, transform 0.6s ease;
  }
  .fade-in.visible {
    opacity: 1;
    transform: translateY(0);
  }

  @media (max-width: 700px) {
    
    .layer-card { grid-template-columns: 1fr; }
    .live-panel { display: none; }
    .signals-grid { grid-template-columns: repeat(2, 1fr); }
    .dashboard-top { flex-direction: column; align-items: flex-start; }
  }
`;

// SVG Icons
const ShieldIcon = ({ size = 20 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  </svg>
);
const HeartPulseIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
  </svg>
);
const EyeIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>
  </svg>
);
const UserIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>
  </svg>
);
const FingerprintIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M2 12C2 6.5 6.5 2 12 2a10 10 0 0 1 8 4"/><path d="M5 19.5C5.5 18 6 15 6 12c0-2.2.8-4.2 2.1-5.7"/><path d="M10 21c.5-1.5.8-3.5.8-5.5 0-1.7.5-3.2 1.4-4.5"/><path d="M14.5 21c.3-1.5.5-3 .5-4.5 0-2.2.9-4.2 2.4-5.7"/><path d="M19 19a16 16 0 0 0 .5-3"/><path d="M22 12c-.3-2.7-1.4-5.1-3.1-7"/><path d="M12 12a1 1 0 0 1 1 1c0 2-.5 4-1.5 5.5"/>
  </svg>
);
const CheckIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
);

function useFadeIn() {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => { if (entry.isIntersecting) { el.classList.add("visible"); obs.disconnect(); } },
      { threshold: 0.1 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);
  return ref;
}

function FadeIn({ children, delay = 0 }) {
  const ref = useFadeIn();
  return (
    <div ref={ref} className="fade-in" style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </div>
  );
}

// Animated bar chart component
function BarChart({ bars, color }) {
  return (
    <div className="live-panel-bars">
      {bars.map((h, i) => (
        <div
          key={i}
          className="bar"
          style={{
            height: `${h}%`,
            background: color,
            opacity: 0.6 + (h / 100) * 0.4,
            animationDelay: `${i * 0.1}s`,
            animationDuration: `${1.2 + (i % 3) * 0.3}s`,
          }}
        />
      ))}
    </div>
  );
}

// Signal bars for dashboard
function SignalBars({ bars, color }) {
  return (
    <div className="signal-bars">
      {bars.map((h, i) => (
        <div
          key={i}
          className="bar"
          style={{
            height: `${h}%`,
            background: color,
            opacity: 0.5 + (h / 100) * 0.5,
            animationDelay: `${i * 0.08}s`,
            animationDuration: `${1 + (i % 4) * 0.2}s`,
          }}
        />
      ))}
    </div>
  );
}

const layers = [
  {
    color: "cyan",
    accentColor: "var(--accent-cyan)",
    num: "Layer 01",
    icon: <HeartPulseIcon />,
    title: "Physiological Signal Extraction",
    subtitle: "Remote PhotoPlethysmoGraphy (rPPG)",
    desc: (
      <>
        At the core of DeepShield is <a href="#">Remote Photoplethysmography (rPPG)</a> — a technique that detects subtle color variations in facial skin caused by blood flow beneath the surface. These micro-fluctuations encode a person's heart rate and pulse rhythm, and they are nearly impossible for deepfake video to replicate convincingly. By analyzing regions such as the forehead and cheeks frame by frame, DeepShield extracts a real-time physiological signal that serves as a powerful indicator of <a href="#">biological presence</a>.
      </>
    ),
    panelBars: [55, 70, 45, 80, 60, 90, 50, 75, 85, 65, 78, 55],
    panelRows: [
      { key: "Frame Rate", val: "60fps" },
      { key: "Signal Regions", val: "3 Zones" },
      { key: "Accuracy", val: "99.4%" },
    ],
  },
  {
    color: "green",
    accentColor: "var(--accent-green)",
    num: "Layer 02",
    icon: <EyeIcon />,
    title: "Facial Behavior Analysis",
    subtitle: "Continuous Micro-Expression Profiling",
    desc: (
      <>
        DeepShield monitors a range of behavioral signals that distinguish a live human from a synthetic video. <a href="#">Eye blink patterns</a>, head pose and movement, and the synchronization between lip movement and audio are all analyzed continuously. Inconsistencies in any of these signals — subtle delays, unnatural motion, or misaligned speech — are flagged as anomalies. These cues are extracted using facial geometry estimation across up to <a href="#">twenty distinct facial ratios</a>, enabling precise, <a href="#">real-time behavioral profiling</a>.
      </>
    ),
    panelBars: [40, 65, 85, 55, 70, 45, 90, 60, 75, 50, 80, 70],
    panelRows: [
      { key: "Facial Points", val: "468 pts" },
      { key: "Facial Ratios", val: "20+" },
      { key: "Latency", val: "<8ms" },
    ],
  },
  {
    color: "purple",
    accentColor: "var(--accent-purple)",
    num: "Layer 03",
    icon: <UserIcon />,
    title: "Personalized Baseline Profiling",
    subtitle: "Individual-Specific Anomaly Detection",
    desc: (
      <>
        Unlike generic deepfake classifiers trained on shared datasets, DeepShield constructs a unique behavioral and physiological baseline for each individual user at the time of registration. This <a href="#">encrypted personal profile</a> captures the user's own rPPG patterns, blink behavior, head motion rhythm, and lip-sync characteristics. During any live call, the incoming video stream is continuously compared against this <a href="#">individual-specific baseline</a> — and anomalies are only flagged when a <a href="#">statistically significant deviation</a> from that specific person's recorded patterns is detected. This makes DeepShield resistant to novel deepfake variants that generic models may fail to catch.
      </>
    ),
    panelBars: [60, 45, 75, 90, 55, 80, 65, 50, 85, 70, 60, 75],
    panelRows: [
      { key: "Profile Depth", val: "12 Signals" },
      { key: "Enroll Time", val: "~90 sec" },
      { key: "Resilience", val: "Novel GAN" },
    ],
  },
  {
    color: "orange",
    accentColor: "var(--accent-orange)",
    num: "Layer 04",
    icon: <FingerprintIcon />,
    title: "Identity-Anchored Registration",
    subtitle: "Aadhaar OTP + Liveness Verification",
    desc: (
      <>
        To ensure that no fraudulent baseline can be established at enrollment, registration is secured through <a href="#">Aadhaar OTP authentication</a>, binding every user profile to a verified national identity. <a href="#">Liveness challenges</a> are presented randomly during the registration process, preventing the use of pre-recorded or synthetic video to create a baseline. The result is a <a href="#">chain of trust</a> from verified identity to enrolled profile to live call verification.
      </>
    ),
    panelBars: [75, 50, 85, 60, 70, 90, 55, 80, 65, 75, 50, 85],
    panelRows: [
      { key: "Auth Method", val: "OTP + Live" },
      { key: "Challenge Type", val: "Random" },
      { key: "Identity Bind", val: "National ID" },
    ],
  },
];

const dashboardSignals = [
  {
    label: "rPPG Signal",
    bars: [40, 70, 55, 85, 45, 75, 60, 90, 50, 80, 65, 55, 75],
    color: "var(--accent-cyan)",
  },
  {
    label: "Facial Mesh",
    bars: [55, 80, 45, 70, 90, 60, 75, 50, 85, 65, 55, 80, 70],
    color: "#7c6af7",
  },
  {
    label: "Blink Rate",
    bars: [65, 45, 80, 55, 75, 90, 50, 70, 60, 85, 45, 75, 65],
    color: "var(--accent-green)",
  },
  {
    label: "Audio Sync",
    bars: [50, 75, 60, 85, 55, 70, 90, 45, 80, 65, 75, 55, 70],
    color: "var(--accent-orange)",
  },
];

export default function HowItWorks() {
  return (
    <>
      <style>{styles}</style>
      <div className="hiw-page">

        {/* NAV */}
        <NavBar/>

        {/* HERO */}
        <section className="hero">
          <FadeIn>
            <div className="pill">
              <span className="pill-dot" />
              Multi-Layer Detection Engine
            </div>
            <h1>How<br />DeepShield Works</h1>
            <div className="hero-divider" />
            <p>
              DeepShield does not rely on a single point of verification. Instead, it operates a
              continuous, multi-layered detection engine that runs throughout the duration of
              a live call, analyzing each participant across several independent signals
              simultaneously.
            </p>
          </FadeIn>
        </section>

        {/* DASHBOARD PANEL */}
        <div className="dashboard-section">
          <FadeIn delay={100}>
            <div className="dashboard-panel">
              <div className="dashboard-top">
                {/* Score Ring */}
                <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 8 }}>
                  <div className="score-ring">
                    <svg width="100" height="100" viewBox="0 0 100 100">
                      <circle cx="50" cy="50" r="42" fill="none" stroke="rgba(0,188,212,0.1)" strokeWidth="7"/>
                      <circle cx="50" cy="50" r="42" fill="none" stroke="var(--accent-cyan)" strokeWidth="7"
                        strokeDasharray={`${2 * Math.PI * 42 * 0.934} ${2 * Math.PI * 42 * 0.066}`}
                        strokeLinecap="round"/>
                    </svg>
                    <div className="score-inner">
                      <div className="score-value">93.4</div>
                      <div className="score-label">Authenticity<br/>Score</div>
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 4 }}>
                    <div className="score-live-dot" />
                    <span style={{ fontSize: 10, letterSpacing: "0.1em", color: "var(--accent-green)", textTransform: "uppercase" }}>Live</span>
                  </div>
                  <div style={{ fontSize: 9, color: "var(--text-muted)", letterSpacing: "0.08em" }}>Overall Score</div>
                </div>

                {/* Signals */}
                <div className="signals-grid">
                  {dashboardSignals.map((sig, i) => (
                    <div className="signal-item" key={i}>
                      <div className="signal-label">{sig.label}</div>
                      <SignalBars bars={sig.bars} color={sig.color} />
                      <div className="signal-status">
                        <div className="status-dot" style={{ background: sig.color }} />
                        <span style={{ color: sig.color }}>Active</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Verified */}
              <div className="verified-badge">
                <div className="verified-icon"><CheckIcon /></div>
                <div className="verified-text">Verified</div>
                <div className="verified-sub">All signals nominal</div>
              </div>
            </div>
          </FadeIn>
        </div>

        {/* PIPELINE */}
        <section className="pipeline-section">
          <FadeIn>
            <div className="section-tag">Five Independent Layers</div>
            <h2>The Detection Pipeline</h2>
          </FadeIn>

          {layers.map((layer, i) => (
            <FadeIn key={i} delay={i * 80}>
              <div className={`layer-card ${layer.color}`}>
                <div className="layer-left">
                  <div className="layer-header">
                    <div className="layer-icon">{layer.icon}</div>
                    <div>
                      <div className="layer-num">{layer.num}</div>
                      <div className="layer-title">{layer.title}</div>
                      <div className="layer-subtitle">{layer.subtitle}</div>
                    </div>
                  </div>
                  <p className="layer-desc">{layer.desc}</p>
                </div>

                {/* Live Signal Panel */}
                <div className="live-panel">
                  <div className="live-panel-title">Live Signal</div>
                  <BarChart bars={layer.panelBars} color={layer.accentColor} />
                  <div className="panel-divider" />
                  {layer.panelRows.map((row, j) => (
                    <div className="panel-row" key={j}>
                      <span className="panel-key">{row.key}</span>
                      <span className="panel-val">{row.val}</span>
                    </div>
                  ))}
                </div>
              </div>
            </FadeIn>
          ))}
        </section>

      </div>
    </>
  );
}
