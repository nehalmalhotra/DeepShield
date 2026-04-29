import { useState, useEffect, useRef } from "react";
import NavBar from "../components/NavBar";

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;1,300&display=swap');

  :root {
    --bg-primary: #0a0d12;
    --bg-secondary: #0e1218;
    --bg-card: #111620;
    --bg-card-hover: #151b26;
    --border: rgba(255,255,255,0.07);
    --border-accent: rgba(0,188,212,0.3);
    --text-primary: #e8eaf0;
    --text-secondary: #8a9bb0;
    --text-muted: #556070;
    --accent-cyan: #00bcd4;
    --accent-cyan-dim: rgba(0,188,212,0.15);
    --accent-red: #e53935;
    --accent-orange: #ff8f00;
    --accent-gold: #c9a84c;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg-primary);
    color: var(--text-primary);
    font-family: 'Crimson Pro', Georgia, serif;
  }

  .about-page {
  background-color: #0a0e1a;
  
  background-size: 25px 25px, 25px 25px;
  min-height: 100vh;
  overflow-x: hidden;
  position: relative;
  }
  .about-page::before {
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
  /* NAV */
  

  /* HERO */
  .hero {
    text-align: center;
    padding: 100px 24px 80px;
    position: relative;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 300px;
    background: radial-gradient(ellipse, rgba(0,188,212,0.06) 0%, transparent 70%);
    pointer-events: none;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 14px;
    border: 1px solid var(--border-accent);
    border-radius: 20px;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: var(--accent-cyan);
    text-transform: uppercase;
    margin-bottom: 28px;
  }
  .pill::before {
    content: '';
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--accent-cyan);
  }
  .hero h1 {
    font-family: 'Cinzel', serif;
    font-size: clamp(36px, 6vw, 72px);
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: 0.02em;
    color: #fff;
    margin-bottom: 16px;
  }
  .hero-divider {
    width: 48px; height: 2px;
    background: var(--accent-cyan);
    margin: 20px auto 28px;
  }
  .hero p {
    max-width: 540px;
    margin: 0 auto;
    font-size: 17px;
    color: var(--text-secondary);
    line-height: 1.7;
    font-weight: 300;
  }

  /* VIDEO */
  .video-section {
    margin: 0 auto 0;
    max-width: 900px;
    padding: 0 24px 60px;
  }
  .video-placeholder {
    width: 100%;
    aspect-ratio: 16/7;
    background: linear-gradient(135deg, #0d1520 0%, #0a0f18 100%);
    border-radius: 12px;
    border: 1px solid var(--border);
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .video-placeholder::before {
    content: '';
    position: absolute;
    inset: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.015'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
  }
  .play-btn {
    width: 56px; height: 56px;
    border-radius: 50%;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: all 0.2s;
    position: relative;
    z-index: 1;
  }
  .play-btn:hover { background: rgba(0,188,212,0.2); border-color: var(--accent-cyan); }
  .flag-overlay {
    position: absolute;
    bottom: 20px; right: 20px;
    opacity: 0.6;
  }

  /* STATS */
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 12px;
    max-width: 900px;
    margin: 0 auto 80px;
    padding: 0 24px;
    overflow: hidden;
  }
  .stat-item {
    background: var(--bg-card);
    padding: 32px 24px;
    text-align: center;
    transition: background 0.2s;
  }
  .stat-item:hover { background: var(--bg-card-hover); }
  .stat-icon {
    color: var(--accent-cyan);
    margin-bottom: 12px;
    opacity: 0.8;
  }
  .stat-value {
    font-family: 'Cinzel', serif;
    font-size: 28px;
    font-weight: 600;
    color: #fff;
    margin-bottom: 4px;
  }
  .stat-label {
    font-size: 13px;
    color: var(--text-muted);
    letter-spacing: 0.04em;
  }

  /* THREAT SECTION */
  .threat-section {
    max-width: 900px;
    margin: 0 auto;
    padding: 0 24px 60px;
  }
  .section-tag {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-red);
    margin-bottom: 16px;
  }
  .section-tag svg { color: var(--accent-red); }
  .threat-section h2 {
    font-family: 'Cinzel', serif;
    font-size: clamp(24px, 4vw, 38px);
    font-weight: 600;
    color: #fff;
    line-height: 1.2;
    margin-bottom: 24px;
    max-width: 600px;
  }
  .threat-section p {
    font-size: 16px;
    color: var(--text-secondary);
    line-height: 1.75;
    max-width: 680px;
    margin-bottom: 14px;
    font-weight: 300;
  }
  .threat-section p strong {
    color: var(--text-primary);
    font-weight: 400;
  }

  /* INCIDENT CARDS */
  .incidents-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 36px;
  }
  .incident-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 24px;
    position: relative;
    transition: border-color 0.2s;
  }
  .incident-card:hover { border-color: rgba(255,255,255,0.12); }
  .incident-card.red { border-left: 3px solid var(--accent-red); }
  .incident-card.orange { border-left: 3px solid var(--accent-orange); }
  .incident-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
  }
  .incident-date {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
  }
  .incident-date .flag { font-size: 13px; }
  .warning-icon { opacity: 0.6; }
  .incident-amount {
    font-family: 'Cinzel', serif;
    font-size: 22px;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .incident-card.red .incident-amount { color: var(--accent-red); }
  .incident-card.orange .incident-amount { color: var(--accent-orange); }
  .incident-type {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 14px;
  }
  .incident-desc {
    font-size: 14px;
    color: var(--text-secondary);
    line-height: 1.6;
    font-weight: 300;
  }

  /* QUOTE BAND */
  .quote-band {
    background: var(--bg-card);
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    padding: 52px 24px;
    text-align: center;
    margin: 60px 0;
  }
  .quote-band p {
    font-family: 'Cinzel', serif;
    font-size: clamp(16px, 2.5vw, 22px);
    color: var(--text-primary);
    max-width: 780px;
    margin: 0 auto 12px;
    line-height: 1.5;
    letter-spacing: 0.02em;
  }
  .quote-band .sub {
    font-family: 'Cinzel', serif;
    font-size: 14px;
    color: var(--accent-cyan);
    letter-spacing: 0.08em;
    font-weight: 400;
  }

  /* MISSION / VISION */
  .mv-section {
    max-width: 900px;
    margin: 0 auto;
    padding: 0 24px 80px;
  }
  .mv-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  .mv-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 32px;
    transition: border-color 0.2s, background 0.2s;
  }
  .mv-card:hover { border-color: var(--border-accent); background: var(--bg-card-hover); }
  .mv-icon {
    width: 42px; height: 42px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 16px;
  }
  .mv-card:first-child .mv-icon { background: rgba(0,188,212,0.1); color: var(--accent-cyan); }
  .mv-card:last-child .mv-icon { background: rgba(139,92,246,0.1); color: #a78bfa; }
  .mv-label {
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 10px;
  }
  .mv-card:first-child .mv-label { color: var(--accent-cyan); }
  .mv-card:last-child .mv-label { color: #a78bfa; }
  .mv-card h3 {
    font-family: 'Cinzel', serif;
    font-size: 18px;
    font-weight: 600;
    color: #fff;
    margin-bottom: 14px;
    line-height: 1.3;
  }
  .mv-card p {
    font-size: 15px;
    color: var(--text-secondary);
    line-height: 1.7;
    font-weight: 300;
  }

  /* CORE VALUES */
  .values-section {
    max-width: 900px;
    margin: 0 auto;
    padding: 0 24px 100px;
    text-align: center;
  }
  .values-tag {
    font-size: 11px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 12px;
  }
  .values-section h2 {
    font-family: 'Cinzel', serif;
    font-size: clamp(28px, 4vw, 44px);
    font-weight: 600;
    color: #fff;
    margin-bottom: 52px;
  }
  .values-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    text-align: left;
  }
  .value-item {
    background: var(--bg-card);
    padding: 32px;
    transition: background 0.2s;
    display: flex;
    gap: 16px;
  }
  .value-item:hover { background: var(--bg-card-hover); }
  .value-icon {
    flex-shrink: 0;
    width: 36px; height: 36px;
    border-radius: 8px;
    background: rgba(0,188,212,0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent-cyan);
    margin-top: 2px;
  }
  .value-content h4 {
    font-family: 'Cinzel', serif;
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 8px;
    letter-spacing: 0.03em;
  }
  .value-content p {
    font-size: 14px;
    color: var(--text-secondary);
    line-height: 1.65;
    font-weight: 300;
  }

  /* CTA */
  .cta-section {
    border-top: 1px solid var(--border);
    padding: 100px 24px;
    text-align: center;
  }
  .cta-icon {
    color: var(--accent-cyan);
    margin-bottom: 28px;
    opacity: 0.7;
  }
  .cta-section h2 {
    font-family: 'Cinzel', serif;
    font-size: clamp(26px, 4vw, 42px);
    font-weight: 600;
    color: #fff;
    margin-bottom: 16px;
  }
  .cta-section p {
    font-size: 16px;
    color: var(--text-secondary);
    max-width: 420px;
    margin: 0 auto 36px;
    line-height: 1.7;
    font-weight: 300;
  }
  .cta-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 14px 32px;
    background: var(--accent-cyan);
    color: #000;
    border: none;
    border-radius: 8px;
    font-family: 'Cinzel', serif;
    font-size: 14px;
    letter-spacing: 0.06em;
    cursor: pointer;
    transition: all 0.2s;
    font-weight: 600;
  }
  .cta-btn:hover { background: #00e5ff; transform: translateY(-1px); box-shadow: 0 8px 24px rgba(0,188,212,0.3); }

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
    
    .stats-grid { grid-template-columns: repeat(2, 1fr); }
    .incidents-grid, .mv-grid, .values-grid { grid-template-columns: 1fr; }
    .hero { padding: 60px 20px 50px; }
  }
`;

// Icons as inline SVG components
const ShieldIcon = ({ size = 20 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  </svg>
);
const EyeIcon = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>
  </svg>
);
const ZapIcon = ({ size = 22 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
  </svg>
);
const GlobeIcon = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
  </svg>
);
const AlertIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
  </svg>
);
const TargetIcon = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>
  </svg>
);
const LockIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>
  </svg>
);
const UserIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>
  </svg>
);
const CpuIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>
  </svg>
);
const ArrowIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>
  </svg>
);
const PlayIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
    <polygon points="5 3 19 12 5 21 5 3"/>
  </svg>
);

// Fade-in hook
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

export default function AboutPage() {
  const [activeNav] = useState("About Us");

  return (
    <>
      <style>{styles}</style>
      <div className="about-page">

        {/* NAV */}
        <NavBar/>

        {/* HERO */}
        <section className="hero">
          <FadeIn>
            <div className="pill">Our Story</div>
            <h1>Defending Truth<br />In A Synthetic Age</h1>
            <div className="hero-divider" />
            <p>
              DeepShield was built by a team of AI researchers, former intelligence
              officers, and security engineers with one mission: to make synthetic
              media manipulation detectable in real time, at scale, for everyone.
            </p>
          </FadeIn>
        </section>

        {/* VIDEO */}
        <div className="video-section">
          <FadeIn delay={100}>
            <div className="video-placeholder">
              <button className="play-btn">
                <PlayIcon />
              </button>
              <div className="flag-overlay">🚩</div>
            </div>
          </FadeIn>
        </div>

        {/* STATS */}
        <div style={{ padding: "0 24px" }}>
          <FadeIn delay={150}>
            <div className="stats-grid">
              {[
                { icon: <EyeIcon />, value: "99.8%", label: "Detection Accuracy" },
                { icon: <ZapIcon />, value: "0.3ms", label: "Avg. Response Time" },
                { icon: <GlobeIcon />, value: "180+", label: "Countries Protected" },
                { icon: <ShieldIcon size={22} />, value: "4.2B", label: "Threats Neutralised" },
              ].map((s, i) => (
                <div className="stat-item" key={i}>
                  <div className="stat-icon">{s.icon}</div>
                  <div className="stat-value">{s.value}</div>
                  <div className="stat-label">{s.label}</div>
                </div>
              ))}
            </div>
          </FadeIn>
        </div>

        {/* THREAT SECTION */}
        <section className="threat-section" style={{ marginTop: 80 }}>
          <FadeIn>
            <div className="section-tag">
              <AlertIcon /> The Threat Is Real
            </div>
            <h2>Securing Identity in the Age of Synthetic Media</h2>
            <p>
              As video communication becomes the backbone of modern business, finance,
              and remote interaction, a critical vulnerability has emerged — one that
              existing platforms were never designed to address. AI-generated deepfake
              technology now makes it possible to synthetically impersonate any individual
              in a live video call with alarming realism, and no trusted mechanism exists
              to detect it in real time.
            </p>
            <p><strong>The consequences are no longer theoretical.</strong></p>
          </FadeIn>

          <FadeIn delay={100}>
            <div className="incidents-grid">
              <div className="incident-card red">
                <div className="incident-meta">
                  <div className="incident-date">
                    <span className="flag">🇭🇰</span> February 2024 · Hong Kong
                  </div>
                  <div className="warning-icon"><AlertIcon /></div>
                </div>
                <div className="incident-amount">HK$200 Million</div>
                <div className="incident-type">Financial Loss</div>
                <p className="incident-desc">
                  A finance worker at a multinational company was deceived into
                  authorizing a transfer after criminals used deepfake video to
                  impersonate senior executives during a live video conference.
                </p>
              </div>

              <div className="incident-card orange">
                <div className="incident-meta">
                  <div className="incident-date">
                    <span className="flag">🇸🇬</span> March 2025 · Singapore
                  </div>
                  <div className="warning-icon"><AlertIcon /></div>
                </div>
                <div className="incident-amount">USD $499,000</div>
                <div className="incident-type">Financial Loss</div>
                <p className="incident-desc">
                  A similar deepfake-based attack on a corporate target resulted
                  in significant financial losses, confirming the escalation of
                  live video impersonation as an active threat vector.
                </p>
              </div>
            </div>
          </FadeIn>
        </section>

        {/* QUOTE BAND */}
        <FadeIn>
          <div className="quote-band">
            <p>
              These incidents mark a turning point — deepfake-based fraud through live
              video is an active and escalating threat.
            </p>
            <div className="sub">DeepShield was built to close this gap.</div>
          </div>
        </FadeIn>

        {/* MISSION / VISION */}
        <section className="mv-section">
          <FadeIn>
            <div className="mv-grid">
              <div className="mv-card">
                <div className="mv-icon"><TargetIcon /></div>
                <div className="mv-label">Our Mission</div>
                <h3>Authenticate Every Identity.<br />In Real Time.</h3>
                <p>
                  To provide a scalable, privacy-aware system that continuously
                  authenticates participants in live video calls using physiological
                  signals, facial behavior analysis, and identity-anchored
                  verification — making synthetic impersonation detectable the
                  moment it occurs.
                </p>
              </div>

              <div className="mv-card">
                <div className="mv-icon" style={{ background: "rgba(139,92,246,0.1)", color: "#a78bfa" }}>
                  <ShieldIcon size={20} />
                </div>
                <div className="mv-label" style={{ color: "#a78bfa" }}>Our Vision</div>
                <h3>No Room for Synthetic Fraud.</h3>
                <p>
                  A future in which every high-stakes video interaction — from
                  remote examinations and financial transactions to enterprise
                  conferencing and digital onboarding — is protected by robust,
                  continuous identity verification that leaves no room for
                  synthetic fraud.
                </p>
              </div>
            </div>
          </FadeIn>
        </section>

        {/* CORE VALUES */}
        <section className="values-section">
          <FadeIn>
            <div className="values-tag">What We Stand For</div>
            <h2>Core Values</h2>
          </FadeIn>
          <FadeIn delay={100}>
            <div className="values-grid">
              {[
                {
                  icon: <LockIcon />,
                  title: "Privacy First",
                  desc: "We never store biometric data. All analysis happens in an encrypted ephemeral pipeline."
                },
                {
                  icon: <CpuIcon />,
                  title: "AI Transparency",
                  desc: "Our models are independently audited. We publish accuracy benchmarks openly every quarter."
                },
                {
                  icon: <UserIcon />,
                  title: "Human-Centred",
                  desc: "Technology should serve people. Our interfaces are designed for clarity, not complexity."
                },
                {
                  icon: <TargetIcon />,
                  title: "Relentless Accuracy",
                  desc: "We hold ourselves to the highest detection standards — and we publish the data to prove it."
                }
              ].map((v, i) => (
                <div className="value-item" key={i}>
                  <div className="value-icon">{v.icon}</div>
                  <div className="value-content">
                    <h4>{v.title}</h4>
                    <p>{v.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </FadeIn>
        </section>

        {/* CTA */}
        <section className="cta-section">
          <FadeIn>
            <div className="cta-icon"><ShieldIcon size={40} /></div>
            <h2>Ready to Secure Your Organisation?</h2>
            <p>
              Join thousands of enterprises and government agencies using DeepShield
              to protect their communications from synthetic media threats.
            </p>
            <button className="cta-btn">
              Get Started <ArrowIcon />
            </button>
          </FadeIn>
        </section>

      </div>
    </>
  );
}
