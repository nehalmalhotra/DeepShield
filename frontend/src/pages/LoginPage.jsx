import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600;1,300&display=swap');

  :root {
    --bg-primary: #060d16;
    --bg-card: rgba(255,255,255,0.04);
    --bg-input: #0d1520;
    --border: rgba(255,255,255,0.08);
    --border-input: rgba(255,255,255,0.1);
    --border-focus: rgba(0,210,230,0.6);
    --text-primary: #e8eaf0;
    --text-secondary: #7a8fa8;
    --text-muted: #3d5068;
    --accent-cyan: #00d2e6;
    --accent-cyan-bright: #0ef;
    --accent-cyan-dim: rgba(0,210,230,0.08);
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  .login-page {
    min-height: 100vh;
    width: 100%;
    background: #060d16;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-family: 'Crimson Pro', Georgia, serif;
    color: var(--text-primary);
    position: relative;
    overflow: hidden;
  }

  /* ANIMATED BACKGROUND */
  .bg-canvas {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
  }

  /* radial glow top-center */
  .bg-glow {
    position: absolute;
    top: -120px; left: 50%;
    transform: translateX(-50%);
    width: 700px; height: 500px;
    background: radial-gradient(ellipse at 50% 30%,
      rgba(0,188,212,0.09) 0%,
      rgba(0,100,160,0.04) 50%,
      transparent 75%);
    pointer-events: none;
  }

  /* floating dots */
  .dot {
    position: absolute;
    border-radius: 50%;
    background: var(--accent-cyan);
    animation: floatDot linear infinite;
    opacity: 0;
  }
  @keyframes floatDot {
    0%   { opacity: 0; transform: translateY(0) scale(1); }
    10%  { opacity: 0.5; }
    90%  { opacity: 0.3; }
    100% { opacity: 0; transform: translateY(-60px) scale(0.6); }
  }

  /* grid lines */
  .bg-grid {
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(rgba(0,188,212,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,188,212,0.03) 1px, transparent 1px);
    background-size: 60px 60px;
    mask-image: radial-gradient(ellipse 80% 80% at 50% 50%, black 30%, transparent 100%);
  }

  /* BACK BUTTON */
  .back-btn {
    position: fixed;
    top: 28px; left: 32px;
    display: flex;
    align-items: center;
    gap: 8px;
    background: none;
    border: none;
    color: var(--text-secondary);
    font-family: 'Crimson Pro', serif;
    font-size: 15px;
    cursor: pointer;
    z-index: 10;
    transition: color 0.2s;
    letter-spacing: 0.04em;
  }
  .back-btn:hover { color: var(--text-primary); }

  /* MAIN CONTENT */
  .login-content {
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 100%;
    max-width: 500px;
    padding: 24px;
  }

  /* LOGO */
  .logo-area {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin-bottom: 36px;
    animation: fadeDown 0.7s ease both;
  }
  @keyframes fadeDown {
    from { opacity: 0; transform: translateY(-16px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .logo-icon {
    width: 56px; height: 56px;
    color: var(--accent-cyan);
    margin-bottom: 14px;
    filter: drop-shadow(0 0 18px rgba(0,210,230,0.4));
  }
  .logo-name {
    font-family: 'Cinzel', serif;
    font-size: 26px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #fff;
    margin-bottom: 6px;
  }
  .logo-sub {
    font-size: 15px;
    color: var(--text-secondary);
    letter-spacing: 0.03em;
    font-weight: 300;
  }

  /* CARD */
  .login-card {
    width: 100%;
    background: rgba(13, 21, 36, 0.85);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 32px 28px 28px;
    backdrop-filter: blur(20px);
    box-shadow: 0 24px 64px rgba(0,0,0,0.5), 0 0 0 1px rgba(0,210,230,0.05);
    animation: fadeUp 0.7s ease 0.1s both;
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  /* INFO BOX */
  .info-box {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: rgba(0,210,230,0.06);
    border: 1px solid rgba(0,210,230,0.18);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 26px;
  }
  .info-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--accent-cyan);
    flex-shrink: 0;
    margin-top: 5px;
    box-shadow: 0 0 6px var(--accent-cyan);
  }
  .info-text {
    font-size: 14px;
    color: var(--text-secondary);
    line-height: 1.55;
    font-weight: 300;
  }
  .info-text span {
    color: var(--accent-cyan);
    font-weight: 400;
  }

  /* FORM */
  .form-group {
    margin-bottom: 20px;
  }
  .form-label {
    display: block;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 8px;
  }
  .input-wrap {
    position: relative;
    display: flex;
    align-items: center;
  }
  .input-icon {
    position: absolute;
    left: 14px;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    pointer-events: none;
    transition: color 0.2s;
  }
  .form-input {
    width: 100%;
    background: var(--bg-input);
    border: 1px solid var(--border-input);
    border-radius: 8px;
    padding: 13px 14px 13px 42px;
    color: var(--text-primary);
    font-family: 'Crimson Pro', serif;
    font-size: 16px;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
    letter-spacing: 0.03em;
  }
  .form-input::placeholder { color: var(--text-muted); }
  .form-input:focus {
    border-color: var(--border-focus);
    box-shadow: 0 0 0 3px rgba(0,210,230,0.08);
  }
  .form-input:focus + .input-icon,
  .input-wrap:focus-within .input-icon { color: var(--accent-cyan); }

  /* reorder icon inside for correct z */
  .input-wrap .form-input { order: 1; }
  .input-wrap .input-icon { order: 0; z-index: 1; }

  /* OTP BUTTON */
  .otp-btn {
    width: 100%;
    padding: 14px;
    background: var(--accent-cyan);
    border: none;
    border-radius: 8px;
    color: #020d14;
    font-family: 'Cinzel', serif;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.18em;
    cursor: pointer;
    margin-top: 8px;
    margin-bottom: 24px;
    transition: all 0.2s;
    position: relative;
    overflow: hidden;
  }
  .otp-btn::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.15) 50%, transparent 100%);
    transform: translateX(-100%);
    transition: transform 0.4s ease;
  }
  .otp-btn:hover {
    background: var(--accent-cyan-bright);
    box-shadow: 0 4px 24px rgba(0,210,230,0.4);
    transform: translateY(-1px);
  }
  .otp-btn:hover::after { transform: translateX(100%); }
  .otp-btn:active { transform: translateY(0); }
  .otp-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
    transform: none;
  }

  /* SECURITY BADGES */
  .security-badges {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 20px;
    padding-top: 6px;
    border-top: 1px solid var(--border);
  }
  .badge {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-secondary);
    letter-spacing: 0.04em;
  }
  .badge-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #00e676;
    box-shadow: 0 0 5px #00e676;
  }
  .badge svg { color: var(--accent-cyan); opacity: 0.7; }

  /* FOOTER */
  .login-footer {
    margin-top: 28px;
    font-size: 13px;
    color: var(--text-muted);
    letter-spacing: 0.04em;
    animation: fadeUp 0.7s ease 0.25s both;
  }
  .login-footer a {
    color: var(--text-muted);
    text-decoration: none;
    transition: color 0.2s;
  }
  .login-footer a:hover { color: var(--text-secondary); }
  .login-footer span { margin: 0 6px; }

  .logo-area--otp {
    margin-bottom: 28px;
  }
  .logo-row {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 10px;
  }
  .otp-title {
    font-family: 'Cinzel', serif;
    font-size: 20px;
    font-weight: 600;
    color: #fff;
    text-align: center;
    margin-bottom: 12px;
    letter-spacing: 0.04em;
  }
  .verify-btn {
    background: linear-gradient(90deg, #0097a7 0%, #00bcd4 50%, #00e5ff 100%) !important;
    letter-spacing: 0.2em !important;
    font-size: 13px !important;
  }
  .verify-btn:hover {
    background: linear-gradient(90deg, #00acc1 0%, #00d2e6 50%, #18ffff 100%) !important;
    box-shadow: 0 4px 32px rgba(0,210,230,0.5) !important;
  }

  .otp-step {
    animation: fadeUp 0.4s ease both;
  }
  .otp-header {
    text-align: center;
    margin-bottom: 32px;
  }
  .otp-header p {
    font-size: 16px;
    color: var(--text-secondary);
    font-weight: 300;
    line-height: 1.65;
  }
  .otp-header strong { color: var(--accent-cyan); font-weight: 400; }
  .otp-boxes {
    display: flex;
    gap: 10px;
    justify-content: center;
    margin-bottom: 24px;
  }
  .otp-box {
    width: 58px; height: 66px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px;
    text-align: center;
    font-family: 'Cinzel', serif;
    font-size: 24px;
    color: var(--text-primary);
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s, background 0.2s;
    caret-color: var(--accent-cyan);
  }
  .otp-box:focus {
    border-color: var(--border-focus);
    box-shadow: 0 0 0 3px rgba(0,210,230,0.1);
    background: rgba(0,210,230,0.04);
  }
  .resend-row {
    text-align: center;
    margin-bottom: 20px;
    font-size: 14px;
    color: var(--text-muted);
  }
  .resend-btn {
    background: none;
    border: none;
    color: var(--accent-cyan);
    font-family: 'Crimson Pro', serif;
    font-size: 14px;
    cursor: pointer;
    padding: 0;
    margin-left: 4px;
  }
  .resend-btn:disabled { color: var(--text-muted); cursor: not-allowed; }

  .success-state {
    text-align: center;
    padding: 20px 0;
    animation: fadeUp 0.5s ease both;
  }
  .success-icon {
    width: 64px; height: 64px;
    border-radius: 50%;
    background: rgba(0,230,118,0.1);
    border: 1.5px solid rgba(0,230,118,0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #00e676;
    margin: 0 auto 16px;
    animation: scaleIn 0.4s ease both;
  }
  @keyframes scaleIn {
    from { transform: scale(0.6); opacity: 0; }
    to   { transform: scale(1); opacity: 1; }
  }
  .success-title {
    font-family: 'Cinzel', serif;
    font-size: 18px;
    color: #fff;
    margin-bottom: 8px;
  }
  .success-sub {
    font-size: 15px;
    color: var(--text-secondary);
    font-weight: 300;
  }
`;

// SVG icons
const ShieldIcon = () => (
  <svg className="logo-icon" viewBox="0 0 48 56" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M24 2L4 10V26C4 38 13 48.5 24 52C35 48.5 44 38 44 26V10L24 2Z"
      stroke="currentColor" strokeWidth="2.5" fill="rgba(0,210,230,0.08)" strokeLinejoin="round"/>
    <path d="M15 27l6 6 12-12" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/>
  </svg>
);
const CardIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/>
  </svg>
);
const UserIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>
  </svg>
);
const SmallShieldIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  </svg>
);
const ArrowLeft = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/>
  </svg>
);
const ShieldIconSmall = () => (
  <svg width="36" height="42" viewBox="0 0 48 56" fill="none" xmlns="http://www.w3.org/2000/svg" style={{color:"var(--accent-cyan)", filter:"drop-shadow(0 0 10px rgba(0,210,230,0.4))"}}>
    <path d="M24 2L4 10V26C4 38 13 48.5 24 52C35 48.5 44 38 44 26V10L24 2Z"
      stroke="currentColor" strokeWidth="2.5" fill="rgba(0,210,230,0.08)" strokeLinejoin="round"/>
    <path d="M15 27l6 6 12-12" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/>
  </svg>
);
const CheckIcon = () => (
  <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
);

// Floating dot config
const DOTS = [
  { top: "12%", left: "8%",  size: 5, dur: 6,  delay: 0   },
  { top: "20%", left: "88%", size: 4, dur: 8,  delay: 1   },
  { top: "35%", left: "5%",  size: 3, dur: 7,  delay: 2.5 },
  { top: "60%", left: "92%", size: 5, dur: 9,  delay: 0.5 },
  { top: "72%", left: "15%", size: 4, dur: 6,  delay: 3   },
  { top: "80%", left: "80%", size: 3, dur: 7,  delay: 1.5 },
  { top: "45%", left: "96%", size: 4, dur: 8,  delay: 4   },
  { top: "88%", left: "50%", size: 3, dur: 6,  delay: 2   },
  { top: "15%", left: "55%", size: 3, dur: 9,  delay: 3.5 },
  { top: "50%", left: "3%",  size: 4, dur: 7,  delay: 1   },
  { top: "68%", left: "60%", size: 3, dur: 8,  delay: 4.5 },
  { top: "30%", left: "70%", size: 4, dur: 6,  delay: 2   },
];

function formatAadhaar(val) {
  const digits = val.replace(/\D/g, "").slice(0, 12);
  return digits.replace(/(\d{4})(?=\d)/g, "$1-");
}

export default function LoginPage() {
  const navigate = useNavigate();
  const [step, setStep] = useState("form"); // "form" | "otp" | "success"
  const [aadhaar, setAadhaar] = useState("");
  const [fullName, setFullName] = useState("");
  const [otp, setOtp] = useState(["", "", "", "", "", ""]);
  const [countdown, setCountdown] = useState(0);
  const otpRefs = useRef([]);

  // Route guard: if already logged in, go to profile
  useEffect(() => {
    if (localStorage.getItem("ds_user")) {
      navigate("/profile", { replace: true });
    }
  }, [navigate]);

  // Countdown timer for resend
  useEffect(() => {
    if (countdown <= 0) return;
    const t = setTimeout(() => setCountdown(c => c - 1), 1000);
    return () => clearTimeout(t);
  }, [countdown]);

  const handleAadhaarChange = (e) => {
    setAadhaar(formatAadhaar(e.target.value));
  };

  const handleSendOtp = async () => {
    if (!aadhaar || !fullName) return;
    try {
      const cleanAadhaar = aadhaar.replace(/\D/g, "");
      const payload = { aadhaar: cleanAadhaar, name: fullName };
      
      console.log('Sending OTP request with payload:', payload);
      
      const res = await fetch('/register/send-otp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      console.log('OTP response status:', res.status, res.statusText);

      if (!res.ok) {
        const errorText = await res.text();
        console.error('send-otp failed:', res.status, errorText);
        alert(`Failed to send OTP (${res.status}). Please try again.`);
        return;
      }

      const data = await res.json();
      console.log('OTP response data:', data);
      
      if (data && data.status === 'otp_sent') {
        // If backend returns OTP (development), surface it for testing
        if (data.otp) {
          console.log('Dev OTP:', data.otp);
          // show a transient alert so you can test immediately
          alert('Dev OTP: ' + data.otp);
        }

        // persist minimal user info for the verification step
        localStorage.setItem('ds_aadhaar', cleanAadhaar);
        localStorage.setItem('ds_name', fullName);

        setStep('otp');
        setCountdown(30);
      } else {
        console.error('unexpected response', data);
        alert('Failed to send OTP. Please try again.');
      }
    } catch (err) {
      console.error('Error sending OTP:', err);
      alert('Error sending OTP. Check console for details: ' + err.message);
    }
  };

  const handleOtpChange = (i, val) => {
    const digit = val.replace(/\D/g, "").slice(-1);
    const next = [...otp];
    next[i] = digit;
    setOtp(next);
    if (digit && i < 5) otpRefs.current[i + 1]?.focus();
  };

  const handleOtpKey = (i, e) => {
    if (e.key === "Backspace" && !otp[i] && i > 0) {
      otpRefs.current[i - 1]?.focus();
    }
  };

  const handleVerify = async () => {
    if (otp.join("").length < 6) return;
    try {
      const cleanAadhaar = aadhaar.replace(/\D/g, "");
      const payload = { aadhaar: cleanAadhaar, otp: otp.join("") };
      
      console.log('Sending verify OTP request');
      
      const res = await fetch('/register/verify-otp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      console.log('Verify response status:', res.status);

      if (!res.ok) {
        const errorText = await res.text();
        console.error('verify-otp failed:', res.status, errorText);
        alert(`Failed to verify OTP (${res.status}). Please try again.`);
        return;
      }

      const data = await res.json();
      console.log('Verify response data:', data);
      
      if (data && data.status === 'verified') {
        // Persist auth state
        localStorage.setItem('ds_user', JSON.stringify({ aadhaar: cleanAadhaar, name: fullName }));
        window.dispatchEvent(new Event("ds-auth-changed"));

        setStep('success');
        // short delay so user sees success card, then start verification flow
        setTimeout(() => navigate('/verify'), 900);
      } else {
        alert('OTP verification failed.');
      }
    } catch (err) {
      console.error('Error verifying OTP:', err);
      alert('Error verifying OTP. Check console for details: ' + err.message);
    }
  };

  const handleResend = () => {
    setOtp(["", "", "", "", "", ""]);
    setCountdown(30);
  };

  return (
    <>
      <style>{styles}</style>
      <div className="login-page">

        {/* Background */}
        <div className="bg-canvas">
          <div className="bg-grid" />
          <div className="bg-glow" />
          {DOTS.map((d, i) => (
            <div key={i} className="dot" style={{
              top: d.top, left: d.left,
              width: d.size, height: d.size,
              animationDuration: `${d.dur}s`,
              animationDelay: `${d.delay}s`,
            }} />
          ))}
        </div>

        {/* Back */}
        <button className="back-btn" onClick={() => step === "otp" ? setStep("form") : navigate("/")}>
          <ArrowLeft /> Back
        </button>

        {/* Main */}
        <div className="login-content">

          {/* Logo */}
          <div className={step === "otp" ? "logo-area logo-area--otp" : "logo-area"}>
            {step === "otp" ? (
              <>
                <div className="logo-row">
                  <ShieldIconSmall />
                  <div className="logo-name">DeepShield</div>
                </div>
                <div className="logo-sub">Two-factor authentication</div>
              </>
            ) : (
              <>
                <ShieldIcon />
                <div className="logo-name">DeepShield</div>
                <div className="logo-sub">Verify your identity to continue</div>
              </>
            )}
          </div>

          {/* Card */}
          <div className="login-card">

            {/* STEP: FORM */}
            {step === "form" && (
              <>
                <div className="info-box">
                  <div className="info-dot" />
                  <div className="info-text">
                    Enter your <span>12-digit Aadhaar ID</span> and registered name
                    to receive an OTP
                  </div>
                </div>

                <div className="form-group">
                  <label className="form-label">Aadhaar ID</label>
                  <div className="input-wrap">
                    <div className="input-icon"><CardIcon /></div>
                    <input
                      className="form-input"
                      type="text"
                      placeholder="XXXX-XXXX-XXXX"
                      value={aadhaar}
                      onChange={handleAadhaarChange}
                      maxLength={14}
                      inputMode="numeric"
                    />
                  </div>
                </div>

                <div className="form-group">
                  <label className="form-label">Full Name</label>
                  <div className="input-wrap">
                    <div className="input-icon"><UserIcon /></div>
                    <input
                      className="form-input"
                      type="text"
                      placeholder="As per Aadhaar card"
                      value={fullName}
                      onChange={e => setFullName(e.target.value)}
                    />
                  </div>
                </div>

                <button
                  className="otp-btn"
                  onClick={handleSendOtp}
                  disabled={aadhaar.replace(/\D/g,"").length < 12 || !fullName.trim()}
                >
                  Send OTP
                </button>

                <div className="security-badges">
                  <div className="badge">
                    <div className="badge-dot" />
                    Secure Connection
                  </div>
                  <div className="badge">
                    <SmallShieldIcon />
                    256-bit SSL
                  </div>
                </div>
              </>
            )}

            {/* STEP: OTP */}
            {step === "otp" && (
              <div className="otp-step">
                <div className="otp-header">
                  <h3 className="otp-title">Enter Verification Code</h3>
                  <p>
                    A 6-digit OTP has been sent to the mobile number linked<br />
                    with Aadhaar <strong style={{color:"var(--accent-cyan)", fontWeight:400}}>{aadhaar}</strong> for <strong style={{color:"#fff", fontWeight:600}}>{fullName.split(" ")[0] || "you"}</strong>
                  </p>
                </div>

                <div className="otp-boxes">
                  {otp.map((digit, i) => (
                    <input
                      key={i}
                      ref={el => otpRefs.current[i] = el}
                      className="otp-box"
                      type="text"
                      inputMode="numeric"
                      maxLength={1}
                      value={digit}
                      onChange={e => handleOtpChange(i, e.target.value)}
                      onKeyDown={e => handleOtpKey(i, e)}
                    />
                  ))}
                </div>

                <div className="resend-row">
                  {countdown > 0
                    ? <>Resend OTP in <span style={{color:"var(--accent-cyan)", fontWeight:600}}>{countdown}s</span></>
                    : <>Didn't receive it?
                      <button className="resend-btn" onClick={handleResend}>Resend OTP</button>
                    </>
                  }
                </div>

                <button
                  className="otp-btn verify-btn"
                  onClick={handleVerify}
                  disabled={otp.join("").length < 6}
                >
                  Verify OTP
                </button>

                <div className="security-badges">
                  <div className="badge">
                    <div className="badge-dot" />
                    Secure Connection
                  </div>
                  <div className="badge">
                    <SmallShieldIcon />
                    256-bit SSL
                  </div>
                </div>
              </div>
            )}

            {/* STEP: SUCCESS */}
            {step === "success" && (
              <div className="success-state">
                <div className="success-icon"><CheckIcon /></div>
                <div className="success-title">Identity Verified</div>
                <p className="success-sub">Welcome back, {fullName.split(" ")[0]}.<br />Redirecting to your dashboard…</p>
              </div>
            )}

          </div>

          {/* Footer */}
          <div className="login-footer">
            Protected by DeepShield
            <span>·</span>
            <a href="#">Terms</a>
            <span>·</span>
            <a href="#">Privacy</a>
          </div>

        </div>
      </div>
    </>
  );
}
