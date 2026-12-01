import { useState, useEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import { ArrowLeftIcon, CheckIcon, LockIcon, PhoneIcon, ShieldIcon, UserIcon } from "../components/icons";

const styles = `
  .login-page { flex: 1; position: relative; display: flex; align-items: center; justify-content: center;
                padding: var(--sp-16) var(--sp-4) var(--sp-8); background: var(--ds-bg);
                color: var(--ds-text); font-family: var(--font-sans); }

  .back-btn { position: absolute; top: var(--sp-4); left: var(--sp-4); }

  .login-content { width: 100%; max-width: 420px; }

  .logo-area { display: flex; flex-direction: column; align-items: center; text-align: center; margin-bottom: var(--sp-6); }
  .logo-mark { display: grid; place-items: center; width: 44px; height: 44px; margin-bottom: var(--sp-4);
               border-radius: var(--r-md); background: var(--ds-accent); color: #fff; }
  .logo-name { font-size: var(--fs-24); font-weight: 600; letter-spacing: -0.01em; color: var(--ds-text); }
  .logo-sub { margin-top: var(--sp-1); font-size: var(--fs-14); color: var(--ds-muted); }

  .login-card { background: var(--ds-surface); border: 1px solid var(--ds-border); border-radius: var(--r-lg);
                padding: var(--sp-8); }

  .session-notice { margin: 0 0 var(--sp-4); padding: var(--sp-3) var(--sp-4); border-radius: var(--r-md);
                    background: var(--ds-warning-soft); border: 1px solid var(--ds-warning);
                    font-size: var(--fs-14); color: var(--ds-text); }

  .info-text { margin: 0 0 var(--sp-6); font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.5; }

  .form-group { margin-bottom: var(--sp-4); }
  .input-wrap { position: relative; }
  .input-icon { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); display: flex;
                color: var(--ds-faint); pointer-events: none; }
  .input-wrap .input { padding-left: 40px; }

  .otp-btn { margin-top: var(--sp-2); }

  .security-badges { display: flex; justify-content: center; gap: var(--sp-4); margin-top: var(--sp-6);
                     font-size: var(--fs-12); color: var(--ds-muted); }
  .badge { display: inline-flex; align-items: center; gap: 6px; }

  .otp-title { margin: 0 0 var(--sp-2); font-size: var(--fs-20); font-weight: 600; }
  .otp-header p { margin: 0 0 var(--sp-6); font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.6; }
  .otp-header strong { color: var(--ds-text); font-weight: 500; }

  .otp-boxes { display: grid; grid-template-columns: repeat(6, 1fr); gap: var(--sp-2); margin-bottom: var(--sp-4); }
  .otp-box { width: 100%; height: 56px; padding: 0; text-align: center; border: 1px solid var(--ds-border);
             border-radius: var(--r-sm); background: var(--ds-bg); color: var(--ds-text);
             font-family: var(--font-mono); font-size: var(--fs-24); font-weight: 600;
             caret-color: var(--ds-accent); transition: border-color var(--ease), box-shadow var(--ease); }
  .otp-box:hover { border-color: var(--ds-border-strong); }
  .otp-box:focus, .otp-box:focus-visible { outline: none; border-color: var(--ds-accent); box-shadow: 0 0 0 3px var(--ds-accent-soft); }

  .resend-row { display: flex; align-items: center; justify-content: center; gap: 6px; margin-bottom: var(--sp-4);
                font-size: var(--fs-14); color: var(--ds-muted); font-variant-numeric: tabular-nums; }
  .resend-row .count { color: var(--ds-text); font-weight: 500; }
  .resend-btn { background: none; border: none; padding: 0; cursor: pointer; color: var(--ds-accent);
                font-size: var(--fs-14); font-weight: 500; font-family: var(--font-sans); }
  .resend-btn:hover { text-decoration: underline; }

  .success-state { display: flex; flex-direction: column; align-items: center; text-align: center; padding: var(--sp-4) 0; }
  .success-icon { display: grid; place-items: center; width: 56px; height: 56px; margin-bottom: var(--sp-4);
                  border-radius: 50%; background: var(--ds-success-soft); color: var(--ds-success); }
  .success-title { font-size: var(--fs-20); font-weight: 600; margin-bottom: var(--sp-2); }
  .success-sub { margin: 0; font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.6; }

  .login-footer { display: flex; justify-content: center; gap: var(--sp-2); margin-top: var(--sp-6);
                  font-size: var(--fs-12); color: var(--ds-faint); }
  .login-footer a { color: var(--ds-muted); text-decoration: none; }
  .login-footer a:hover { color: var(--ds-text); }
`;

function formatPhone(val) {
  const trimmed = val.trim();
  if (trimmed.startsWith("+91")) {
    return `+91 ${trimmed.slice(3).replace(/\D/g, "").slice(0, 10)}`.trim();
  }
  return trimmed.replace(/\D/g, "").slice(0, 10);
}

export default function LoginPage() {
  const navigate = useNavigate();
  // e.g. "Session expired, please log in again" from SessionExpiryRedirect.
  const notice = useLocation().state?.notice || "";
  const [step, setStep] = useState("form"); // "form" | "otp" | "success"
  const [phone, setPhone] = useState("");
  const [fullName, setFullName] = useState("");
  const [otp, setOtp] = useState(["", "", "", "", "", ""]);
  const [countdown, setCountdown] = useState(0);
  const otpRefs = useRef([]);

  // Route guard: if already logged in, go to profile. Needs the token too:
  // ds_user alone (token gone) would bounce back here from /profile forever.
  useEffect(() => {
    if (localStorage.getItem("ds_user") && localStorage.getItem("ds_token")) {
      navigate("/profile", { replace: true });
    }
  }, [navigate]);

  // Countdown timer for resend
  useEffect(() => {
    if (countdown <= 0) return;
    const t = setTimeout(() => setCountdown(c => c - 1), 1000);
    return () => clearTimeout(t);
  }, [countdown]);

  const handlePhoneChange = (e) => {
    setPhone(formatPhone(e.target.value));
  };

  const handleSendOtp = async () => {
    const normalizedPhone = phone.replace(/\s/g, "");
    if (!/^\d{10}$/.test(normalizedPhone) && !/^\+91\d{10}$/.test(normalizedPhone)) return;
    if (!fullName.trim()) return;
    try {
      const payload = { phone: normalizedPhone, name: fullName.trim() };
      const res = await fetch('/auth/send-otp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const error = await res.json().catch(() => ({}));
        const detail = error.detail;
        alert(detail === "otp_cooldown"
          ? "Please wait 30 seconds before requesting another OTP."
          : res.status === 422
            ? "Enter a valid 10-digit phone number or +91-prefixed number."
            : "Unable to send OTP. Please try again.");
        return;
      }

      const data = await res.json();
      if (data?.ok) {
        localStorage.setItem('ds_phone', normalizedPhone);
        localStorage.setItem('ds_name', fullName.trim());
        setStep('otp');
        setCountdown(30);
      }
    } catch {
      alert('Unable to reach the authentication service. Please try again.');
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
      const storedPhone = localStorage.getItem('ds_phone') || phone.replace(/\s/g, "");
      const payload = { phone: storedPhone, otp: otp.join("") };
      const res = await fetch('/auth/verify-otp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const error = await res.json().catch(() => ({}));
        alert(error.detail === "invalid_otp"
          ? "That OTP is incorrect, expired, or has used all attempts."
          : "Unable to verify OTP. Please try again.");
        return;
      }

      const data = await res.json();
      if (data?.ok && data.token) {
        localStorage.setItem('ds_token', data.token);
        localStorage.setItem('ds_user', JSON.stringify({ phone: storedPhone, name: fullName.trim() }));
        window.dispatchEvent(new Event("ds-auth-changed"));

        setStep('success');
        setTimeout(() => navigate('/verify'), 900);
      } else {
        alert('OTP verification failed. Please try again.');
      }
    } catch {
      alert('Unable to reach the authentication service. Please try again.');
    }
  };

  const handleResend = () => {
    handleSendOtp();
    setOtp(["", "", "", "", "", ""]);
  };

  return (
    <>
      <style>{styles}</style>
      <div className="login-page">

        {/* Back */}
        <button className="btn btn-ghost back-btn" onClick={() => step === "otp" ? setStep("form") : navigate("/")}>
          <ArrowLeftIcon size={16} /> Back
        </button>

        {/* Main */}
        <div className="login-content">

          {/* Logo */}
          <div className="logo-area">
            <div className="logo-mark"><ShieldIcon size={24} strokeWidth={2} /></div>
            <div className="logo-name">DeepShield</div>
            <div className="logo-sub">
              {step === "otp" ? "Two-factor authentication" : "Verify your identity to continue"}
            </div>
          </div>

          {/* Card */}
          <div className="login-card">

            {notice && step !== "success" && (
              <p className="session-notice" role="alert">{notice}</p>
            )}

            {/* STEP: FORM */}
            {step === "form" && (
              <>
                <p className="info-text">
                  Enter your registered phone number and name to receive an OTP.
                </p>

                <div className="form-group">
                  <label className="label" htmlFor="login-phone">Phone number</label>
                  <div className="input-wrap">
                    <div className="input-icon"><PhoneIcon size={16} /></div>
                    <input
                      id="login-phone"
                      className="input form-input"
                      type="text"
                      placeholder="+91 XXXXX XXXXX"
                      value={phone}
                      onChange={handlePhoneChange}
                      maxLength={14}
                      inputMode="numeric"
                      autoComplete="tel"
                    />
                  </div>
                </div>

                <div className="form-group">
                  <label className="label" htmlFor="login-name">Full name</label>
                  <div className="input-wrap">
                    <div className="input-icon"><UserIcon size={16} /></div>
                    <input
                      id="login-name"
                      className="input form-input"
                      type="text"
                      placeholder="Enter your full name"
                      value={fullName}
                      onChange={e => setFullName(e.target.value)}
                      autoComplete="name"
                    />
                  </div>
                </div>

                <button
                  className="btn btn-primary btn-lg btn-block otp-btn"
                  onClick={handleSendOtp}
                  disabled={!(phone.replace(/[\s\-.()]/g, "").match(/^(0?\d{10}|\+?91\d{10})$/)) || !fullName.trim()}
                >
                  Send OTP
                </button>

                <div className="security-badges">
                  <div className="badge"><LockIcon size={14} />Secure connection</div>
                  <div className="badge"><ShieldIcon size={14} />256-bit SSL</div>
                </div>
              </>
            )}

            {/* STEP: OTP */}
            {step === "otp" && (
              <div className="otp-step">
                <div className="otp-header">
                  <h3 className="otp-title">Enter verification code</h3>
                  <p>
                    A 6-digit OTP has been sent to the mobile number linked
                    with <strong>{phone}</strong> for <strong>{fullName.split(" ")[0] || "you"}</strong>.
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
                      aria-label={`Digit ${i + 1} of 6`}
                      autoComplete={i === 0 ? "one-time-code" : "off"}
                      onChange={e => handleOtpChange(i, e.target.value)}
                      onKeyDown={e => handleOtpKey(i, e)}
                    />
                  ))}
                </div>

                <div className="resend-row">
                  {countdown > 0
                    ? <>Resend OTP in <span className="count">{countdown}s</span></>
                    : <>Didn't receive it?
                      <button className="resend-btn" onClick={handleResend}>Resend OTP</button>
                    </>
                  }
                </div>

                <button
                  className="btn btn-primary btn-lg btn-block otp-btn verify-btn"
                  onClick={handleVerify}
                  disabled={otp.join("").length < 6}
                >
                  Verify OTP
                </button>

                <div className="security-badges">
                  <div className="badge"><LockIcon size={14} />Secure connection</div>
                  <div className="badge"><ShieldIcon size={14} />256-bit SSL</div>
                </div>
              </div>
            )}

            {/* STEP: SUCCESS */}
            {step === "success" && (
              <div className="success-state">
                <div className="success-icon"><CheckIcon size={28} strokeWidth={2.25} /></div>
                <div className="success-title">Identity verified</div>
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
