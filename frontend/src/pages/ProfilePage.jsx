import { useLocation, useNavigate } from "react-router-dom";
import { useEffect, useState } from "react";
import NavBar from "../components/NavBar";
import { jwtHeaders } from "../utils/callApi";
import { ActivityIcon, CheckIcon, CloseIcon, EyeIcon, ScanFaceIcon } from "../components/icons";

const styles = `
  .pp { flex: 1; background: var(--ds-bg); color: var(--ds-text); font-family: var(--font-sans); }
  .pp-inner { max-width: 1080px; margin: 0 auto; padding: var(--sp-8) var(--sp-6) var(--sp-16); }

  /* Header card: avatar, name, masked phone, primary actions. */
  .pp-header { display: flex; align-items: center; gap: var(--sp-4); flex-wrap: wrap;
               padding: var(--sp-6); margin-bottom: var(--sp-6);
               background: var(--ds-surface); border: 1px solid var(--ds-border); border-radius: var(--r-lg); }
  .avatar { display: grid; place-items: center; width: 56px; height: 56px; border-radius: 50%; flex-shrink: 0;
            background: var(--ds-accent-soft); color: var(--ds-accent); font-size: var(--fs-20); font-weight: 600; }
  .pp-who { flex: 1; min-width: 180px; }
  .user-name { font-size: var(--fs-20); font-weight: 600; letter-spacing: -0.01em; color: var(--ds-text); }
  .user-id { font-size: var(--fs-14); color: var(--ds-muted); font-variant-numeric: tabular-nums; }
  .pp-actions { display: flex; gap: var(--sp-2); flex-wrap: wrap; }

  .pp-section-title { margin: 0 0 var(--sp-3); font-size: var(--fs-16); font-weight: 600; }

  .pp-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--sp-4); align-items: start; }
  @media (max-width: 900px) { .pp-grid { grid-template-columns: 1fr; } }

  .status-card { display: flex; flex-direction: column; gap: var(--sp-3); padding: var(--sp-6);
                 background: var(--ds-surface); border: 1px solid var(--ds-border); border-radius: var(--r-lg); }
  .status-top { display: flex; align-items: center; justify-content: space-between; gap: var(--sp-2); }
  .status-kicker { display: flex; align-items: center; gap: var(--sp-2); font-size: var(--fs-14); color: var(--ds-muted); font-weight: 500; }
  .status-kicker svg { color: var(--ds-muted); }
  .status-label { font-size: var(--fs-16); font-weight: 600; line-height: 1.35; color: var(--ds-text); }
  .status-score { font-size: var(--fs-14); color: var(--ds-muted); line-height: 1.5; }
  .status-score.error { color: var(--ds-danger); }
  .progress { height: 6px; border-radius: 3px; background: var(--ds-elevated); overflow: hidden; }
  .progress > span { display: block; height: 100%; border-radius: 3px; background: var(--ds-accent); transition: width .3s ease; }
  .progress.ok > span { background: var(--ds-success); }

  .prompt-list { list-style: none; margin: 0; padding: 0; }
  .prompt-list li { display: flex; align-items: center; gap: var(--sp-2); padding: 6px 0;
                    border-bottom: 1px solid var(--ds-border); font-size: var(--fs-14); }
  .prompt-list li:last-child { border-bottom: none; }
  .p-icon { display: inline-flex; }
  .p-icon.ok { color: var(--ds-success); }
  .p-icon.fail { color: var(--ds-danger); }
  .integrity { padding-top: var(--sp-3); border-top: 1px solid var(--ds-border); font-size: var(--fs-14); }
  .integrity.ok { color: var(--ds-success); }
  .integrity.fail { color: var(--ds-danger); }

  .pp-footer { display: flex; align-items: center; justify-content: space-between; gap: var(--sp-3);
               flex-wrap: wrap; margin-top: var(--sp-6); }
  .pp-footer .btn { padding-left: 0; }
  .logout-link { background: none; border: none; padding: 0; cursor: pointer; font-size: var(--fs-14);
                 color: var(--ds-muted); font-family: var(--font-sans); transition: color var(--ease); }
  .logout-link:hover { color: var(--ds-text); }
`;

function initialOf(name) {
  const first = String(name || "").trim()[0];
  return first ? first.toUpperCase() : "?";
}

function maskPhone(raw) {
  if (!raw || raw.length < 4) return "•••• ••••";
  const last4 = raw.slice(-4);
  return `•••• •••• ${last4}`;
}

export default function ProfilePage() {
  const location = useLocation();
  const navigate = useNavigate();

  const name = localStorage.getItem("ds_name") || "";
  const phone = localStorage.getItem("ds_phone") || "";
  const token = localStorage.getItem("ds_token") || "";

  const state = location.state || {};
  const promptResults = state.prompts || [];
  const sessionInfo = state.session || null;
  const [profile, setProfile] = useState(null);
  const [profileLoading, setProfileLoading] = useState(true);
  const [profileError, setProfileError] = useState("");

  useEffect(() => {
    if (!name || !phone || !token) {
      navigate("/login", { replace: true });
      return undefined;
    }

    let active = true;
    const loadProfile = async () => {
      try {
        const response = await fetch("/profile", { headers: jwtHeaders() });
        const result = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(result.detail || `Profile request failed (${response.status})`);
        }
        if (active) setProfile(result);
      } catch (error) {
        if (active) {
          setProfileError(error instanceof Error ? error.message : "Could not load profile status");
        }
      } finally {
        if (active) setProfileLoading(false);
      }
    };

    loadProfile();
    return () => {
      active = false;
    };
  }, [name, phone, token, navigate]);

  const identity = profile?.identity_verification;
  const identityVerified = identity?.status === "verified";
  const identityCallEligible = identity?.call_eligible === true;
  const baseline = profile?.behavioral_baseline;
  const gaze = profile?.gaze_verification;
  const baselineLabel = {
    established: "Established",
    provisional: "Provisional",
    not_started: "Not started",
    unavailable: "Unavailable",
  }[baseline?.status] || "Unavailable";

  const handleLogout = () => {
    localStorage.removeItem("ds_user");
    localStorage.removeItem("ds_phone");
    localStorage.removeItem("ds_name");
    localStorage.removeItem("ds_token");
    window.dispatchEvent(new Event("ds-auth-changed"));
    navigate("/");
  };

  if (!name || !phone || !token) return null;

  const pct = (part, whole) => (
    Number.isFinite(part) && Number.isFinite(whole) && whole > 0
      ? `${Math.max(0, Math.min(100, (part / whole) * 100))}%`
      : "0%"
  );
  const identityPill = profileLoading
    ? ["pill-neutral", "Loading"]
    : identityVerified ? ["pill-success", "Verified"] : ["pill-warning", "Incomplete"];
  const baselinePill = profileLoading
    ? ["pill-neutral", "Loading"]
    : baseline?.status === "established" ? ["pill-success", "Established"] : ["pill-warning", baselineLabel];

  return (
    <>
      <style>{styles}</style>
      <div className="pp">
        <NavBar />
        <div className="pp-inner">

          {/* Avatar + info + primary actions */}
          <div className="pp-header">
            <div className="avatar" aria-hidden="true">{initialOf(name)}</div>
            <div className="pp-who">
              <div className="user-name">{name || "User"}</div>
              <div className="user-id">{maskPhone(phone)}</div>
            </div>
            <div className="pp-actions">
              <button className="btn btn-secondary btn-lg action-btn" onClick={() => navigate("/verify")}>
                Redo verification
              </button>
              <button
                className="btn btn-primary btn-lg action-btn"
                onClick={() => navigate("/call/join")}
                disabled={!identityCallEligible || profileLoading || Boolean(profileError)}
              >
                Join a call
              </button>
            </div>
          </div>

          <h2 className="pp-section-title">Verification status</h2>
          <div className="pp-grid">
            {/* Identity verification status */}
            <div className="status-card">
              <div className="status-top">
                <div className="status-kicker"><ScanFaceIcon size={18} />Identity</div>
                <span className={`pill ${identityPill[0]}`}>{identityPill[1]}</span>
              </div>
              <div className="status-label">
                {profileLoading
                  ? "Loading identity status"
                  : identityVerified
                    ? "Identity verified"
                    : "Identity verification incomplete"}
              </div>
              {profileLoading && <div className="progress skeleton" aria-hidden="true" />}
              {profileError && (
                <div className="status-score error" role="alert">
                  Could not load verification status: {profileError}
                </div>
              )}
              {identity && (
                <>
                  <div className={`progress ${identityVerified ? "ok" : ""}`} aria-hidden="true">
                    <span style={{ width: pct(identity.checks_passed, identity.checks_required) }} />
                  </div>
                  <div className="status-score">
                    {identity.checks_passed} / {identity.checks_required} identity checks passed
                  </div>
                </>
              )}
              {identity?.development_partial_access && (
                <div className="status-score" role="status">
                  Development-only call access is enabled after {identity.call_checks_required} of {identity.checks_required} checks;
                  identity remains incomplete until all checks pass.
                </div>
              )}
              {promptResults.length > 0 && (
                <>
                  <div className="status-score">Latest enrollment attempt</div>
                  <ul className="prompt-list">
                    {promptResults.map((r, i) => (
                      <li key={i}>
                        <span className={`p-icon ${r.ok ? "ok" : "fail"}`}>
                          {r.ok ? <CheckIcon size={16} /> : <CloseIcon size={16} />}
                        </span>
                        {(r.prompt || "").replace(/_/g, " ")}
                      </li>
                    ))}
                  </ul>
                </>
              )}
              {!profileLoading && !profileError && !identity && (
                <div className="status-score">Identity status is unavailable.</div>
              )}
              {sessionInfo && (
                sessionInfo.continuity_ok && sessionInfo.identity_consistent ? (
                  <div className="integrity ok">Latest attempt integrity: OK</div>
                ) : (
                  <div className="integrity fail">Latest attempt integrity: FAILED (possible replay)</div>
                )
              )}
            </div>

            {/* Gaze verification is performed for each call. */}
            <div className="status-card">
              <div className="status-top">
                <div className="status-kicker"><EyeIcon size={18} />Gaze check</div>
                <span className="pill pill-accent">Every call</span>
              </div>
              <div className="status-label">Gaze verification</div>
              <div className="status-score">
                {gaze?.required_dots ?? 2} gaze checks are required for every call.
                Completion is evaluated when joining.
              </div>
            </div>

            {/* Behavioral baseline status is independent of identity eligibility. */}
            <div className="status-card">
              <div className="status-top">
                <div className="status-kicker"><ActivityIcon size={18} />Behaviour baseline</div>
                <span className={`pill ${baselinePill[0]}`}>{baselinePill[1]}</span>
              </div>
              <div className="status-label">
                Behavioral baseline: {profileLoading ? "Loading" : baselineLabel}
              </div>
              {profileLoading && <div className="progress skeleton" aria-hidden="true" />}
              {baseline && (
                <>
                  <div className={`progress ${baseline.status === "established" ? "ok" : ""}`} aria-hidden="true">
                    <span style={{ width: pct(baseline.eligible_sessions, baseline.required_sessions) }} />
                  </div>
                  <div className="status-score">
                    {baseline.eligible_sessions} / {baseline.required_sessions} eligible sessions
                  </div>
                </>
              )}
              <div className="status-score">
                This status is separate from identity verification and does not by itself block joining a call.
              </div>
            </div>
          </div>

          <div className="pp-footer">
            <button className="btn btn-ghost action-btn disabled" disabled>
              Meeting history (coming soon)
            </button>
            {/* Logout */}
            <button className="logout-link" onClick={handleLogout}>
              Log out
            </button>
          </div>

        </div>
      </div>
    </>
  );
}
