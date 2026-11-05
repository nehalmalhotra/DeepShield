import { useLocation, useNavigate } from "react-router-dom";
import { useEffect } from "react";
import NavBar from "../components/NavBar";

const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600&display=swap');

  :root {
    --bg: #060d16;
    --card: rgba(13,21,36,0.9);
    --border: rgba(255,255,255,0.08);
    --cyan: #00bcd4;
    --green: #00e676;
    --red: #e53935;
    --amber: #ffb74d;
    --text: #e8eaf0;
    --muted: #7a8fa8;
    --dimmer: #3d5068;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  .pp { min-height: 100vh; background: var(--bg); color: var(--text);
        font-family: 'Crimson Pro', Georgia, serif; overflow-x: hidden; }
  .pp::before {
    content: '';
    position: fixed; top: -10%; left: 50%; transform: translateX(-50%);
    width: 80%; height: 50%;
    background: radial-gradient(ellipse, rgba(0,212,255,.08) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
  }

  .pp-inner { position: relative; z-index: 1;
              max-width: 560px; margin: 0 auto; padding: 40px 24px 80px; }

  .avatar-wrap { text-align: center; margin-bottom: 24px; }
  .avatar {
    width: 80px; height: 80px; border-radius: 50%;
    background: rgba(0,188,212,.1); border: 2px solid rgba(0,188,212,.3);
    display: inline-flex; align-items: center; justify-content: center;
    margin-bottom: 14px;
  }
  .user-name {
    font-family: 'Cinzel', serif; font-size: 22px; font-weight: 600;
    color: #fff; margin-bottom: 4px;
  }
  .user-id { font-size: 14px; color: var(--muted); letter-spacing: .04em; }

  .status-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 28px 24px; margin-bottom: 20px;
  }
  .status-header {
    display: flex; align-items: center; gap: 10px; margin-bottom: 16px;
  }
  .status-dot { width: 10px; height: 10px; border-radius: 50%; }
  .status-dot.green { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .status-dot.amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .status-label { font-family: 'Cinzel', serif; font-size: 16px; font-weight: 600; }
  .status-label.green { color: var(--green); }
  .status-label.amber { color: var(--amber); }
  .status-score { font-size: 14px; color: var(--muted); margin-bottom: 14px; }

  .prompt-list { list-style: none; padding: 0; }
  .prompt-list li {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,.04);
    font-size: 14px;
  }
  .prompt-list li:last-child { border-bottom: none; }
  .p-icon { font-size: 14px; }
  .p-icon.ok { color: var(--green); }
  .p-icon.fail { color: var(--red); }

  .action-btn {
    display: block; width: 100%;
    padding: 14px; border: none; border-radius: 8px; cursor: pointer;
    font-family: 'Cinzel', serif; font-size: 14px; font-weight: 600;
    letter-spacing: .08em; transition: all .2s; margin-bottom: 12px;
    background: var(--cyan); color: #020d14;
  }
  .action-btn:hover { background: #00e5ff; box-shadow: 0 4px 20px rgba(0,188,212,.3); }

  .action-btn.disabled {
    background: rgba(255,255,255,.06); color: var(--dimmer);
    cursor: not-allowed; border: 1px solid var(--border);
  }
  .action-btn.disabled:hover { background: rgba(255,255,255,.06); box-shadow: none; }

  .logout-link {
    display: block; text-align: center; margin-top: 20px;
    font-size: 13px; color: var(--dimmer); cursor: pointer;
    background: none; border: none; font-family: 'Crimson Pro', serif;
    letter-spacing: .03em; transition: color .2s;
  }
  .logout-link:hover { color: var(--muted); }
`;

const AvatarSvg = () => (
  <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
    <circle cx="20" cy="14" r="8" fill="rgba(0,188,212,.5)"/>
    <path d="M6 36c0-7.73 6.27-14 14-14s14 6.27 14 14" fill="rgba(0,188,212,.3)"/>
  </svg>
);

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

  // Get verification results from router state. `total` and `passed` are
  // derived from promptResults itself — not taken from separate
  // state.total/state.passed fields — so the "N / M passed" count and the
  // rendered list can never disagree: every prompt in promptResults gets
  // a ✓/✗ row, and the count is just how many of those rows are ok===true.
  const state = location.state || {};
  const promptResults = state.prompts || [];
  const total = promptResults.length;
  const passed = promptResults.filter(r => r.ok).length;
  const allPassed = total > 0 && passed === total;
  const sessionInfo = state.session || null;

  useEffect(() => {
    if (!name || !phone || !token) {
      navigate("/login");
    }
  }, [name, phone, token, navigate]);

  const handleLogout = () => {
    localStorage.removeItem("ds_user");
    localStorage.removeItem("ds_phone");
    localStorage.removeItem("ds_name");
    localStorage.removeItem("ds_token");
    window.dispatchEvent(new Event("ds-auth-changed"));
    navigate("/");
  };

  if (!name || !phone || !token) return null;

  return (
    <>
      <style>{styles}</style>
      <div className="pp">
        <NavBar />
        <div className="pp-inner">

          {/* Avatar + info */}
          <div className="avatar-wrap">
            <div className="avatar"><AvatarSvg /></div>
            <div className="user-name">{name || "User"}</div>
            <div className="user-id">{maskPhone(phone)}</div>
          </div>

          {/* Verification status */}
          <div className="status-card">
            <div className="status-header">
              <div className={`status-dot ${allPassed ? "green" : "amber"}`} />
              <div className={`status-label ${allPassed ? "green" : "amber"}`}>
                {allPassed ? "Verified" : "Verification incomplete"}
              </div>
            </div>
            {total > 0 && (
              <>
                <div className="status-score">{passed} / {total} checks passed</div>
                <ul className="prompt-list">
                  {promptResults.map((r, i) => (
                    <li key={i}>
                      <span className={`p-icon ${r.ok ? "ok" : "fail"}`}>
                        {r.ok ? "✓" : "✗"}
                      </span>
                      {(r.prompt || "").replace(/_/g, " ")}
                    </li>
                  ))}
                </ul>
              </>
            )}
            {total === 0 && (
              <div className="status-score">No verification data available</div>
            )}
            {sessionInfo && (
              <div style={{
                marginTop: 14, paddingTop: 12, borderTop: "1px solid rgba(255,255,255,.06)",
                fontSize: 13, letterSpacing: ".03em"
              }}>
                {sessionInfo.continuity_ok && sessionInfo.identity_consistent ? (
                  <span style={{ color: "var(--green)" }}>Session integrity: OK</span>
                ) : (
                  <span style={{ color: "var(--red)" }}>Session integrity: FAILED (possible replay)</span>
                )}
              </div>
            )}
          </div>

          {/* Actions */}
          <button className="action-btn" onClick={() => navigate("/verify")}>
            Redo verification
          </button>
          <button className="action-btn" onClick={() => navigate("/call/join")}>
            Join a call
          </button>
          <button className="action-btn disabled" disabled>
            Meeting history (coming soon)
          </button>

          {/* Logout */}
          <button className="logout-link" onClick={handleLogout}>
            Log out
          </button>

        </div>
      </div>
    </>
  );
}
