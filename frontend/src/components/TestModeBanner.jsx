import { useEffect, useState } from "react";

/*
 * Fixed "TEST MODE" strip on every page while the backend runs with
 * LIVENESS_TEST_MODE on (GET /config), so nobody records trials with
 * relaxed liveness checks and unenforced gaze face checks by accident.
 *
 * Fixed to the bottom edge above every overlay (challenge modals included)
 * and pointer-events: none, so it is always in view but never blocks a
 * control. Shows nothing if /config can't be read.
 */
const bannerStyle = {
  position: "fixed",
  left: 0,
  right: 0,
  bottom: 0,
  zIndex: 5000,
  pointerEvents: "none",
  padding: "6px 16px",
  background: "#b71c1c",
  color: "#fff",
  font: "700 13px/1.35 system-ui, sans-serif",
  letterSpacing: ".04em",
  textAlign: "center",
  boxShadow: "0 -2px 10px rgba(0,0,0,.45)",
};

export default function TestModeBanner() {
  const [testMode, setTestMode] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/config")
      .then(r => (r.ok ? r.json() : null))
      .then(config => {
        if (!cancelled && config?.liveness_test_mode === true) setTestMode(true);
      })
      .catch(err => console.warn("[config] could not read /config:", err));
    return () => { cancelled = true; };
  }, []);

  if (!testMode) return null;
  return (
    <div role="alert" data-testid="test-mode-banner" style={bannerStyle}>
      TEST MODE — LIVENESS_TEST_MODE is on: liveness checks are relaxed and
      gaze face matching is not enforced. Do not record trials.
    </div>
  );
}
