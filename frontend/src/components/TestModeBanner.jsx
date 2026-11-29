import { useEffect, useState } from "react";

/*
 * Slim "TEST MODE" strip on every page while the backend runs with
 * LIVENESS_TEST_MODE on (GET /config), so nobody records trials with
 * relaxed liveness thresholds by accident.
 *
 * Sticky at the very top, stacked above every overlay (challenge modals
 * included) and pointer-events: none, so it is always in view but never
 * blocks a control. theme.css offsets the nav bar by its height while it is
 * shown. Shows nothing if /config can't be read.
 */
const bannerStyle = {
  position: "sticky",
  top: 0,
  zIndex: 5000,
  flexShrink: 0,
  height: 30,
  pointerEvents: "none",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  padding: "0 16px",
  background: "#F59E0B",
  color: "#1A1204",
  font: '500 12px/1.2 "Inter", system-ui, sans-serif',
  textAlign: "center",
  whiteSpace: "nowrap",
  overflow: "hidden",
  textOverflow: "ellipsis",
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
      TEST MODE — LIVENESS_TEST_MODE is on: liveness action-prompt thresholds
      are relaxed. Do not record trials.
    </div>
  );
}
