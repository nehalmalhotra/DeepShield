import { useEffect, useState } from "react";

/*
 * Slim warning strip on every page while a backend verification test mode is
 * active (GET /config), so relaxed thresholds are not mistaken for real results.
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
  const [bannerText, setBannerText] = useState("");

  useEffect(() => {
    let cancelled = false;
    fetch("/config")
      .then(r => (r.ok ? r.json() : null))
      .then(config => {
        if (cancelled || !config) return;
        const warnings = [];
        if (config.face_match_test_mode === true) {
          warnings.push("face-match cutoff is relaxed");
        }
        if (config.liveness_test_mode === true) {
          warnings.push("liveness action-prompt thresholds are relaxed");
        }
        if (warnings.length > 0) {
          const label = config.face_match_test_mode === true ? "DEMO MODE" : "TEST MODE";
          setBannerText(
            `${label} — ${warnings.join("; ")}. Verification results are not valid; `
            + "do not use with real users or record trials.",
          );
        }
      })
      .catch(err => console.warn("[config] could not read /config:", err));
    return () => { cancelled = true; };
  }, []);

  if (!bannerText) return null;
  return (
    <div role="alert" data-testid="test-mode-banner" style={bannerStyle}>
      {bannerText}
    </div>
  );
}
