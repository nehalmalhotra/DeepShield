// The single source of a participant's trust badge, shared by the video tile
// pill, the participants list and the Trust Dashboard. The server fuses the
// signals (backend/verification_fusion.py) and sends the badge in
// monitoring_update.trust_dashboard; this file only maps it to presentation.

export const BADGE_LABELS = {
  green: "Verified",
  yellow: "Uncertain",
  red: "High risk",
  grey: "Checking",
};

export const BADGE_PILL = {
  green: "pill-success",
  yellow: "pill-warning",
  red: "pill-danger",
  grey: "pill-neutral",
};

// Colour thresholds for a single 0-1 score bar. They mirror the server's
// default badge thresholds (DEEPSHIELD_BADGE_GREEN_MIN / _YELLOW_MIN); the
// badge itself always comes from the server.
export const SCORE_GREEN_MIN = 0.65;
export const SCORE_YELLOW_MIN = 0.5;

// Dashboard signal order and names, as on the wire.
export const TRUST_SIGNALS = [
  { key: "face_match", label: "Face match" },
  { key: "behavioral", label: "Behavioural match" },
  { key: "deepfake", label: "Deepfake-free score" },
  { key: "liveness", label: "Liveness" },
];

const STATUS_BADGE = { verified: "green", unverified: "red", checking: "grey" };

// Server reasons that mean "no verdict is possible yet", never a failure:
// too little signal weight available, or a behavioural baseline that is
// provisional or missing. The server marks the latter two unverified (red);
// they are shown neutral grey. Red "High risk" stays for real failures
// (failed liveness, face mismatch, identity not verified, a low fused score).
export const NOT_ENOUGH_DATA_REASONS = new Set([
  "insufficient_signals",
  "BASELINE_PROVISIONAL",
  "NO_BASELINE",
]);
export const NOT_ENOUGH_DATA_LABEL = "Not enough data yet";

function notEnoughData(summary) {
  const reason = summary?.trust_dashboard?.reason ?? summary?.verification_result?.reason;
  return NOT_ENOUGH_DATA_REASONS.has(reason);
}

/** "green" | "yellow" | "red" | "grey" for one participant. */
export function trustBadgeKey(summary, member) {
  if (notEnoughData(summary)) return "grey";
  const badge = summary?.trust_dashboard?.badge;
  if (Object.hasOwn(BADGE_LABELS, badge)) return badge;
  // A server without trust_dashboard: fall back to the fused status.
  const status = summary?.verification_result?.status;
  if (Object.hasOwn(STATUS_BADGE, status)) return STATUS_BADGE[status];
  // No server result yet: the identity gate still applies.
  if (member && member.identity_verification_status !== "verified") return "red";
  return "grey";
}

/** { key, label, pill } for one participant's badge. */
export function trustBadge(summary, member) {
  const key = trustBadgeKey(summary, member);
  const label = notEnoughData(summary) ? NOT_ENOUGH_DATA_LABEL : BADGE_LABELS[key];
  return { key, label, pill: BADGE_PILL[key] };
}

/** Badge colour for a single 0-1 score, or "grey" when there is none. */
export function scoreTone(score) {
  if (typeof score !== "number" || !Number.isFinite(score)) return "grey";
  if (score >= SCORE_GREEN_MIN) return "green";
  if (score >= SCORE_YELLOW_MIN) return "yellow";
  return "red";
}

/** 0-1 score as a whole percentage, or null. */
export function percent(score) {
  if (typeof score !== "number" || !Number.isFinite(score)) return null;
  return Math.round(Math.min(1, Math.max(0, score)) * 100);
}

/**
 * Why a signal has no score: "Unavailable" when the source is off or cannot
 * exist for this participant, "Not enough data" while it is still collecting.
 */
export function unavailableText(key, summary) {
  if (key === "deepfake") {
    return summary?.visual_deepfake_detection?.model_available
      ? "Not enough data"
      : "Unavailable";
  }
  if (key === "behavioral") {
    return summary?.behavioral_baseline_status === "established"
      ? "Not enough data"
      : "Unavailable";
  }
  if (key === "liveness") return "Not enough data";
  return "Unavailable";
}
