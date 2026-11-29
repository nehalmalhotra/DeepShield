// Presentation helpers for the call screens (no logic, no state).

// Pill colour per existing verification status.
export const VERIFICATION_PILL = {
  verified: "pill-success",
  checking: "pill-warning",
  unverified: "pill-danger",
};

export function initials(name) {
  const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}
