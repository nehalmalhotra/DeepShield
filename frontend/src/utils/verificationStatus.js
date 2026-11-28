// The single user-facing verification status for a remote participant.
// The server fuses the signals (backend/verification_fusion.py) and sends only
// verification_result.status; no score or raw signal is shown to the user.

export const VERIFICATION_LABELS = {
  checking: "Checking…",
  verified: "Verified",
  unverified: "Unverified",
};

export function verificationStatus(summary, member) {
  const status = summary?.verification_result?.status;
  if (Object.hasOwn(VERIFICATION_LABELS, status)) return status;
  // No server result yet: the identity gate still applies.
  if (member && member.identity_verification_status !== "verified") return "unverified";
  return "checking";
}

export function verificationLabel(summary, member) {
  return VERIFICATION_LABELS[verificationStatus(summary, member)];
}
