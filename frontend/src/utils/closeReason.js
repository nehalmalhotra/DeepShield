/*
 * What a closed /call/monitor socket means for the user (ws-protocol.md §2).
 *
 * The server accepts the socket and then closes it with an application code
 * AND a reason string, so the browser's CloseEvent carries both. Either one
 * identifies the case; the reason is checked too in case a proxy rewrites
 * the code. Pure function, no DOM.
 */

export const MSG_EXPIRED = "Session expired, re-verify";
export const MSG_REVOKED = "Verification failed — you must re-verify to rejoin";

export const CLOSE_EXPIRED = { code: 4401, reason: "session_expired" };
export const CLOSE_REVOKED = { code: 4403, reason: "verification_failed" };

/**
 * { kind: "expired" | "revoked", title, message } for a terminal close, or
 * null when the close is a transport failure the client should retry.
 */
export function closeOutcome(code, reason) {
  if (code === CLOSE_REVOKED.code || reason === CLOSE_REVOKED.reason) {
    return { kind: "revoked", title: "Verification failed", message: MSG_REVOKED };
  }
  if (code === CLOSE_EXPIRED.code || reason === CLOSE_EXPIRED.reason) {
    return { kind: "expired", title: "Session expired", message: MSG_EXPIRED };
  }
  return null;
}
