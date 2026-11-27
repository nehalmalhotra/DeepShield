/*
 * What a /call/join-verify or /call/join-occlusion response means for the
 * join page (docs/ws-protocol.md §10). Pure functions, no DOM.
 *
 * The person joining is never told WHICH check failed: every refusal maps to
 * the same neutral text, whatever `detail` the server sent.
 */

export const JOIN_REFUSED_TEXT = "Couldn't verify, try again";

/** "Too many attempts" text for a join_cooldown, from Retry-After seconds. */
export function cooldownText(retryAfterSec) {
  const seconds = Number(retryAfterSec);
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return "Too many attempts. Please wait a few minutes and try again.";
  }
  const minutes = Math.ceil(seconds / 60);
  return `Too many attempts. Try again in ${minutes} minute${minutes === 1 ? "" : "s"}.`;
}

/**
 * One of:
 *   { kind: "token", token }                       -> into the call
 *   { kind: "occlusion", joinId, challenge }       -> show the prompt
 *   { kind: "not_enrolled" } | { kind: "login" }
 *   { kind: "refused", message }                   -> neutral, never which check
 */
export function joinOutcome(status, data, retryAfter) {
  if (status === 401) return { kind: "login" };
  if (status === 404 && data?.detail === "not_enrolled") return { kind: "not_enrolled" };
  if (status === 429 && data?.detail === "join_cooldown") {
    return { kind: "refused", message: cooldownText(retryAfter) };
  }
  if (status === 503 || (status === 429 && data?.detail === "frame_rate_limit_exceeded")) {
    return { kind: "refused", message: "The server is busy. Wait a moment and try again." };
  }
  if (status === 200 && data?.ok === true) {
    if (typeof data.call_token === "string" && data.call_token) {
      return { kind: "token", token: data.call_token };
    }
    if (data.step === "occlusion" && typeof data.join_id === "string" && data.challenge) {
      return { kind: "occlusion", joinId: data.join_id, challenge: data.challenge };
    }
  }
  return { kind: "refused", message: JOIN_REFUSED_TEXT };
}
