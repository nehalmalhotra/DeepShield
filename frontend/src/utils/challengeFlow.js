/*
 * Timing for an in-call challenge (docs/ws-protocol.md §4, `challenge`).
 *
 * The server's deadline runs from when the challenge was ISSUED. The card
 * shows the prompt with a Start button; recording begins only when the user
 * presses it, but waiting still uses up the deadline. Pure functions, no DOM,
 * so they are testable with `node --test`.
 */

// Head-room left after recording for the frames to upload; the server only
// counts a response that ARRIVES before the deadline.
export const START_MARGIN_MS = 1000;

/** A finite number > 0 from the wire, else the fallback. */
export function positiveNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

/**
 * Deadline and recording length for a `challenge` message received at
 * `receivedAtMs`. Count down from remaining_seconds, NOT timeout_seconds: on
 * a reconnect re-issue the deadline still runs from the original issue.
 */
export function challengeTiming(msg, receivedAtMs, { defaultTimeoutSec, fallbackDurationSec }) {
  const countdownSec = positiveNumber(
    msg?.remaining_seconds,
    positiveNumber(msg?.timeout_seconds, defaultTimeoutSec),
  );
  const durationSec = positiveNumber(msg?.duration_seconds, fallbackDurationSec);
  return {
    deadlineAt: receivedAtMs + countdownSec * 1000,
    durationMs: durationSec * 1000,
  };
}

/** Whole seconds left before the server's deadline (never negative). */
export function secondsLeft(timing, nowMs) {
  return Math.max(0, Math.ceil((timing.deadlineAt - nowMs) / 1000));
}

/** True while a recording started now would finish, and upload, in time. */
export function canStart(timing, nowMs) {
  return nowMs + timing.durationMs + START_MARGIN_MS <= timing.deadlineAt;
}
