// The login session (ds_token JWT) and what happens when the server rejects it.
//
// Every request made with the login JWT goes through authFetch(). A 401 means
// the token is expired or invalid, and nothing the page does next can succeed
// with it, so authFetch clears the stored session and announces it. The
// <SessionExpiryRedirect> in App then sends the user to /login with a notice.
// Without this, /verify bounced to /login, the login page saw ds_user still
// set and bounced to /profile, and every page kept retrying with a dead token.

import { jwtHeaders } from "./callApi";

export const SESSION_EXPIRED_EVENT = "ds-session-expired";
export const SESSION_EXPIRED_MESSAGE = "Session expired, please log in again";

const SESSION_KEYS = ["ds_token", "ds_user", "ds_name", "ds_phone"];

/** Remove every stored login value (same set as Log out). */
export function clearSession() {
  for (const key of SESSION_KEYS) {
    try {
      localStorage.removeItem(key);
    } catch { /* storage unavailable — nothing to clear */ }
  }
  window.dispatchEvent(new Event("ds-auth-changed"));
}

/** The server rejected the login token: drop it and ask for a fresh login. */
export function expireSession() {
  clearSession();
  window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT));
}

/**
 * fetch() with the login JWT attached.
 *
 * On 401 the session is expired and the returned promise never settles: the
 * caller's then/catch/finally must not run, because each of them would show
 * an error, fall back to another step, or retry, all with a token the server
 * will keep refusing. The page is about to be replaced by /login anyway.
 */
export async function authFetch(input, init = {}) {
  const response = await fetch(input, {
    ...init,
    headers: { ...(init.headers || {}), ...jwtHeaders() },
  });
  if (response.status === 401) {
    expireSession();
    return new Promise(() => {});
  }
  return response;
}
