// Shared plumbing for the call flow (/call/join and /call/room/:roomId).

/** The short-lived call token from /call/join-verify. */
export const CALL_TOKEN_KEY = "ds_call_token";

// sessionStorage, not localStorage: a call token is scoped to one tab's call
// and must not outlive the browser session or leak into other tabs.
export const getCallToken = () => {
  try {
    return sessionStorage.getItem(CALL_TOKEN_KEY) || "";
  } catch {
    return "";
  }
};

export const setCallToken = (token) => {
  try {
    sessionStorage.setItem(CALL_TOKEN_KEY, token);
  } catch { /* storage unavailable — the in-memory value still drives this tab */ }
};

export const clearCallToken = () => {
  try {
    sessionStorage.removeItem(CALL_TOKEN_KEY);
  } catch { /* ignore */ }
};

/** The login JWT, used for /auth/* and /enroll/* and /call/join-verify. */
export const getJwt = () => {
  try {
    return localStorage.getItem("ds_token") || "";
  } catch {
    return "";
  }
};

export const jwtHeaders = () => ({ Authorization: `Bearer ${getJwt()}` });

export const callHeaders = () => ({ Authorization: `Bearer ${getCallToken()}` });

/**
 * WebSocket URL for a backend path.
 *
 * Same host resolution as every fetch in the app: paths are relative, so in
 * dev they go through the Vite proxy (which must have ws: true for /call) and
 * in production they hit whatever origin serves the app.
 */
export function wsUrl(path) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${path}`;
}

/** The backend's member mask for a phone: ****** + last 4 digits. */
export function maskPhone(phone) {
  if (!phone || phone.length < 4) return "";
  return `******${phone.slice(-4)}`;
}
