import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getJwt, jwtHeaders, setCallToken } from "../utils/callApi";

/*
 * Two screens before a call:
 *
 *   1. VERIFY — a 3-dot gaze check. Its passed session id is the gate on
 *      POST /call/join-verify, which returns the short-lived call token.
 *   2. ROOM   — create a room (POST /call/rooms) or enter a code
 *      (POST /call/rooms/{code}/join), both with the CALL token, then on to
 *      /call/room/:roomId.
 */

const joinStyles = `
  .cj-options { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media(max-width:640px){ .cj-options { grid-template-columns: 1fr; } }

  .cj-option { display: flex; flex-direction: column; gap: 14px; }
  .cj-option .cp-text { flex: 1; }

  .cj-code {
    font-family: var(--font-sans); font-size: clamp(34px,7vw,56px); font-weight: 700;
    color: var(--cyan); letter-spacing: .22em; text-shadow: 0 0 30px rgba(0,188,212,.45);
    text-align: center; margin: 8px 0 4px; word-break: break-all;
  }
  .cj-code-hint { text-align: center; font-size: 13px; color: var(--muted); margin-bottom: 20px; }
  .cj-actions { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }
  .cj-gaze { display: flex; flex-direction: column; align-items: center;
             min-height: 60vh; gap: 14px; }
`;

const SCREEN = { VERIFY: "verify", ROOM: "room", CREATED: "created" };

// /call/join-verify failure details. Every one of them consumed the gaze
// session, so "Try again" always starts a new challenge.
const JOIN_FAILURE_MESSAGES = {
  gaze_check_failed: "The gaze check didn't pass. Please try again.",
  face_mismatch: "Your face did not match the enrolled user.",
  gaze_identity_unverified: "The face check could not be completed. Please try again.",
  no_face_detected: "No face was visible at the end of the check. Please try again.",
  multiple_faces_detected: "More than one face was in view. Please try again.",
  gaze_steps_different_faces: "Different faces appeared during the gaze check.",
  face_inconsistent_across_steps: "Different faces appeared during the gaze check.",
  join_face_differs_from_gaze_steps: "The face at the end differs from the gaze check.",
};

export default function CallJoinPage() {
  const navigate = useNavigate();
  const [screen, setScreen] = useState(SCREEN.VERIFY);
  const [error, setError] = useState(null);
  const [notEnrolled, setNotEnrolled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [createdRoom, setCreatedRoom] = useState(null);
  const [copied, setCopied] = useState(false);
  const [code, setCode] = useState("");
  // Remounting <GazeChallenge> with a new key restarts it from a brand-new
  // gaze session — a used/failed one can never be replayed.
  const [gazeAttempt, setGazeAttempt] = useState(0);

  const hasJwt = !!getJwt();

  useEffect(() => {
    if (!hasJwt) navigate("/login", { replace: true });
  }, [hasJwt, navigate]);

  /* ── Screen 1: gaze passed -> exchange it for a call token ── */
  const handleGazePass = useCallback((gazeSessionId, cameraFrames) => {
    setBusy(true);
    setError(null);

    if (!Array.isArray(cameraFrames) || cameraFrames.length < 3) {
      setError("Could not capture fresh camera frames. Please retry the verification.");
      setBusy(false);
      return;
    }

    fetch("/call/join-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...jwtHeaders() },
      body: JSON.stringify({ gaze_session_id: gazeSessionId, frames: cameraFrames }),
    })
      .then(async (r) => ({ status: r.status, data: await r.json().catch(() => ({})) }))
      .then(({ status, data }) => {
        if (status === 404 || data.detail === "not_enrolled") {
          setNotEnrolled(true);
          return;
        }
        if (status === 401) {
          navigate("/login", { replace: true });
          return;
        }
        if (!data.ok || !data.call_token) {
          setError(JOIN_FAILURE_MESSAGES[data.detail] || data.detail || "Verification failed. Please try again.");
          return;
        }
        setCallToken(data.call_token);
        setScreen(SCREEN.ROOM);
      })
      .catch(() => setError("Network error — could not reach the verification service."))
      .finally(() => setBusy(false));
  }, [navigate]);

  const handleGazeFail = useCallback((reason) => {
    console.warn(`[call-join] gaze step unavailable (${reason})`);
    setError(
      reason === "no_session"
        ? "Could not start the gaze check. Is the backend running?"
        : "The gaze check could not be completed. Please try again."
    );
  }, []);

  const retryGaze = () => {
    setError(null);
    setNotEnrolled(false);
    setGazeAttempt((n) => n + 1);
    setScreen(SCREEN.VERIFY);
  };

  /* ── A call token the room routes rejected is dead: re-verify ── */
  const handleCallTokenRejected = useCallback(() => {
    clearCallToken();
    setError("Your call verification expired. Please verify again.");
    setGazeAttempt((n) => n + 1);
    setScreen(SCREEN.VERIFY);
  }, []);

  /* ── Screen 2: create ── */
  const handleCreate = () => {
    setBusy(true);
    setError(null);

    fetch("/call/rooms", { method: "POST", headers: callHeaders() })
      .then(async (r) => ({ status: r.status, data: await r.json().catch(() => ({})) }))
      .then(({ status, data }) => {
        if (status === 401) return handleCallTokenRejected();
        if (!data.room_id) {
          setError("Could not create a room. Please try again.");
          return;
        }
        setCreatedRoom(data.room_id);
        setScreen(SCREEN.CREATED);
      })
      .catch(() => setError("Network error — could not create the room."))
      .finally(() => setBusy(false));
  };

  /* ── Screen 2: join by code ── */
  const handleJoin = (event) => {
    event.preventDefault();
    const roomId = code.trim().toUpperCase();
    if (!roomId) return;

    setBusy(true);
    setError(null);

    fetch(`/call/rooms/${encodeURIComponent(roomId)}/join`, {
      method: "POST",
      headers: callHeaders(),
    })
      .then(async (r) => ({ status: r.status, data: await r.json().catch(() => ({})) }))
      .then(({ status, data }) => {
        if (status === 401) return handleCallTokenRejected();
        if (status === 404) {
          setError(`No call found with the code ${roomId}.`);
          return;
        }
        if (!data.room_id) {
          setError("Could not join that call. Please try again.");
          return;
        }
        navigate(`/call/room/${data.room_id}`);
      })
      .catch(() => setError("Network error — could not join the call."))
      .finally(() => setBusy(false));
  };

  const handleCopy = () => {
    if (!createdRoom) return;
    navigator.clipboard?.writeText(createdRoom)
      .then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1800);
      })
      .catch(() => setCopied(false));
  };

  if (!hasJwt) return null;

  return (
    <div className="cp">
      <style>{callTheme}</style>
      <style>{joinStyles}</style>
      <NavBar />

      <div className="cp-inner">
        <div className="cp-hero">
          <h1>{screen === SCREEN.VERIFY ? "Quick re-verification" : "Join a call"}</h1>
          <p>
            {screen === SCREEN.VERIFY
              ? "Follow the dot with your eyes so we know it's really you before the call."
              : "Create a new call, or enter the code someone shared with you."}
          </p>
        </div>

        {/* ── Screen 1 ── */}
        {screen === SCREEN.VERIFY && (
          <>
            {notEnrolled ? (
              <div className="cp-card" style={{ textAlign: "center" }}>
                <div className="cp-label">Not enrolled</div>
                <div className="cp-title">You haven't completed enrollment</div>
                <p className="cp-text">
                  Calls need a face baseline to compare against. Run the liveness
                  enrollment once, then come back and join.
                </p>
                <div className="cj-actions" style={{ marginTop: 20 }}>
                  <Link className="cp-btn" to="/verify">Enroll now</Link>
                </div>
              </div>
            ) : error ? (
              <div className="cp-card" style={{ textAlign: "center" }}>
                <div className="cp-label">Verification</div>
                <div className="cp-title">Not verified</div>
                <p className="cp-error">{error}</p>
                <div className="cj-actions" style={{ marginTop: 20 }}>
                  <button className="cp-btn" onClick={retryGaze}>Try again</button>
                  <button className="cp-btn-ghost" onClick={() => navigate("/profile")}>Back to profile</button>
                </div>
              </div>
            ) : busy ? (
              <div className="cp-card" style={{ textAlign: "center" }}>
                <div className="cp-spinner" />
                <div className="cp-text">Verifying…</div>
              </div>
            ) : (
              <div className="cj-gaze">
                <GazeChallenge
                  key={gazeAttempt}
                  dotCount={3}
                  onPass={handleGazePass}
                  onFail={handleGazeFail}
                />
              </div>
            )}
          </>
        )}

        {/* ── Screen 2 ── */}
        {screen === SCREEN.ROOM && (
          <>
            <div className="cj-options">
              <div className="cp-card cj-option">
                <div>
                  <div className="cp-label">Start</div>
                  <div className="cp-title">Create room</div>
                </div>
                <p className="cp-text">
                  Get a six-character code to share with the person you're calling.
                </p>
                <button className="cp-btn" onClick={handleCreate} disabled={busy}>
                  {busy ? "Creating…" : "Create room"}
                </button>
              </div>

              <form className="cp-card cj-option" onSubmit={handleJoin}>
                <div>
                  <div className="cp-label">Join</div>
                  <div className="cp-title">Enter code</div>
                </div>
                <input
                  className="cp-input"
                  value={code}
                  onChange={(e) => setCode(e.target.value.toUpperCase())}
                  placeholder="ABC123"
                  maxLength={12}
                  autoComplete="off"
                  aria-label="Room code"
                />
                <button className="cp-btn" type="submit" disabled={busy || !code.trim()}>
                  {busy ? "Joining…" : "Join call"}
                </button>
              </form>
            </div>
            {error && <p className="cp-error" style={{ textAlign: "center" }}>{error}</p>}
          </>
        )}

        {/* ── Screen 2b: room created ── */}
        {screen === SCREEN.CREATED && createdRoom && (
          <div className="cp-card" style={{ textAlign: "center" }}>
            <div className="cp-label">Room created</div>
            <div className="cj-code">{createdRoom}</div>
            <div className="cj-code-hint">Share this code — then enter the call.</div>
            <div className="cj-actions">
              <button className="cp-btn-ghost" onClick={handleCopy}>
                {copied ? "Copied ✓" : "Copy code"}
              </button>
              <button className="cp-btn" onClick={() => navigate(`/call/room/${createdRoom}`)}>
                Enter call
              </button>
            </div>
            {error && <p className="cp-error">{error}</p>}
          </div>
        )}
      </div>
    </div>
  );
}
