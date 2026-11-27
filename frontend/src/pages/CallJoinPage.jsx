import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import JoinOcclusionPrompt from "../components/JoinOcclusionPrompt";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getJwt, jwtHeaders, setCallToken } from "../utils/callApi";
import { joinOutcome } from "../utils/joinFlow";

/*
 * Two screens before a call:
 *
 *   1. VERIFY — a 3-dot gaze check (silent: no per-dot result), then
 *      JOIN_FACE_FRAMES frames of the user. POST /call/join-verify gates on
 *      the gaze session and matches the frames against the enrolled face;
 *      it answers with one occlusion prompt, shown with a Start button
 *      (<JoinOcclusionPrompt>), whose frames go to POST /call/join-occlusion
 *      for the short-lived call token (docs/ws-protocol.md §10). Any failure
 *      shows only "Couldn't verify, try again": never which check failed.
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
    font-family: 'Cinzel', serif; font-size: clamp(34px,7vw,56px); font-weight: 700;
    color: var(--cyan); letter-spacing: .22em; text-shadow: 0 0 30px rgba(0,188,212,.45);
    text-align: center; margin: 8px 0 4px; word-break: break-all;
  }
  .cj-code-hint { text-align: center; font-size: 13px; color: var(--muted); margin-bottom: 20px; }
  .cj-actions { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }
  .cj-gaze { display: flex; flex-direction: column; align-items: center;
             min-height: 60vh; gap: 14px; }
`;

const SCREEN = { VERIFY: "verify", ROOM: "room", CREATED: "created" };

// Frames sent for the join-time face match. The server examines up to
// JOIN_MAX_FRAMES (5) and needs JOIN_MIN_MATCHING_FRAMES (2) to match.
const JOIN_FACE_FRAMES = 3;

export default function CallJoinPage() {
  const navigate = useNavigate();
  const [screen, setScreen] = useState(SCREEN.VERIFY);
  const [error, setError] = useState(null);
  const [notEnrolled, setNotEnrolled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [createdRoom, setCreatedRoom] = useState(null);
  const [copied, setCopied] = useState(false);
  const [code, setCode] = useState("");
  // The join's occlusion prompt: { joinId, challenge, receivedAt } or null.
  const [joinCheck, setJoinCheck] = useState(null);
  // Remounting <GazeChallenge> with a new key restarts it from a brand-new
  // gaze session — a used/failed one can never be replayed.
  const [gazeAttempt, setGazeAttempt] = useState(0);

  const hasJwt = !!getJwt();

  useEffect(() => {
    if (!hasJwt) navigate("/login", { replace: true });
  }, [hasJwt, navigate]);

  /* ── Screen 1: one join-verify / join-occlusion response -> next step.
        Every refusal is the same neutral text (utils/joinFlow.js). ── */
  const handleJoinResponse = useCallback((response) => {
    return response.json().catch(() => ({})).then((data) => {
      const outcome = joinOutcome(response.status, data, response.headers.get("Retry-After"));
      switch (outcome.kind) {
        case "login":
          navigate("/login", { replace: true });
          break;
        case "not_enrolled":
          setNotEnrolled(true);
          break;
        case "occlusion":
          setJoinCheck({ joinId: outcome.joinId, challenge: outcome.challenge, receivedAt: Date.now() });
          break;
        case "token":
          setJoinCheck(null);
          setCallToken(outcome.token);
          setScreen(SCREEN.ROOM);
          break;
        default:
          setJoinCheck(null);
          setError(outcome.message);
      }
    });
  }, [navigate]);

  /* ── Gaze done + face frames -> /call/join-verify ── */
  const handleGazePass = useCallback((gazeSessionId, faceFrames = []) => {
    setBusy(true);
    setError(null);

    fetch("/call/join-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...jwtHeaders() },
      body: JSON.stringify({ gaze_session_id: gazeSessionId, frames: faceFrames }),
    })
      .then(handleJoinResponse)
      .catch(() => setError("Network error — could not reach the verification service."))
      .finally(() => setBusy(false));
  }, [handleJoinResponse]);

  /* ── Occlusion prompt recorded -> /call/join-occlusion ── */
  const handleOcclusionDone = useCallback((frames) => {
    const check = joinCheck;
    if (!check) return;
    fetch("/call/join-occlusion", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...jwtHeaders() },
      body: JSON.stringify({ join_id: check.joinId, frames }),
    })
      .then(handleJoinResponse)
      .catch(() => {
        setJoinCheck(null);
        setError("Network error — could not reach the verification service.");
      });
  }, [joinCheck, handleJoinResponse]);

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
    setJoinCheck(null);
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
              ? "Follow the dot with your eyes, hold still while we match your face, then do a quick hand check."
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
            ) : joinCheck ? (
              <JoinOcclusionPrompt
                key={joinCheck.joinId}
                challenge={joinCheck.challenge}
                receivedAt={joinCheck.receivedAt}
                onDone={handleOcclusionDone}
              />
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
                  faceFrames={JOIN_FACE_FRAMES}
                  silent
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
