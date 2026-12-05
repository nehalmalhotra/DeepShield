import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import NavBar from "../components/NavBar";
import GazeChallenge from "../components/GazeChallenge";
import Stepper from "../components/Stepper";
import {
  AlertIcon, ArrowRightIcon, CheckCircleIcon, CheckIcon, CopyIcon, VideoIcon, XCircleIcon,
} from "../components/icons";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getJwt, setCallToken } from "../utils/callApi";
import { authFetch } from "../utils/session";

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
  .cj-page { --ds-cam-chrome: 236px; }
  .cj-page .cp-inner { max-width: 1180px; padding: var(--sp-6) var(--sp-6) var(--sp-8); }

  .cj-head { display: flex; align-items: center; justify-content: space-between; gap: var(--sp-6);
             flex-wrap: wrap; margin-bottom: var(--sp-6); }
  .cj-head h1 { margin: 0; font-size: var(--fs-24); font-weight: 600; letter-spacing: -0.01em; }
  .cj-head p { margin: 2px 0 0; font-size: var(--fs-14); color: var(--ds-muted); }

  .stepper { display: flex; align-items: center; gap: var(--sp-2); list-style: none; margin: 0; padding: 0; }
  .stepper li { display: flex; align-items: center; gap: var(--sp-2); font-size: var(--fs-14); line-height: 24px;
                color: var(--ds-muted); white-space: nowrap; }
  .stepper li + li::before { content: ""; width: 28px; height: 1px; background: var(--ds-border); margin-right: var(--sp-1); }
  .stepper .num { display: grid; place-items: center; width: 24px; height: 24px; border-radius: 50%;
                  border: 1px solid var(--ds-border-strong); font-size: var(--fs-12); font-weight: 600; }
  .stepper li.current { color: var(--ds-text); font-weight: 500; }
  .stepper li.current .num { background: var(--ds-accent); border-color: var(--ds-accent); color: #fff; }
  .stepper li.done .num { background: var(--ds-success-soft); border-color: transparent; color: var(--ds-success); }
  @media (max-width: 640px) { .stepper .label { display: none; } .stepper li.current .label { display: inline; } }

  .cj-gaze { width: 100%; }

  .cj-center { max-width: 480px; margin: var(--sp-4) auto 0; text-align: center; padding: var(--sp-8); }
  .cj-center .cp-text { margin-bottom: 0; }
  .cj-icon { display: grid; place-items: center; width: 48px; height: 48px; border-radius: 50%; margin: 0 auto var(--sp-4); }
  .cj-icon.ok { background: var(--ds-success-soft); color: var(--ds-success); }
  .cj-icon.bad { background: var(--ds-danger-soft); color: var(--ds-danger); }
  .cj-icon.warn { background: var(--ds-warning-soft); color: var(--ds-warning); }
  .cj-actions { display: flex; gap: var(--sp-3); justify-content: center; flex-wrap: wrap; margin-top: var(--sp-6); }

  .cj-room { max-width: 820px; margin: 0 auto; }
  .cj-verified { display: inline-flex; align-items: center; gap: var(--sp-2); margin-bottom: var(--sp-4);
                 padding: 6px 12px; border-radius: var(--r-full); background: var(--ds-success-soft);
                 color: var(--ds-success); font-size: var(--fs-14); font-weight: 500; }
  .cj-options { display: grid; grid-template-columns: 1fr 1fr; gap: var(--sp-4); }
  @media (max-width: 720px) { .cj-options { grid-template-columns: 1fr; } }
  .cj-option { display: flex; flex-direction: column; gap: var(--sp-4); }
  .cj-option > div:nth-child(2) { flex: 1; }
  .cj-option-icon { display: grid; place-items: center; width: 40px; height: 40px; border-radius: var(--r-sm);
                    background: var(--ds-accent-soft); color: var(--ds-accent); }
  .cj-join-row { display: flex; gap: var(--sp-2); }
  .cj-join-row .cp-input { flex: 1; min-width: 0; height: 44px; font-size: var(--fs-16); }

  .cj-code { font-family: var(--font-mono); font-size: var(--fs-40); font-weight: 600; letter-spacing: .12em;
             color: var(--ds-text); margin: var(--sp-2) 0 var(--sp-2); word-break: break-all; }
  .cj-code-hint { font-size: var(--fs-14); color: var(--ds-muted); }
`;

const SCREEN = { VERIFY: "verify", ROOM: "room", CREATED: "created" };
const JOIN_STEPS = ["Gaze check", "Face match", "Join room"];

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

    // A 401 here (login JWT rejected) never resolves: authFetch ends the
    // session and redirects to /login.
    authFetch("/call/join-verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gaze_session_id: gazeSessionId, frames: cameraFrames }),
    })
      .then(async (r) => ({ status: r.status, data: await r.json().catch(() => ({})) }))
      .then(({ status, data }) => {
        if (status === 404 || data.detail === "not_enrolled") {
          setNotEnrolled(true);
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
  }, []);

  const handleGazeFail = useCallback((reason) => {
    console.warn(`[call-join] gaze step unavailable (${reason})`);
    setError(
      reason === "no_session"
        ? "Could not start the gaze check. Is the backend running?"
        : reason === "too_many_attempts"
          ? "Too many attempts, please try again later."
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

  const stepIndex = screen === SCREEN.VERIFY ? (busy || error || notEnrolled ? 1 : 0) : 2;

  return (
    <div className="cp cj-page">
      <style>{callTheme}</style>
      <style>{joinStyles}</style>
      <NavBar />

      <div className="cp-inner">
        <div className="cj-head">
          <div>
            <h1>{screen === SCREEN.VERIFY ? "Quick re-verification" : "Join a call"}</h1>
            <p>
              {screen === SCREEN.VERIFY
                ? "Follow the dot with your eyes so we know it's really you before the call."
                : "Create a new call, or enter the code someone shared with you."}
            </p>
          </div>
          <Stepper steps={JOIN_STEPS} current={stepIndex} />
        </div>

        {/* ── Screen 1 ── */}
        {screen === SCREEN.VERIFY && (
          <>
            {notEnrolled ? (
              <div className="cp-card cj-center">
                <div className="cj-icon warn"><AlertIcon size={24} /></div>
                <div className="cp-label">Not enrolled</div>
                <div className="cp-title">You haven't completed enrollment</div>
                <p className="cp-text">
                  Calls need a face baseline to compare against. Run the liveness
                  enrollment once, then come back and join.
                </p>
                <div className="cj-actions">
                  <Link className="cp-btn" to="/verify">Enroll now</Link>
                </div>
              </div>
            ) : error ? (
              <div className="cp-card cj-center">
                <div className="cj-icon bad"><XCircleIcon size={24} /></div>
                <div className="cp-label">Verification</div>
                <div className="cp-title">Not verified</div>
                <p className="cp-error">{error}</p>
                <div className="cj-actions">
                  <button className="cp-btn" onClick={retryGaze}>Try again</button>
                  <button className="cp-btn-ghost" onClick={() => navigate("/profile")}>Back to profile</button>
                </div>
              </div>
            ) : busy ? (
              <div className="cp-card cj-center" role="status">
                <div className="cp-spinner" />
                <div className="cp-title">Matching your face…</div>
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
          <div className="cj-room">
            <div className="cj-verified"><CheckCircleIcon size={18} /> Identity verified for this call</div>
            <div className="cj-options">
              <div className="cp-card cj-option">
                <div className="cj-option-icon"><VideoIcon size={20} /></div>
                <div>
                  <div className="cp-title">Create a new room</div>
                  <p className="cp-text">
                    Get a six-character code to share with the person you're calling.
                  </p>
                </div>
                <button className="cp-btn" onClick={handleCreate} disabled={busy}>
                  {busy ? "Creating…" : "Create room"}
                </button>
              </div>

              <form className="cp-card cj-option" onSubmit={handleJoin}>
                <div className="cj-option-icon"><ArrowRightIcon size={20} /></div>
                <div>
                  <div className="cp-title">Join with code</div>
                  <p className="cp-text">Enter the code someone shared with you.</p>
                </div>
                <div className="cj-join-row">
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
                </div>
              </form>
            </div>
            {error && <p className="cp-error" role="alert" style={{ textAlign: "center" }}>{error}</p>}
          </div>
        )}

        {/* ── Screen 2b: room created ── */}
        {screen === SCREEN.CREATED && createdRoom && (
          <div className="cp-card cj-center">
            <div className="cj-icon ok"><CheckCircleIcon size={24} /></div>
            <div className="cp-label">Room created</div>
            <div className="cj-code">{createdRoom}</div>
            <div className="cj-code-hint">Share this code — then enter the call.</div>
            <div className="cj-actions">
              <button className="cp-btn-ghost" onClick={handleCopy}>
                {copied ? <CheckIcon size={16} /> : <CopyIcon size={16} />}
                {copied ? "Copied" : "Copy code"}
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
