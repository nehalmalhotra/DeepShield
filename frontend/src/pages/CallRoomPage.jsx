import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import NavBar from "../components/NavBar";
import LiveKitCallMedia from "../components/LiveKitCallMedia";
import ParticipantMonitoringPanel from "../components/ParticipantMonitoringPanel";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getCallToken, wsUrl } from "../utils/callApi";
import { promptDuration, promptLabel } from "../utils/promptLabels";
import { membersWithStableIds, upsertMemberById } from "../utils/memberRoster";

/*
 * In-call monitoring.
 *
 * Opens ws://<host>/call/monitor?token=<call_token> and speaks the full
 * message schema:
 *
 *   incoming: status | challenge | occlusion_challenge | error | room_snapshot
 *             | member_update | monitoring_snapshot | monitoring_update
 *   outgoing: challenge_response | occlusion_frame | occlusion_finish
 */

const FRAME_WIDTH = 320;
const CHALLENGE_FPS_MS = 100;           // ~10 fps while answering a challenge
const DEFAULT_CHALLENGE_TIMEOUT = 20;   // seconds, only if the server says nothing
const RECONNECT_DELAYS_MS = [1000, 2000, 4000];

const MSG_EXPIRED = "Session expired, re-verify";
const MSG_REVOKED = "Verification failed — you must re-verify to rejoin";

const roomStyles = `
  .cr-grid { display: grid; grid-template-columns: 1fr 330px; gap: 22px; align-items: start; }
  @media(max-width:820px){ .cr-grid { grid-template-columns: 1fr; } }

  .cr-cam { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
            overflow: hidden; position: relative; min-height: 380px; }
  .cr-media-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; }
  .cr-media-tile { position: relative; aspect-ratio: 4 / 3; min-width: 0; overflow: hidden;
                   background: rgba(0,0,0,.35); }
  .cr-media-tile video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cr-media-tile.local video { transform: scaleX(-1); }
  .cr-media-placeholder { width: 100%; height: 100%; display: flex; flex-direction: column;
                          align-items: center; justify-content: center; gap: 6px; color: var(--text); }
  .cr-media-placeholder small { color: var(--muted); }
  .cr-media-label { position: absolute; bottom: 10px; left: 10px; padding: 4px 9px;
                    border-radius: 16px; background: rgba(0,0,0,.6); color: #fff; font-size: 12px; }
  .cr-verification { position: absolute; top: 10px; right: 10px; padding: 4px 10px;
                     border-radius: 16px; background: rgba(0,0,0,.65); font-size: 12px;
                     font-weight: 700; color: var(--amber); }
  .cr-verification[data-status="verified"] { color: var(--green); }
  .cr-verification[data-status="unverified"] { color: var(--red); }
  .cr-media-status { position: absolute; top: 12px; left: 12px; z-index: 3; padding: 4px 10px;
                     border-radius: 16px; background: rgba(0,0,0,.6); color: var(--text); font-size: 11px; }
  .cr-monitor-video { position: absolute; left: -10000px; width: 1px; height: 1px; opacity: 0; }
  .cr-media-controls { display: flex; justify-content: center; gap: 10px; padding: 12px; flex-wrap: wrap; }
  .cr-audio-start { margin: 0 auto 8px; }
  .cr-media-error, .cr-media-loading { padding: 32px 16px; text-align: center; color: var(--amber); }

  .cr-badge {
    position: absolute; top: 12px; right: 12px; display: flex; align-items: center; gap: 10px;
    background: rgba(0,0,0,.6); border: 1px solid rgba(255,255,255,.12); border-radius: 30px;
    padding: 9px 18px;
  }
  .cr-badge strong { color: var(--muted); font-size: 12px; text-transform: uppercase; }
  .cr-badge span { color: var(--amber); font-size: 12px; font-weight: 700; }

  .cr-people { display: flex; flex-direction: column; gap: 0; }
  .cr-person { display: flex; align-items: center; gap: 10px; padding: 11px 0;
               border-bottom: 1px solid rgba(255,255,255,.05); font-size: 15px; }
  .cr-person:last-child { border-bottom: none; }
  .cr-person.inactive { opacity: .45; }
  .cr-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .cr-dot.grey   { background: var(--dimmer); }
  .cr-person-name { flex: 1; color: var(--text); }
  .cr-person-you { color: var(--cyan); font-size: 12px; letter-spacing: .06em; }
  .cr-person-meta { font-size: 12px; color: var(--muted); letter-spacing: .04em; text-transform: uppercase; }

  .cr-roombar { display: flex; align-items: center; justify-content: space-between;
                gap: 14px; flex-wrap: wrap; margin-bottom: 20px; }
  .cr-roomcode { font-family: 'Cinzel', serif; font-size: 26px; font-weight: 700;
                 color: var(--cyan); letter-spacing: .2em; }
  .cr-roombar-left { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }

  .cr-notice { margin-top: 14px; font-size: 13px; color: var(--amber); }

  .cr-overlay { position: fixed; inset: 0; z-index: 120; background: rgba(6,13,22,.92);
                backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; padding: 20px; }
  .cr-modal { background: var(--card); border: 1px solid var(--border); border-radius: 16px;
              padding: 36px 32px; max-width: 460px; width: 100%; text-align: center; }
  .cr-modal h2 { font-family: 'Cinzel', serif; font-size: 22px; color: #fff; margin-bottom: 14px; }
  .cr-modal p { font-size: 15px; color: var(--muted); line-height: 1.7; font-weight: 300; }
  .cr-countdown { font-family: 'Cinzel', serif; font-size: 56px; font-weight: 700; color: var(--cyan);
                  line-height: 1; margin: 14px 0 6px; text-shadow: 0 0 30px rgba(0,188,212,.5); }
  .cr-prompt { font-family: 'Cinzel', serif; font-size: 24px; color: #fff; margin: 6px 0 12px; }

  .cr-monitoring { margin-top: 20px; display: grid; gap: 12px; }
  .cr-monitoring dl { display: grid; grid-template-columns: minmax(150px, 1fr) 2fr;
                      gap: 5px 12px; font-size: 13px; }
  .cr-monitoring dt { color: var(--muted); }
  .cr-monitoring dd { margin: 0; overflow-wrap: anywhere; color: var(--text); }
`;

/** A finite number > 0 from the wire, else the fallback. */
function positiveNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

export default function CallRoomPage() {
  const { roomId } = useParams();
  const navigate = useNavigate();
  // The full per-signal panel is a demo/debugging aid only: /call/<room>?debug=1
  const [searchParams] = useSearchParams();
  const debugPanel = searchParams.get("debug") === "1";

  const [members, setMembers] = useState([]);
  const [monitoringByParticipant, setMonitoringByParticipant] = useState({});
  const [selfMemberId, setSelfMemberId] = useState(null);
  const [challenge, setChallenge] = useState(null);
  const [fatal, setFatal] = useState(null);      // { title, message } — terminal
  const [notice, setNotice] = useState(null);    // transient server "error" messages
  const [copied, setCopied] = useState(false);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const liveKitRoomRef = useRef(null);
  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const attemptRef = useRef(0);
  const leavingRef = useRef(false);
  const challengeFramesRef = useRef([]);
  const challengeTimersRef = useRef([]);
  const awaitingChallengeResultRef = useRef(false);
  const frameIdCounterRef = useRef(0);
  const membersRef = useRef([]);

  const callToken = getCallToken();

  /* ── No call token at all: the user never passed join-verify ── */
  useEffect(() => {
    if (!callToken) navigate("/call/join", { replace: true });
  }, [callToken, navigate]);

  const handleRoomReady = useCallback((room) => {
    liveKitRoomRef.current = room;
  }, []);

  const handleMediaError = useCallback((error) => {
    console.error("[call] LiveKit media error:", error);
    if (error?.status === 401) {
      clearCallToken();
      setFatal({ title: "Session expired", message: MSG_EXPIRED });
      return;
    }
    if (error?.status === 403 || error?.status === 404) {
      setNotice("Room access could not be verified. Leave and rejoin the call.");
      return;
    }
    setNotice("Secure media is unavailable. Check your camera, microphone and network permissions.");
  }, []);

  const setMonitorVideoElement = useCallback((video) => {
    videoRef.current = video;
  }, []);

  /* ── One JPEG data URL from the current video frame, 320px wide ── */
  const grabFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return null;

    const width = FRAME_WIDTH;
    const height = Math.round(width * (video.videoHeight || 480) / (video.videoWidth || 640));
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, width, height);
    try {
      return canvas.toDataURL("image/jpeg", 0.6);
    } catch {
      return null;
    }
  }, []);

  /* ── Socket lifecycle: connect, reconnect and liveness challenges ── */
  useEffect(() => {
    if (!callToken) return;

    let disposed = false;
    membersRef.current = [];

    const clearChallengeTimers = () => {
      challengeTimersRef.current.forEach(clearInterval);
      challengeTimersRef.current.forEach(clearTimeout);
      challengeTimersRef.current = [];
    };

    /* ── Challenge: record ~10 fps for the prompt's duration, then answer ── */
    const startChallenge = (msg) => {
      const isOcclusion = msg.type === "occlusion_challenge";
      const prompt = msg.prompt || "";

      // The server states its own timing (ws-protocol.md §4). Count down from
      // remaining_seconds, NOT timeout_seconds: on a reconnect the deadline
      // still runs from when the challenge was first issued, so a resumed
      // challenge has less than the full window left.
      const deadlineRemainingSec = positiveNumber(
        msg.remaining_seconds,
        positiveNumber(msg.timeout_seconds, DEFAULT_CHALLENGE_TIMEOUT),
      );
      // Capture length is per-prompt and also server-stated; promptDuration()
      // is only a fallback for a server that predates duration_seconds.
      const captureDurationSec = Math.min(
        deadlineRemainingSec,
        positiveNumber(msg.duration_seconds, promptDuration(prompt)),
      );
      const countdownSec = isOcclusion ? captureDurationSec : deadlineRemainingSec;
      const durationSec = isOcclusion
        ? captureDurationSec
        : positiveNumber(msg.duration_seconds, promptDuration(prompt));
      const nextFrameSequence = Number(msg.next_frame_sequence);
      if (isOcclusion && Number.isSafeInteger(nextFrameSequence) && nextFrameSequence > 0) {
        frameIdCounterRef.current = Math.max(
          frameIdCounterRef.current,
          nextFrameSequence - 1,
        );
      }

      clearChallengeTimers();
      challengeFramesRef.current = [];
      awaitingChallengeResultRef.current = false;

      setChallenge({
        kind: isOcclusion ? "occlusion" : "facial",
        challengeId: msg.challenge_id || null,
        prompt,
        label: isOcclusion ? msg.instruction : promptLabel(prompt),
        remaining: Math.ceil(countdownSec),
        phase: "recording",
        progress: "waiting_for_action",
        result: null,
      });

      const capture = setInterval(() => {
        const frame = grabFrame();
        if (!frame) return;
        if (isOcclusion) {
          const ws = wsRef.current;
          if (!ws || ws.readyState !== WebSocket.OPEN) return;
          frameIdCounterRef.current += 1;
          ws.send(JSON.stringify({
            type: "occlusion_frame",
            challenge_id: msg.challenge_id,
            frame,
            frame_id: `occlusion-${Date.now()}-${frameIdCounterRef.current}`,
            frame_sequence: frameIdCounterRef.current,
            monotonic_timestamp_ms: performance.now(),
          }));
        } else {
          challengeFramesRef.current.push(frame);
        }
      }, CHALLENGE_FPS_MS);

      const tick = setInterval(() => {
        setChallenge(prev => (prev ? { ...prev, remaining: Math.max(0, prev.remaining - 1) } : prev));
      }, 1000);

      const finish = setTimeout(() => {
        clearInterval(capture);
        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          if (isOcclusion) {
            ws.send(JSON.stringify({
              type: "occlusion_finish",
              challenge_id: msg.challenge_id,
            }));
          } else {
            const frames = [...challengeFramesRef.current];
            // No `passed` flag: the server decides from these frames.
            ws.send(JSON.stringify({ type: "challenge_response", frames }));
            awaitingChallengeResultRef.current = true;
          }
          challengeFramesRef.current = [];
          setChallenge(prev => (prev ? { ...prev, phase: "sent" } : prev));
        } else {
          setChallenge(null);
        }
      }, durationSec * 1000);

      challengeTimersRef.current = [capture, tick, finish];
    };

    const showChallengeResult = (result) => {
      awaitingChallengeResultRef.current = false;
      clearChallengeTimers();
      setChallenge(prev => (prev ? { ...prev, phase: "result", result } : prev));
      const close = setTimeout(() => setChallenge(null), result === "failed" ? 2500 : 1600);
      challengeTimersRef.current = [close];
    };

    const showOcclusionResult = (status) => {
      clearChallengeTimers();
      const result = status === "occlusion_verified"
        ? "occlusion_verified"
        : status === "insufficient_camera_quality"
          ? "insufficient_camera_quality"
          : "challenge_failed";
      setChallenge(prev => (prev
        ? { ...prev, phase: "result", progress: result, result }
        : prev));
      challengeTimersRef.current = [setTimeout(() => setChallenge(null), 3000)];
    };

    const acceptMonitoringEvent = (candidate) => {
      if (
        !candidate
        || candidate.room_id !== roomId
        || typeof candidate.participant_identity !== "string"
        || !membersRef.current.some(
          member => member.member_id === candidate.participant_identity,
        )
      ) {
        return;
      }
      setMonitoringByParticipant(prev => {
        // Freshness is judged on this laptop's clock: record when each server
        // timestamp value was first seen here (server and viewer clocks differ).
        const previous = prev[candidate.participant_identity];
        const seenAt = Date.now();
        const firstSeen = (value, previousValue, previousSeenAt) => (
          !value ? null : value === previousValue ? previousSeenAt : seenAt
        );
        return {
          ...prev,
          [candidate.participant_identity]: {
            ...candidate,
            client_frame_seen_at: firstSeen(
              candidate.last_processed_frame_at,
              previous?.last_processed_frame_at,
              previous?.client_frame_seen_at,
            ),
            client_model_observation_seen_at: firstSeen(
              candidate.visual_deepfake_detection?.last_observation_at,
              previous?.visual_deepfake_detection?.last_observation_at,
              previous?.client_model_observation_seen_at,
            ),
          },
        };
      });
    };

    /* ── Every message type in the schema ── */
    const handleMessage = (msg) => {
      switch (msg.type) {
        case "status":
          if (awaitingChallengeResultRef.current) {
            showChallengeResult(msg.liveness_status === "passed" ? "passed" : "failed");
          }
          if (msg.liveness_status === "failed") {
            setFatal({ title: "Verification failed", message: MSG_REVOKED });
          }
          break;

        case "challenge":
        case "occlusion_challenge":
          startChallenge(msg);
          break;

        case "occlusion_progress":
          setChallenge(prev => (
            prev && prev.challengeId === msg.challenge_id
              ? { ...prev, progress: msg.status }
              : prev
          ));
          break;

        case "occlusion_result":
          showOcclusionResult(msg.status);
          break;

        case "error":
          console.warn("[call] server error message:", msg.detail);
          setNotice(`Server: ${msg.detail || "unknown error"}`);
          break;

        case "room_snapshot":
          {
            const nextMembers = membersWithStableIds(msg.members);
            membersRef.current = nextMembers;
            setMembers(nextMembers);
            const participantIds = new Set(nextMembers.map(member => member.member_id));
            setMonitoringByParticipant(prev => Object.fromEntries(
              Object.entries(prev).filter(([identity]) => participantIds.has(identity)),
            ));
          }
          if (typeof msg.self_member_id === "string") {
            setSelfMemberId(msg.self_member_id);
          }
          break;

        case "member_update": {
          setMembers(prev => {
            const nextMembers = upsertMemberById(prev, msg);
            membersRef.current = nextMembers;
            return nextMembers;
          });
          break;
        }

        case "monitoring_snapshot": {
          if (msg.room_id !== roomId || !Array.isArray(msg.participants)) break;
          setMonitoringByParticipant({});
          msg.participants.forEach(acceptMonitoringEvent);
          break;
        }

        case "monitoring_update":
          acceptMonitoringEvent(msg);
          break;

        default:
          console.warn("[call] unknown message type from server:", msg.type, msg);
      }
    };

    const connect = () => {
      if (disposed || leavingRef.current) return;

      const ws = new WebSocket(wsUrl(`/call/monitor?token=${encodeURIComponent(callToken)}`));
      wsRef.current = ws;

      ws.onopen = () => {
        if (disposed) return;
        attemptRef.current = 0;
        setNotice(null);
      };

      ws.onmessage = (event) => {
        if (disposed) return;
        let msg;
        try {
          msg = JSON.parse(event.data);
        } catch {
          console.warn("[call] non-JSON message from server:", event.data);
          return;
        }
        if (!msg || typeof msg !== "object") {
          console.warn("[call] unexpected message payload:", msg);
          return;
        }
        handleMessage(msg);
      };

      ws.onerror = () => { /* the close handler below decides what to do */ };

      ws.onclose = (event) => {
        if (disposed || leavingRef.current) return;
        clearChallengeTimers();
        setChallenge(null);

        if (event.code === 4401) {
          clearCallToken();
          setFatal({ title: "Session expired", message: MSG_EXPIRED });
          return;
        }
        if (event.code === 4403) {
          clearCallToken();
          setFatal({ title: "Verification failed", message: MSG_REVOKED });
          return;
        }

        const attempt = attemptRef.current;
        if (attempt < RECONNECT_DELAYS_MS.length) {
          const delay = RECONNECT_DELAYS_MS[attempt];
          attemptRef.current = attempt + 1;
          setNotice(`Connection lost — reconnecting (attempt ${attempt + 1} of ${RECONNECT_DELAYS_MS.length})…`);
          reconnectTimerRef.current = setTimeout(connect, delay);
        } else {
          setFatal({ title: "Session expired", message: MSG_EXPIRED });
        }
      };
    };

    connect();

    return () => {
      disposed = true;
      clearChallengeTimers();
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      const ws = wsRef.current;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close(1000, "page closed");
      }
      wsRef.current = null;
    };
  }, [callToken, grabFrame, roomId]);

  /* ── Leave ── */
  const handleLeave = useCallback(() => {
    leavingRef.current = true;

    const leaveRequest = fetch(`/call/rooms/${encodeURIComponent(roomId)}/leave`, {
      method: "POST",
      headers: callHeaders(),
    })
      .catch(() => { /* leaving anyway */ });
    const disconnectRequest = liveKitRoomRef.current?.disconnect()
      .catch((error) => console.warn("[call] LiveKit disconnect failed:", error));

    Promise.all([leaveRequest, Promise.resolve(disconnectRequest)]).finally(() => {
        const ws = wsRef.current;
        if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
          ws.close(1000, "left the call");
        }
        navigate("/profile");
      });
  }, [roomId, navigate]);

  const handleCopy = () => {
    navigator.clipboard?.writeText(roomId)
      .then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1800);
      })
      .catch(() => setCopied(false));
  };

  return (
    <div className="cp">
      <style>{callTheme}</style>
      <style>{roomStyles}</style>
      <NavBar />

      <div className="cp-inner">
        <div className="cr-roombar">
          <div className="cr-roombar-left">
            <span className="cp-label" style={{ marginBottom: 0 }}>Room code</span>
            <span className="cr-roomcode">{roomId}</span>
            <button className="cp-btn-ghost" onClick={handleCopy}>{copied ? "Copied ✓" : "Copy"}</button>
          </div>
          <button className="cp-btn-danger" onClick={handleLeave}>Leave call</button>
        </div>

        <div className="cr-grid">
          {/* ── Left: own preview and unavailable detector state ── */}
          <div>
            <div className="cr-cam">
              <LiveKitCallMedia
                roomId={roomId}
                members={members}
                monitoring={monitoringByParticipant}
                onError={handleMediaError}
                onRoomReady={handleRoomReady}
                onMonitorVideoElement={setMonitorVideoElement}
              />
              <div className="cr-badge" role="status">
                <strong>Visual deepfake detection</strong>
                <span>NOT IMPLEMENTED</span>
              </div>
            </div>
            {debugPanel && (
              <p className="cr-notice">
                Behavioral consistency is reported separately and is not evidence of visual authenticity.
              </p>
            )}
            {/* Used only to capture frames for explicit liveness challenges. */}
            <canvas ref={canvasRef} style={{ display: "none" }} />

            {notice && <div className="cr-notice">{notice}</div>}
          </div>

          {/* ── Right: participants ── */}
          <div className="cp-card">
            <div className="cp-label">Participants</div>
            <div className="cr-people">
              {members.length === 0 && <div className="cp-text">Waiting for the room…</div>}
              {members.map((member) => {
                const inactive = member.state === "offline" || member.state === "stale";
                const isSelf = member.member_id === selfMemberId;
                return (
                  <div className={`cr-person ${inactive ? "inactive" : ""}`} key={member.member_id}>
                    <div className="cr-dot grey" />
                    <div className="cr-person-name">
                      {member.name || "Unknown"}{" "}
                      {isSelf && <span className="cr-person-you">(you)</span>}
                      <div className="cr-person-meta">{member.phone_masked}</div>
                    </div>
                    <div className="cr-person-meta">{inactive ? "OFFLINE" : "IN ROOM"}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
        {debugPanel && (
          <div className="cr-monitoring">
            <ParticipantMonitoringPanel
              members={members}
              monitoring={monitoringByParticipant}
              roomId={roomId}
            />
          </div>
        )}
      </div>

      {/* ── Challenge modal ── */}
      {challenge && !fatal && (
        <div className="cr-overlay">
          <div className="cr-modal">
            {challenge.phase === "recording" && (
              <>
                <h2>{challenge.kind === "occlusion" ? "Occlusion liveness check" : "Liveness check"}</h2>
                <div className="cr-prompt">{challenge.label}</div>
                <div className="cr-countdown">{challenge.remaining}</div>
                <p>
                  {challenge.kind === "occlusion"
                    ? ({
                      waiting_for_action: "Waiting for action",
                      hand_detected: "Hand detected",
                      occlusion_verified: "Occlusion verified",
                      challenge_failed: "Challenge failed",
                      insufficient_camera_quality: "Insufficient camera quality",
                    }[challenge.progress] || "Waiting for action")
                    : "Do it now, facing the camera."}
                </p>
              </>
            )}
            {challenge.phase === "sent" && (
              <>
                <h2>{challenge.kind === "occlusion" ? "Verifying hand movement…" : "Checking…"}</h2>
                <div className="cp-spinner" style={{ marginTop: 18 }} />
              </>
            )}
            {challenge.phase === "result" && (
              challenge.kind === "occlusion" ? (
                <>
                  <h2 style={{
                    color: challenge.result === "occlusion_verified"
                      ? "var(--green)"
                      : challenge.result === "challenge_failed"
                        ? "var(--red)"
                        : "var(--amber)",
                  }}>
                    {challenge.result === "occlusion_verified"
                      ? "Occlusion verified"
                      : challenge.result === "challenge_failed"
                        ? "Challenge failed"
                        : "Insufficient camera quality"}
                  </h2>
                  <p>
                    {challenge.result === "occlusion_verified"
                      ? "The requested hand movement was observed."
                      : challenge.result === "challenge_failed"
                        ? "The requested action was not verified. This result alone will not end the call."
                        : "We could not verify the action because the camera evidence was insufficient."}
                  </p>
                </>
              ) : (
                <>
                  <h2 style={{ color: challenge.result === "failed" ? "var(--red)" : "var(--green)" }}>
                    {challenge.result === "failed" ? "Verification failed" : "Verified"}
                  </h2>
                  <p>{challenge.result === "failed" ? MSG_REVOKED : "Liveness check passed — back to the call."}</p>
                </>
              )
            )}
          </div>
        </div>
      )}

      {/* ── Terminal states: 4401 / 4403 / exhausted reconnects ── */}
      {fatal && (
        <div className="cr-overlay">
          <div className="cr-modal">
            <h2>{fatal.title}</h2>
            <p>{fatal.message}</p>
            <div style={{ marginTop: 24, display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}>
              <Link className="cp-btn" to="/call/join">Re-verify</Link>
              <button className="cp-btn-ghost" onClick={() => navigate("/profile")}>Back to profile</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
