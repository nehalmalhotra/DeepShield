import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import NavBar from "../components/NavBar";
import LiveKitCallMedia from "../components/LiveKitCallMedia";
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
 *   incoming: status | challenge | occlusion_challenge | error | room_snapshot | member_update
 *   outgoing: frame  | challenge_response | occlusion_frame | occlusion_finish
 *
 * Frames go out every FRAME_INTERVAL_MS while the socket is open, the tab is
 * visible and no challenge is running; during a challenge they are buffered
 * and sent as the challenge response instead.
 */

const FRAME_INTERVAL_MS = 500;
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
  .cr-light { width: 20px; height: 20px; border-radius: 50%; flex-shrink: 0; }
  .cr-light.green  { background: var(--green); box-shadow: 0 0 16px var(--green); }
  .cr-light.yellow { background: var(--amber); box-shadow: 0 0 16px var(--amber); }
  .cr-light.red    { background: var(--red);   box-shadow: 0 0 16px var(--red); }
  .cr-light.unknown{ background: var(--dimmer); }
  .cr-badge-text { font-family: 'Cinzel', serif; font-size: 15px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
  .cr-badge-text.green { color: var(--green); }
  .cr-badge-text.yellow { color: var(--amber); }
  .cr-badge-text.red { color: var(--red); }
  .cr-badge-text.unknown { color: var(--muted); }
  .cr-score { font-size: 13px; color: var(--muted); letter-spacing: .04em; }

  .cr-people { display: flex; flex-direction: column; gap: 0; }
  .cr-person { display: flex; align-items: center; gap: 10px; padding: 11px 0;
               border-bottom: 1px solid rgba(255,255,255,.05); font-size: 15px; }
  .cr-person:last-child { border-bottom: none; }
  .cr-person.inactive { opacity: .45; }
  .cr-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .cr-dot.green  { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .cr-dot.yellow { background: var(--amber); box-shadow: 0 0 6px var(--amber); }
  .cr-dot.red    { background: var(--red);   box-shadow: 0 0 6px var(--red); }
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

  .cr-dev { margin-top: 22px; background: rgba(255,255,255,.03); border: 1px dashed var(--dimmer);
            border-radius: 10px; padding: 12px 16px; }
  .cr-dev summary { cursor: pointer; font-family: 'Cinzel', serif; font-size: 12px;
                    letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
  .cr-dev-body { display: flex; align-items: center; gap: 12px; margin-top: 14px; flex-wrap: wrap; }
  .cr-dev-body input[type=range] { flex: 1; min-width: 160px; accent-color: var(--cyan); }
  .cr-dev-val { font-family: 'Cinzel', serif; color: var(--cyan); font-size: 15px; min-width: 42px; }
  .cr-dev-label { font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
`;

/** A finite number > 0 from the wire, else the fallback. */
function positiveNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

const STATE_CLASS = { green: "green", yellow: "yellow", red: "red" };
const STATE_WORD = { green: "Verified", yellow: "Checking", red: "Failed" };

/** Coloured dot class for a participant's state. */
function memberDotClass(state) {
  if (state === "green" || state === "yellow" || state === "red") return state;
  return "grey"; // offline / stale / anything the backend adds later
}

export default function CallRoomPage() {
  const { roomId } = useParams();
  const navigate = useNavigate();

  const [status, setStatus] = useState({ state: null, score: null, signals: null });
  const [members, setMembers] = useState([]);
  const [selfMemberId, setSelfMemberId] = useState(null);
  const [challenge, setChallenge] = useState(null);
  const [fatal, setFatal] = useState(null);      // { title, message } — terminal
  const [notice, setNotice] = useState(null);    // transient server "error" messages
  const [connected, setConnected] = useState(false);
  const [copied, setCopied] = useState(false);
  const [devEnabled, setDevEnabled] = useState(false);
  const [devScore, setDevScore] = useState(0.9);
  const [behavioralRisk, setBehavioralRisk] = useState({
    status: "insufficient",
    risk: null,
    coverage: 0,
  });

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const liveKitRoomRef = useRef(null);
  const wsRef = useRef(null);
  const frameTimerRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const attemptRef = useRef(0);
  const leavingRef = useRef(false);
  const challengeActiveRef = useRef(false);
  const challengeFramesRef = useRef([]);
  const challengeTimersRef = useRef([]);
  const awaitingChallengeResultRef = useRef(false);
  const frameIdCounterRef = useRef(0);
  const performanceStartRef = useRef(null);
  useEffect(() => {
    performanceStartRef.current = performance.now();
  }, []);

  // Read inside the socket effect without making it a dependency.
  const devRef = useRef({ enabled: false, score: 0.9 });
  useEffect(() => { devRef.current = { enabled: devEnabled, score: devScore }; }, [devEnabled, devScore]);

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

  /* ── Socket lifecycle: connect, reconnect, frames, challenges ── */
  useEffect(() => {
    if (!callToken) return;

    let disposed = false;

    const clearChallengeTimers = () => {
      challengeTimersRef.current.forEach(clearInterval);
      challengeTimersRef.current.forEach(clearTimeout);
      challengeTimersRef.current = [];
    };

    const stopFrameTimer = () => {
      if (frameTimerRef.current) {
        clearInterval(frameTimerRef.current);
        frameTimerRef.current = null;
      }
    };

    const sendFrame = () => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      // Step 6: nothing goes out while the tab is hidden; the server's stale
      // detection covers the gap and we resume on return.
      if (document.hidden) return;
      // Step 4: during a challenge the frames belong to the response instead.
      if (challengeActiveRef.current) return;

      const frame = grabFrame();
      if (!frame) return;

      frameIdCounterRef.current += 1;
      const message = {
        type: "frame",
        frame,
        frame_id: `frame-${Date.now()}-${frameIdCounterRef.current}`,
        frame_sequence: frameIdCounterRef.current,
        monotonic_timestamp_ms: performanceStartRef.current === null
          ? null
          : performance.now() - performanceStartRef.current,
        wall_clock_timestamp_ms: Date.now(),
      };
      if (devRef.current.enabled) message.debug_score = devRef.current.score;
      ws.send(JSON.stringify(message));
    };

    const startFrameTimer = () => {
      stopFrameTimer();
      frameTimerRef.current = setInterval(sendFrame, FRAME_INTERVAL_MS);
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
      challengeActiveRef.current = true;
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
        challengeActiveRef.current = false;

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

    const showChallengeResult = (state) => {
      awaitingChallengeResultRef.current = false;
      clearChallengeTimers();
      setChallenge(prev => (prev ? { ...prev, phase: "result", result: state } : prev));
      const close = setTimeout(() => setChallenge(null), state === "red" ? 2500 : 1600);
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

    /* ── Every message type in the schema ── */
    const handleMessage = (msg) => {
      switch (msg.type) {
        case "status":
          setStatus({ state: msg.state, score: msg.score, signals: msg.signals });
          if (awaitingChallengeResultRef.current) showChallengeResult(msg.state);
          if (msg.state === "red") {
            // The server revokes the call token on red and closes with 4403;
            // show the outcome now rather than waiting for the close event.
            setFatal({ title: "Verification failed", message: MSG_REVOKED });
          }
          break;

        case "behavioral_risk":
          setBehavioralRisk({
            status: msg.status === "low_risk"
              || msg.status === "elevated_risk"
              ? msg.status
              : "insufficient",
            risk: typeof msg.risk === "number" ? msg.risk : null,
            coverage: typeof msg.coverage === "number" ? msg.coverage : 0,
          });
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
          if (msg.state) {
            setStatus(prev => ({ ...prev, state: msg.state, score: null, signals: null }));
          }
          showOcclusionResult(msg.status);
          break;

        case "error":
          console.warn("[call] server error message:", msg.detail);
          setNotice(`Server: ${msg.detail || "unknown error"}`);
          break;

        case "room_snapshot":
          setMembers(membersWithStableIds(msg.members));
          if (typeof msg.self_member_id === "string") {
            setSelfMemberId(msg.self_member_id);
          }
          break;

        case "member_update": {
          setMembers(prev => upsertMemberById(prev, msg));
          break;
        }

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
        setConnected(true);
        setNotice(null);
        startFrameTimer();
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
        setConnected(false);
        stopFrameTimer();
        clearChallengeTimers();
        challengeActiveRef.current = false;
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

    /* ── Step 6: pause/resume frames with tab visibility ── */
    const handleVisibility = () => {
      if (document.hidden) {
        console.log("[call] tab hidden — pausing frames");
        stopFrameTimer();
      } else if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        console.log("[call] tab visible — resuming frames");
        startFrameTimer();
      }
    };
    document.addEventListener("visibilitychange", handleVisibility);

    connect();

    return () => {
      disposed = true;
      document.removeEventListener("visibilitychange", handleVisibility);
      stopFrameTimer();
      clearChallengeTimers();
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      const ws = wsRef.current;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close(1000, "page closed");
      }
      wsRef.current = null;
    };
  }, [callToken, grabFrame]);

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

  const stateKey = STATE_CLASS[status.state] || "unknown";
  const stateWord = STATE_WORD[status.state] || (connected ? "Connecting" : "Offline");
  const scoreText = typeof status.score === "number" ? status.score.toFixed(2) : "—";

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
          {/* ── Left: own preview + traffic light ── */}
          <div>
            <div className="cr-cam">
              <LiveKitCallMedia
                roomId={roomId}
                members={members}
                onError={handleMediaError}
                onRoomReady={handleRoomReady}
                onMonitorVideoElement={setMonitorVideoElement}
              />
              <div className="cr-badge">
                <div className={`cr-light ${stateKey}`} />
                <div>
                  <div className={`cr-badge-text ${stateKey}`}>{stateWord}</div>
                  <div className="cr-score">score {scoreText}</div>
                </div>
              </div>
              <div className="cr-notice" role="status">
                {behavioralRisk.status === "insufficient"
                  ? "Behavioural data: collecting or insufficient — no conclusion"
                  : behavioralRisk.status === "elevated_risk"
                    ? "Behavioural risk indicator: elevated — this is not proof of a deepfake"
                    : "Behavioural risk indicator: low"}
              </div>
            </div>
            {/* Hidden encoder canvas — 320px wide frames for the socket. */}
            <canvas ref={canvasRef} style={{ display: "none" }} />

            {notice && <div className="cr-notice">{notice}</div>}

            {import.meta.env.DEV && (
              <details className="cr-dev">
                <summary>Dev</summary>
                <div className="cr-dev-body">
                  <label className="cr-dev-label">
                    <input
                      type="checkbox"
                      checked={devEnabled}
                      onChange={(e) => setDevEnabled(e.target.checked)}
                    />
                    Send debug_score
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.01"
                    value={devScore}
                    onChange={(e) => setDevScore(Number(e.target.value))}
                    disabled={!devEnabled}
                    aria-label="Debug score"
                  />
                  <span className="cr-dev-val">{devScore.toFixed(2)}</span>
                </div>
              </details>
            )}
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
                    <div className={`cr-dot ${memberDotClass(member.state)}`} />
                    <div className="cr-person-name">
                      {member.name || "Unknown"}{" "}
                      {isSelf && <span className="cr-person-you">(you)</span>}
                      <div className="cr-score">{member.phone_masked}</div>
                    </div>
                    <div className="cr-person-meta">{member.state}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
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
                  <h2 style={{ color: challenge.result === "red" ? "var(--red)" : "var(--green)" }}>
                    {challenge.result === "red" ? "Verification failed" : "Verified"}
                  </h2>
                  <p>{challenge.result === "red" ? MSG_REVOKED : "You're good — back to the call."}</p>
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
