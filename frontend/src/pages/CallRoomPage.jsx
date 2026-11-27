import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import NavBar from "../components/NavBar";
import LiveKitCallMedia from "../components/LiveKitCallMedia";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getCallToken, wsUrl } from "../utils/callApi";
import { promptDuration, promptLabel } from "../utils/promptLabels";
import { canStart, challengeTiming, secondsLeft } from "../utils/challengeFlow";
import { MSG_EXPIRED, MSG_REVOKED, closeOutcome } from "../utils/closeReason";
import { membersWithStableIds, upsertMemberById } from "../utils/memberRoster";

/*
 * In-call monitoring.
 *
 * Opens ws://<host>/call/monitor?token=<call_token> and speaks the full
 * message schema:
 *
 *   incoming: status | challenge | error | room_snapshot | member_update
 *             | behavioral_risk
 *   outgoing: frame  | challenge_response
 *
 * Frames go out every FRAME_INTERVAL_MS while the socket is open, the tab is
 * visible and no challenge is running; during a challenge they are buffered
 * and sent as the challenge response instead.
 *
 * Video/audio between participants goes over LiveKit (<LiveKitCallMedia>),
 * media only. The monitor frames come from the same camera track LiveKit
 * publishes; if LiveKit cannot connect, the page falls back to its own camera
 * so verification keeps running without video.
 */

const FRAME_INTERVAL_MS = 500;
const FRAME_WIDTH = 320;
const CHALLENGE_FPS_MS = 100;           // ~10 fps while answering a challenge
const DEFAULT_CHALLENGE_TIMEOUT = 20;   // seconds, only if the server says nothing
const RECONNECT_DELAYS_MS = [1000, 2000, 4000];

const RECHECK_PENDING_MS = 35000;       // clear "Re-check sent" if nothing comes back

// status.detail on a challenge-resolving status (ws-protocol.md §4).
const CHALLENGE_DETAIL_TEXT = {
  action_failed: "The requested action wasn't detected.",
  face_mismatch: "The face in the check didn't match the enrolled face.",
  no_face: "No face was visible during the check.",
  multiple_faces: "More than one face was in view during the check.",
  no_frames: "No video reached the server for the check.",
  timeout: "The check wasn't completed in time.",
};

// /call/rooms/{id}/members/{member_id}/recheck errors shown to the presser.
const RECHECK_ERRORS = {
  recheck_cooldown: "You re-checked this person recently — wait a little.",
  recheck_not_available: "A check is already running for this person.",
  member_not_connected: "That person isn't connected to verification right now.",
};

const BEHAVIOURAL_TEXT = {
  insufficient: "Behaviour indicator: collecting / not enough data — no conclusion.",
  low_risk: "Behaviour indicator: typical for you.",
  elevated_risk: "Behaviour indicator: unusual — advisory only, not proof of anything.",
};

const roomStyles = `
  .cr-grid { display: grid; grid-template-columns: 1fr 330px; gap: 22px; align-items: start; }
  @media(max-width:820px){ .cr-grid { grid-template-columns: 1fr; } }

  .cr-cam { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
            overflow: hidden; position: relative; aspect-ratio: 4 / 3; }
  .cr-media { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
              overflow: hidden; position: relative; padding-top: 40px; }
  .cr-media-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; padding: 0 8px; }
  .cr-media-tile { position: relative; aspect-ratio: 4 / 3; min-width: 0; overflow: hidden;
                   border-radius: 10px; background: rgba(0,0,0,.35); }
  .cr-media-tile video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cr-media-tile.local video { transform: scaleX(-1); }
  .cr-media-placeholder { width: 100%; height: 100%; display: flex; flex-direction: column;
                          align-items: center; justify-content: center; gap: 6px; color: var(--text); }
  .cr-media-placeholder small { color: var(--muted); }
  .cr-media-label { position: absolute; bottom: 10px; left: 10px; padding: 4px 9px;
                    border-radius: 16px; background: rgba(0,0,0,.6); color: #fff; font-size: 12px; }
  .cr-media-status { position: absolute; top: 10px; left: 12px; z-index: 3; padding: 4px 10px;
                     border-radius: 16px; background: rgba(0,0,0,.6); color: var(--text); font-size: 11px; }
  .cr-monitor-video { position: absolute; left: -10000px; width: 1px; height: 1px; opacity: 0; }
  .cr-media-controls { display: flex; justify-content: center; gap: 10px; padding: 12px; flex-wrap: wrap; }
  .cr-audio-start { margin: 0 auto 8px; }
  .cr-media-error, .cr-media-loading { padding: 32px 16px; text-align: center; color: var(--muted); }
  .cr-tile-badges { position: absolute; top: 10px; right: 10px; display: flex; flex-direction: column;
                    align-items: flex-end; gap: 6px; }
  .cr-tile-badge { display: flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 16px;
                   background: rgba(0,0,0,.65); font-size: 12px; letter-spacing: .06em;
                   text-transform: uppercase; font-weight: 600; }
  .cr-tile-badge.green { color: var(--green); }
  .cr-tile-badge.yellow { color: var(--amber); }
  .cr-tile-badge.red { color: var(--red); }
  .cr-tile-badge.grey { color: var(--muted); }
  .cr-tile-dot { width: 10px; height: 10px; border-radius: 50%; }
  .cr-tile-dot.green { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .cr-tile-dot.yellow { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .cr-tile-dot.red { background: var(--red); box-shadow: 0 0 8px var(--red); }
  .cr-tile-dot.grey { background: var(--dimmer); }
  .cr-tile-flag { padding: 4px 10px; border-radius: 14px; background: rgba(0,0,0,.65);
                  color: var(--amber); font-size: 11px; }
  .cr-recheck { position: absolute; bottom: 10px; right: 10px; padding: 5px 12px; border-radius: 16px;
                border: 1px solid rgba(255,255,255,.25); background: rgba(0,0,0,.6); color: #fff;
                font-size: 12px; cursor: pointer; }
  .cr-recheck:disabled { opacity: .45; cursor: not-allowed; }
  .cr-advisory { margin-top: 12px; font-size: 13px; color: var(--muted); }
  .cr-own { display: flex; align-items: center; gap: 12px; margin-top: 12px; }
  .cr-cam video { width: 100%; height: 100%; object-fit: cover; display: block; transform: scaleX(-1); }
  .cr-camlabel {
    position: absolute; top: 12px; left: 12px; display: flex; align-items: center; gap: 6px;
    background: rgba(0,0,0,.55); border: 1px solid rgba(255,255,255,.1); border-radius: 20px;
    padding: 4px 12px; font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: var(--cyan);
  }
  .cr-livedot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); animation: crblink 1.4s infinite; }
  @keyframes crblink { 0%,100%{opacity:1} 50%{opacity:.3} }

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
  .cr-person-flag { font-size: 12px; color: var(--amber); }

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
  const [challenge, setChallenge] = useState(null);
  const [fatal, setFatal] = useState(null);      // { title, message } — terminal
  const [notice, setNotice] = useState(null);    // transient server "error" messages
  const [connected, setConnected] = useState(false);
  const [copied, setCopied] = useState(false);
  const [devEnabled, setDevEnabled] = useState(false);
  const [devScore, setDevScore] = useState(0.9);
  const [selfMemberId, setSelfMemberId] = useState(null);
  const [behavioralRisk, setBehavioralRisk] = useState(null);
  // "livekit": frames come from LiveKit's local camera track. "local": LiveKit
  // could not connect, so the page opens its own camera for verification.
  const [mediaMode, setMediaMode] = useState("livekit");
  const [recheckPending, setRecheckPending] = useState({});

  // The <video> the monitor frames are grabbed from (LiveKit's or our own).
  const monitorVideoRef = useRef(null);
  const videoRef = useRef(null);
  const liveKitRoomRef = useRef(null);
  const frameSeqRef = useRef(0);
  const perfStartRef = useRef(null);
  const recheckTimersRef = useRef({});
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const wsRef = useRef(null);
  const frameTimerRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const attemptRef = useRef(0);
  const leavingRef = useRef(false);
  const challengeActiveRef = useRef(false);
  const challengeFramesRef = useRef([]);
  const challengeTimersRef = useRef([]);
  // Set by the socket effect while a challenge card is waiting for Start;
  // the Start button calls it.
  const beginRecordingRef = useRef(null);
  const awaitingChallengeResultRef = useRef(false);

  // Read inside the socket effect without making it a dependency.
  const devRef = useRef({ enabled: false, score: 0.9 });
  useEffect(() => { devRef.current = { enabled: devEnabled, score: devScore }; }, [devEnabled, devScore]);

  const callToken = getCallToken();

  /* ── No call token at all: the user never passed join-verify ── */
  useEffect(() => {
    if (!callToken) navigate("/call/join", { replace: true });
  }, [callToken, navigate]);

  /* ── Media callbacks from <LiveKitCallMedia> ── */
  const handleMonitorVideoElement = useCallback((video) => {
    if (mediaMode === "livekit") monitorVideoRef.current = video;
  }, [mediaMode]);

  const handleRoomReady = useCallback((room) => {
    liveKitRoomRef.current = room;
  }, []);

  const handleMediaError = useCallback((error) => {
    console.warn("[call] media error:", error);
    const why = error?.status === 503
      ? "Video isn't configured on this server"
      : (error?.message || "Video could not connect");
    setNotice(`${why} — verification continues from your own camera.`);
    setMediaMode("local");
  }, []);

  /* ── Camera: only when LiveKit is unavailable (mediaMode "local") ── */
  useEffect(() => {
    if (mediaMode !== "local") return undefined;
    let mounted = true;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: "user" }, audio: false,
        });
        streamRef.current = stream;
        if (!mounted) {
          stream.getTracks().forEach(t => t.stop());
          return;
        }
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        video.playsInline = true;
        await video.play();
        monitorVideoRef.current = video;
      } catch (err) {
        console.error("Camera error:", err);
        setNotice("Camera unavailable — monitoring can't run without it.");
      }
    })();
    return () => {
      mounted = false;
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, [mediaMode]);

  /* ── One JPEG data URL from the current video frame, 320px wide ── */
  const grabFrame = useCallback(() => {
    const video = monitorVideoRef.current;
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
      // Step 6: nothing goes out while the tab is hidden. The server's frame
      // watchdog (FRAME_WATCHDOG_SECONDS, 4 s) then treats this member like
      // no face: yellow and a challenge, waiting here when the tab returns.
      if (document.hidden) return;
      // Step 4: during a challenge the frames belong to the response instead.
      if (challengeActiveRef.current) return;

      const frame = grabFrame();
      if (!frame) return;

      if (perfStartRef.current === null) perfStartRef.current = performance.now();
      frameSeqRef.current += 1;
      const message = {
        type: "frame",
        frame,
        // For the advisory behavioural indicator only (ws-protocol.md §3).
        frame_id: `f-${frameSeqRef.current}`,
        frame_sequence: frameSeqRef.current,
        monotonic_timestamp_ms: performance.now() - perfStartRef.current,
      };
      if (devRef.current.enabled) message.debug_score = devRef.current.score;
      ws.send(JSON.stringify(message));
    };

    const startFrameTimer = () => {
      stopFrameTimer();
      frameTimerRef.current = setInterval(sendFrame, FRAME_INTERVAL_MS);
    };

    /* ── Challenge: show the prompt + Start; on Start record ~10 fps for the
       prompt's duration, then answer. The server's deadline runs from when
       the card appeared, so not pressing Start ends in a server timeout. ── */
    const startChallenge = (msg) => {
      const prompt = msg.prompt || "";

      // Server-stated timing (ws-protocol.md §4): the deadline counts down
      // from remaining_seconds; promptDuration() is only a fallback for a
      // server that predates duration_seconds.
      const timing = challengeTiming(msg, Date.now(), {
        defaultTimeoutSec: DEFAULT_CHALLENGE_TIMEOUT,
        fallbackDurationSec: promptDuration(prompt),
      });

      clearChallengeTimers();
      // Monitor frames pause while the card is up (as during recording).
      challengeActiveRef.current = true;
      challengeFramesRef.current = [];
      awaitingChallengeResultRef.current = false;

      const view = (now) => ({
        remaining: secondsLeft(timing, now),
        startable: canStart(timing, now),
      });

      setChallenge({
        prompt,
        kind: msg.kind === "occlusion" ? "occlusion" : "regular",
        reason: msg.reason === "recheck" ? "recheck" : "yellow",
        label: msg.instruction || promptLabel(prompt),
        durationSec: Math.round(timing.durationMs / 100) / 10,
        ...view(Date.now()),
        phase: "ready",
        result: null,
      });

      // Recomputed from the deadline, not decremented, so it can't drift.
      const tick = setInterval(() => {
        setChallenge(prev => (prev ? { ...prev, ...view(Date.now()) } : prev));
      }, 250);
      challengeTimersRef.current = [tick];

      beginRecordingRef.current = () => {
        beginRecordingRef.current = null;
        if (!canStart(timing, Date.now())) return;
        setChallenge(prev => (prev ? { ...prev, phase: "recording" } : prev));
        record(timing.durationMs, tick);
      };
    };

    const record = (durationMs, tick) => {
      const capture = setInterval(() => {
        const frame = grabFrame();
        if (frame) challengeFramesRef.current.push(frame);
      }, CHALLENGE_FPS_MS);

      const finish = setTimeout(() => {
        clearInterval(capture);
        const frames = [...challengeFramesRef.current];
        challengeFramesRef.current = [];
        challengeActiveRef.current = false;

        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          // No `passed` flag: the server decides from these frames.
          ws.send(JSON.stringify({ type: "challenge_response", frames }));
          awaitingChallengeResultRef.current = true;
          setChallenge(prev => (prev ? { ...prev, phase: "sent" } : prev));
        } else {
          setChallenge(null);
        }
      }, durationMs);

      challengeTimersRef.current = [capture, tick, finish];
    };

    const showChallengeResult = (state) => {
      awaitingChallengeResultRef.current = false;
      clearChallengeTimers();
      setChallenge(prev => (prev ? { ...prev, phase: "result", result: state } : prev));
      const close = setTimeout(() => setChallenge(null), state === "red" ? 2500 : 1600);
      challengeTimersRef.current = [close];
    };

    const clearRecheck = (memberId) => {
      clearTimeout(recheckTimersRef.current[memberId]);
      delete recheckTimersRef.current[memberId];
      setRecheckPending(prev => {
        if (!prev[memberId]) return prev;
        const next = { ...prev };
        delete next[memberId];
        return next;
      });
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
            const why = CHALLENGE_DETAIL_TEXT[msg.detail];
            setFatal({ title: "Verification failed", message: why ? `${why} ${MSG_REVOKED}` : MSG_REVOKED });
            liveKitRoomRef.current?.disconnect();
          }
          break;

        case "challenge":
          startChallenge(msg);
          break;

        case "error":
          console.warn("[call] server error message:", msg.detail);
          setNotice(`Server: ${msg.detail || "unknown error"}`);
          break;

        case "room_snapshot":
          // Keyed by member_id (ws-protocol.md §4): it is also the LiveKit
          // participant identity, which is how a video tile finds its badge.
          setSelfMemberId(msg.self_member_id || null);
          setMembers(membersWithStableIds(msg.members));
          break;

        case "member_update": {
          setMembers(prev => upsertMemberById(prev, {
            member_id: msg.member_id,
            name: msg.name,
            phone_masked: msg.phone_masked,
            state: msg.state,
            flag: msg.flag ?? null,
            last_seen: Date.now() / 1000,
          }));
          // A re-check this user asked for has resolved once the member
          // leaves yellow (or gets flagged): that badge is all they see.
          if (msg.state !== "yellow" || msg.flag) clearRecheck(msg.member_id);
          break;
        }

        case "behavioral_risk":
          setBehavioralRisk({
            status: ["low_risk", "elevated_risk"].includes(msg.status) ? msg.status : "insufficient",
          });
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

        // The server accepts, then closes with 4401 / 4403 and a reason
        // (ws-protocol.md §2), so these arrive instead of a bare 1006.
        const outcome = closeOutcome(event.code, event.reason);
        if (outcome) {
          liveKitRoomRef.current?.disconnect();
          clearCallToken();
          // A red status may already have set a more specific message.
          setFatal(prev => prev || { title: outcome.title, message: outcome.message });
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

    const recheckTimers = recheckTimersRef.current;
    return () => {
      disposed = true;
      Object.values(recheckTimers).forEach(clearTimeout);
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

    fetch(`/call/rooms/${encodeURIComponent(roomId)}/leave`, {
      method: "POST",
      headers: callHeaders(),
    })
      .catch(() => { /* leaving anyway */ })
      .finally(() => {
        const ws = wsRef.current;
        if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
          ws.close(1000, "left the call");
        }
        liveKitRoomRef.current?.disconnect();
        if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
        navigate("/profile");
      });
  }, [roomId, navigate]);

  /* ── Re-check: the server challenges that member privately; we only see
        their badge change (member_update). ── */
  const handleRecheck = useCallback((memberId) => {
    setRecheckPending(prev => ({ ...prev, [memberId]: true }));
    clearTimeout(recheckTimersRef.current[memberId]);
    recheckTimersRef.current[memberId] = setTimeout(() => {
      setRecheckPending(prev => {
        const next = { ...prev };
        delete next[memberId];
        return next;
      });
    }, RECHECK_PENDING_MS);

    fetch(`/call/rooms/${encodeURIComponent(roomId)}/members/${encodeURIComponent(memberId)}/recheck`, {
      method: "POST",
      headers: callHeaders(),
    })
      .then(async (response) => {
        if (response.ok) return;
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "recheck_failed");
      })
      .catch((error) => {
        clearTimeout(recheckTimersRef.current[memberId]);
        setRecheckPending(prev => {
          const next = { ...prev };
          delete next[memberId];
          return next;
        });
        setNotice(RECHECK_ERRORS[error.message] || "Re-check could not be sent.");
      });
  }, [roomId]);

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
  // A frame status with no comparable face carries signals.reason instead
  // of a score; say which, rather than a bare dash.
  const reasonText = {
    no_face: "no face",
    bad_frame: "no face",
    multiple_faces: "2+ faces",
    no_baseline: "not enrolled",
    frame_timeout: "no video",
  }[status.signals?.reason];
  const scoreText = typeof status.score === "number"
    ? status.score.toFixed(2)
    : reasonText || "—";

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
          {/* ── Left: call video (LiveKit) or own camera fallback + own light ── */}
          <div>
            {mediaMode === "livekit" ? (
              <div className="cr-media">
                <LiveKitCallMedia
                  roomId={roomId}
                  members={members}
                  ownState={status.state}
                  onError={handleMediaError}
                  onRoomReady={handleRoomReady}
                  onMonitorVideoElement={handleMonitorVideoElement}
                  onRecheck={handleRecheck}
                  recheckPending={recheckPending}
                />
              </div>
            ) : (
              <div className="cr-cam">
                <video ref={videoRef} playsInline muted autoPlay />
                <div className="cr-camlabel"><div className="cr-livedot" />You (no video link)</div>
              </div>
            )}
            <div className="cr-own">
              <div className="cr-badge" style={{ position: "static" }}>
                <div className={`cr-light ${stateKey}`} />
                <div>
                  <div className={`cr-badge-text ${stateKey}`}>{stateWord}</div>
                  <div className="cr-score">you · score {scoreText}</div>
                </div>
              </div>
            </div>
            {behavioralRisk && (
              <div className="cr-advisory" role="status">{BEHAVIOURAL_TEXT[behavioralRisk.status]}</div>
            )}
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
                  <span className="cr-dev-val">ignored unless the backend runs with DEBUG_METRICS=1</span>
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
                const isSelf = member.member_id === selfMemberId;
                const state = isSelf ? status.state : member.state;
                const inactive = state === "offline" || state === "stale";
                return (
                  <div className={`cr-person ${inactive ? "inactive" : ""}`} key={member.member_id}>
                    <div className={`cr-dot ${memberDotClass(state)}`} />
                    <div className="cr-person-name">
                      {member.name || "Unknown"}{" "}
                      {isSelf && <span className="cr-person-you">(you)</span>}
                      <div className="cr-score">{member.phone_masked}</div>
                      {!isSelf && member.flag === "recheck_failed" && (
                        <div className="cr-person-flag">Re-check failed</div>
                      )}
                    </div>
                    <div className="cr-person-meta">{STATE_WORD[state] || "Unverified"}</div>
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
            {challenge.phase === "ready" && (
              <>
                <h2>{challenge.kind === "occlusion" ? "Hand check" : "Liveness check"}</h2>
                {challenge.reason === "recheck" && (
                  <p>Another participant asked for a quick re-check.</p>
                )}
                <div className="cr-prompt">{challenge.label}</div>
                <div className="cr-countdown">{challenge.remaining}</div>
                {challenge.startable ? (
                  <>
                    <p>
                      {challenge.kind === "occlusion"
                        ? "Face the camera, press Start, then do it and take your hand away again. "
                        : "Face the camera, then press Start and do it. "}
                      Recording takes {challenge.durationSec} s. It must be you:
                      the frames are matched to your enrolled face.
                    </p>
                    <button
                      className="cp-btn"
                      style={{ marginTop: 16 }}
                      onClick={() => beginRecordingRef.current?.()}
                    >
                      Start
                    </button>
                  </>
                ) : (
                  <p>Not enough time left to record. This check will fail when the countdown ends.</p>
                )}
              </>
            )}
            {challenge.phase === "recording" && (
              <>
                <h2>Recording…</h2>
                <div className="cr-prompt">{challenge.label}</div>
                <p>Do it now, facing the camera.</p>
              </>
            )}
            {challenge.phase === "sent" && (
              <>
                <h2>Checking…</h2>
                <div className="cp-spinner" style={{ marginTop: 18 }} />
              </>
            )}
            {challenge.phase === "result" && (
              <>
                <h2 style={{ color: { red: "var(--red)", green: "var(--green)" }[challenge.result] || "var(--amber)" }}>
                  {{ red: "Verification failed", green: "Verified" }[challenge.result] || "Not verified"}
                </h2>
                <p>
                  {{
                    red: MSG_REVOKED,
                    green: "You're good — back to the call.",
                  }[challenge.result]
                    || "That check didn't pass. Other participants see \u201cre-check failed\u201d on your tile and can ask for another check."}
                </p>
              </>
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
