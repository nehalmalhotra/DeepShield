import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import LiveKitCallMedia from "../components/LiveKitCallMedia";
import ParticipantMonitoringPanel from "../components/ParticipantMonitoringPanel";
import TrustDashboard from "../components/TrustDashboard";
import { callTheme } from "../utils/callTheme";
import { callHeaders, clearCallToken, getCallToken, wsUrl } from "../utils/callApi";
import { promptDuration, promptLabel } from "../utils/promptLabels";
import { membersWithStableIds, upsertMemberById } from "../utils/memberRoster";
import { trustBadge } from "../utils/verificationStatus";
import { initials } from "../utils/callDisplay";
import { createCheckFreeze } from "../utils/checkFreeze";
import { Track } from "livekit-client";
import {
  AlertIcon, CheckCircleIcon, CheckIcon, CloseIcon, CopyIcon, PhoneOffIcon,
  ShieldIcon, UsersIcon, XCircleIcon,
} from "../components/icons";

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
// A failed check never ends the call (docs/ws-protocol.md, "Checks in progress").
const MSG_CHECK_FAILED = "This check did not pass. You stay in the call; your badge shows High risk until the next check passes.";

const roomStyles = `
  .call-shell { flex: 1; min-height: 0; display: flex; flex-direction: column;
                background: var(--ds-bg); color: var(--ds-text); font-family: var(--font-sans); }

  /* ── Top bar ── */
  .cr-topbar { height: 56px; flex-shrink: 0; display: grid; grid-template-columns: 1fr auto 1fr;
               align-items: center; gap: var(--sp-4); padding: 0 var(--sp-4);
               border-bottom: 1px solid var(--ds-border); background: var(--ds-surface); }
  .cr-topbar-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .cr-topbar-right { display: flex; align-items: center; justify-content: flex-end; gap: var(--sp-2); }
  .cr-mark { display: grid; place-items: center; width: 28px; height: 28px; flex-shrink: 0;
             border-radius: var(--r-sm); background: var(--ds-accent); color: #fff; }
  .cr-topbar-label { color: var(--ds-muted); font-size: var(--fs-14); }
  .cr-roomcode { font-family: var(--font-mono); font-size: 15px; font-weight: 600; letter-spacing: .06em;
                 padding: 4px 8px; border-radius: 6px; background: var(--ds-elevated); color: var(--ds-text); }
  .cr-copy-wrap { position: relative; }
  .cr-copied { position: absolute; top: calc(100% + 8px); left: 50%; transform: translateX(-50%);
               padding: 4px 8px; border-radius: 6px; background: #000; color: #fff;
               font-size: var(--fs-12); font-weight: 500; white-space: nowrap; z-index: 40; }
  .cr-timer { display: inline-flex; align-items: center; gap: var(--sp-2); color: var(--ds-muted);
              font-size: var(--fs-14); font-variant-numeric: tabular-nums; }
  .cr-timer::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--ds-success); }

  /* ── Body: stage + drawer ── */
  .cr-body { flex: 1; min-height: 0; display: flex; position: relative; }
  .cr-stage { position: relative; flex: 1; min-width: 0; display: flex; flex-direction: column; }
  .cr-stage > .lk-room-container { flex: 1; min-height: 0; display: flex; flex-direction: column; }

  .cr-media-stage { flex: 1; min-height: 0; container-type: size;
                    padding: var(--sp-4) var(--sp-4) 104px; }
  .cr-media-grid { --gap: 12px; height: 100%; display: flex; flex-wrap: wrap;
                   justify-content: center; align-content: center; gap: var(--gap); }
  .cr-media-tile {
    position: relative; overflow: hidden; aspect-ratio: 16 / 9; flex-shrink: 0;
    width: min(
      calc((100cqw - (var(--cols) - 1) * var(--gap)) / var(--cols)),
      calc((100cqh - (var(--rows) - 1) * var(--gap)) / var(--rows) * 16 / 9)
    );
    border-radius: var(--r-lg); border: 1px solid var(--ds-border); background: #0f141b;
    transition: box-shadow var(--ease), border-color var(--ease);
  }
  .cr-media-tile.speaking { border-color: var(--ds-accent); box-shadow: 0 0 0 1px var(--ds-accent); }
  .cr-media-tile video { width: 100%; height: 100%; object-fit: cover; display: block; background: #000; }
  .cr-media-tile.local video { transform: scaleX(-1); }
  .cr-media-placeholder { width: 100%; height: 100%; display: flex; flex-direction: column;
                          align-items: center; justify-content: center; gap: var(--sp-3); }
  .cr-media-placeholder small { color: var(--ds-muted); font-size: var(--fs-12); }
  .cr-avatar { display: grid; place-items: center; width: clamp(48px, 22cqmin, 88px); aspect-ratio: 1;
               border-radius: 50%; background: var(--ds-elevated); border: 1px solid var(--ds-border);
               color: var(--ds-text); font-size: clamp(16px, 7cqmin, 28px); font-weight: 600; flex-shrink: 0; }
  .cr-media-chip { position: absolute; left: 12px; bottom: 12px; max-width: calc(100% - 24px);
                   display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px;
                   border-radius: var(--r-full); background: rgba(8, 11, 15, .68);
                   backdrop-filter: blur(6px); color: #fff; font-size: 13px; font-weight: 500; }
  .cr-media-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cr-chip-muted { display: inline-flex; color: #ff7a7a; }
  .cr-verification { position: absolute; top: 12px; left: 12px; backdrop-filter: blur(6px); }
  .cr-verification.pill-success { background: rgba(10, 44, 25, .88); }
  .cr-verification.pill-warning { background: rgba(54, 36, 6, .88); }
  .cr-verification.pill-danger  { background: rgba(60, 16, 16, .88); }
  .cr-verification.pill-neutral { background: rgba(20, 25, 33, .88); }

  .cr-monitor-video { position: absolute; left: -10000px; width: 1px; height: 1px; opacity: 0; }
  .cr-audio-start { position: absolute; top: var(--sp-4); left: 50%; transform: translateX(-50%); z-index: 8; }

  /* ── Floating control bar ── */
  .cr-media-controls { position: absolute; left: 50%; bottom: var(--sp-4); transform: translateX(-50%);
                       z-index: 6; display: flex; align-items: center; gap: 10px; height: 72px;
                       padding: 0 12px 0 18px; border: 1px solid var(--ds-border); border-radius: 20px;
                       background: var(--ds-surface); box-shadow: var(--shadow); }
  .cr-media-status { display: inline-flex; align-items: center; gap: var(--sp-2); height: 32px;
                     padding-right: 14px; margin-right: 4px; border-right: 1px solid var(--ds-border);
                     color: var(--ds-muted); font-size: 13px; white-space: nowrap; }
  .cr-media-status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--ds-warning); }
  .cr-media-status[data-state="connected"]::before { background: var(--ds-success); }
  .cr-media-status[data-state="disconnected"]::before { background: var(--ds-danger); }
  .cr-toolbar-sep { width: 1px; height: 28px; margin: 0 2px; background: var(--ds-border); }
  .cr-leave-icon { width: 64px; }

  .cr-media-error, .cr-media-loading { flex: 1; display: flex; flex-direction: column; align-items: center;
                                       justify-content: center; gap: var(--sp-3); padding: var(--sp-8);
                                       text-align: center; color: var(--ds-muted); font-size: var(--fs-14); }
  .cr-media-error { color: var(--ds-danger); }

  .cr-notice { position: absolute; left: 50%; bottom: 104px; transform: translateX(-50%); z-index: 7;
               max-width: min(560px, calc(100% - 32px)); }
  .cr-notice svg { color: var(--ds-warning); flex-shrink: 0; }

  /* ── Participants drawer ── */
  .cr-drawer { width: 340px; flex-shrink: 0; display: flex; flex-direction: column; min-height: 0;
               overflow-y: auto; border-left: 1px solid var(--ds-border); background: var(--ds-surface); }
  .cr-drawer[hidden] { display: none; }
  .cr-drawer-head { display: flex; align-items: center; justify-content: space-between;
                    padding: var(--sp-4) var(--sp-4) var(--sp-2); }
  .cr-drawer-head h2 { margin: 0; font-size: var(--fs-16); font-weight: 600; display: flex; align-items: center; gap: var(--sp-2); }
  .cr-people { list-style: none; margin: 0; padding: 0 var(--sp-2) var(--sp-3); }
  .cr-person { display: flex; align-items: center; gap: var(--sp-3); padding: 10px var(--sp-2);
               border-radius: var(--r-sm); }
  .cr-person:hover { background: var(--ds-elevated); }
  .cr-person.inactive { opacity: .5; }
  .cr-person .cr-avatar { width: 36px; font-size: var(--fs-14); }
  .cr-person-main { flex: 1; min-width: 0; }
  .cr-person-name { font-size: var(--fs-14); font-weight: 500; color: var(--ds-text);
                    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cr-person-you { color: var(--ds-muted); font-weight: 400; }
  .cr-person-meta { font-size: var(--fs-12); color: var(--ds-muted); }
  .cr-empty { padding: var(--sp-3) var(--sp-4); color: var(--ds-muted); font-size: var(--fs-14); }

  .cr-monitoring { border-top: 1px solid var(--ds-border); padding: var(--sp-4); }
  .cr-debug-note { margin: 0 0 var(--sp-3); font-size: var(--fs-12); color: var(--ds-warning); }
  .cr-monitor-panel h2 { margin: 0 0 var(--sp-3); font-size: var(--fs-14); font-weight: 600; }
  .cr-monitor-card { margin-bottom: var(--sp-2); border: 1px solid var(--ds-border);
                     border-radius: var(--r-md); background: var(--ds-elevated); }
  .cr-monitor-card summary { cursor: pointer; list-style: none; padding: var(--sp-3); border-radius: var(--r-md); }
  .cr-monitor-card summary::-webkit-details-marker { display: none; }
  .cr-monitor-card summary::after { content: "Show details"; display: block; margin-top: 6px;
                                    font-size: var(--fs-12); color: var(--ds-accent); }
  .cr-monitor-card[open] summary::after { content: "Hide details"; }
  .cr-monitor-card h3 { margin: 0 0 2px; font-size: var(--fs-14); font-weight: 600; }
  .cr-monitor-summary { display: block; font-size: var(--fs-12); color: var(--ds-muted); }
  .cr-monitor-card dl { margin: 0; padding: 0 var(--sp-3) var(--sp-3); }
  .cr-monitor-card dt { margin-top: var(--sp-2); font-size: 11px; color: var(--ds-muted); }
  .cr-monitor-card dd { margin: 0; font-size: 13px; overflow-wrap: anywhere; color: var(--ds-text); }

  /* ── Modals: challenges and terminal states ── */
  .cr-overlay { position: fixed; inset: 0; z-index: 120; display: flex; align-items: center; justify-content: center;
                padding: var(--sp-6); background: rgba(5, 8, 12, .72); backdrop-filter: blur(4px); }
  .cr-modal { width: 100%; max-width: 440px; padding: var(--sp-8); text-align: center;
              border: 1px solid var(--ds-border); border-radius: var(--r-lg);
              background: var(--ds-surface); box-shadow: var(--shadow); }
  .cr-modal h2 { margin: 0 0 var(--sp-2); font-size: var(--fs-20); font-weight: 600; color: var(--ds-text); }
  .cr-check-preview { display: block; width: 100%; max-width: 240px; aspect-ratio: 4 / 3; margin: var(--sp-3) auto;
                      object-fit: cover; transform: scaleX(-1); border-radius: var(--r-md); background: #000; }
  .cr-modal p { margin: 0; font-size: 15px; color: var(--ds-muted); line-height: 1.6; }
  .cr-modal .cr-modal-kicker { margin-bottom: var(--sp-3); font-size: var(--fs-14); font-weight: 500; color: var(--ds-muted); }
  .cr-prompt { font-size: var(--fs-24); font-weight: 600; line-height: 1.3; color: var(--ds-text); }
  .cr-ring { position: relative; width: 120px; height: 120px; margin: var(--sp-6) auto var(--sp-4); }
  .cr-ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }
  .cr-ring-track { fill: none; stroke: var(--ds-border); stroke-width: 6; }
  .cr-ring-bar { fill: none; stroke: var(--ds-accent); stroke-width: 6; stroke-linecap: round;
                 transition: stroke-dashoffset 1s linear; }
  .cr-countdown { position: absolute; inset: 0; display: grid; place-items: center;
                  font-size: var(--fs-40); font-weight: 600; font-variant-numeric: tabular-nums; color: var(--ds-text); }
  .cr-result-icon { display: grid; place-items: center; width: 56px; height: 56px; margin: 0 auto var(--sp-4);
                    border-radius: 50%; }
  .cr-result-icon.ok { background: var(--ds-success-soft); color: var(--ds-success); }
  .cr-result-icon.bad { background: var(--ds-danger-soft); color: var(--ds-danger); }
  .cr-result-icon.warn { background: var(--ds-warning-soft); color: var(--ds-warning); }
  .cr-modal .spinner { margin: var(--sp-6) auto 0; }
  .cr-modal-actions { margin-top: var(--sp-6); display: flex; gap: var(--sp-3); justify-content: center; flex-wrap: wrap; }

  @media (max-width: 900px) {
    .cr-drawer { position: fixed; top: calc(56px + var(--banner-offset)); right: 0; bottom: 0;
                 width: min(340px, 100%); z-index: 30; box-shadow: var(--shadow); }
  }
  @media (max-width: 640px) {
    .cr-topbar { grid-template-columns: 1fr auto; padding: 0 var(--sp-3); }
    .cr-timer, .cr-topbar-label, .cr-copy-text { display: none; }
    .cr-media-grid[data-count="2"] { --cols: 1 !important; --rows: 2 !important; }
    .cr-media-status { display: none; }
    .cr-media-controls { padding: 0 12px; gap: 8px; height: 64px; }
  }
`;

/** Cosmetic call duration, counted from when this screen mounted. */
function CallTimer() {
  const [startedAt] = useState(() => Date.now());
  const [now, setNow] = useState(startedAt);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const total = Math.max(0, Math.floor((now - startedAt) / 1000));
  const hours = Math.floor(total / 3600);
  const mm = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const ss = String(total % 60).padStart(2, "0");
  return (
    <span className="cr-timer" aria-label="Call duration">
      {hours > 0 ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`}
    </span>
  );
}

/** Countdown number inside a ring that empties as the value falls. */
/* Live self-view during a check: the call tiles show the held frame, this
   shows the raw camera the check is answered from. */
function CheckPreview({ stream }) {
  const ref = useRef(null);
  useEffect(() => {
    const video = ref.current;
    if (!video) return undefined;
    video.srcObject = stream;
    try {
      Promise.resolve(video.play?.()).catch(() => {});
    } catch { /* autoplay will start it */ }
    return () => { video.srcObject = null; };
  }, [stream]);
  return (
    <video
      ref={ref}
      className="cr-check-preview"
      data-testid="check-preview"
      aria-label="Your camera"
      autoPlay
      muted
      playsInline
    />
  );
}

function CountdownRing({ value }) {
  const [total, setTotal] = useState(value);
  if (value > total) setTotal(value);
  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const fraction = total > 0 ? Math.max(0, Math.min(1, value / total)) : 0;
  return (
    <div className="cr-ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle className="cr-ring-track" cx="60" cy="60" r={radius} />
        <circle
          className="cr-ring-bar"
          cx="60"
          cy="60"
          r={radius}
          strokeDasharray={circumference}
          strokeDashoffset={circumference * (1 - fraction)}
        />
      </svg>
      <div className="cr-countdown">{value}</div>
    </div>
  );
}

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

  /* ── Held camera during a liveness check (utils/checkFreeze.js) ── */
  const freezeRef = useRef(null);
  const [checkPreviewStream, setCheckPreviewStream] = useState(null);
  useEffect(() => {
    const freeze = createCheckFreeze({
      onChange: setCheckPreviewStream,
      getLocalVideoTrack: () => liveKitRoomRef.current?.localParticipant
        ?.getTrackPublication(Track.Source.Camera)?.track ?? null,
      getPreviewVideo: () => videoRef.current,
    });
    freezeRef.current = freeze;
    return () => {
      freezeRef.current = null;
      freeze.dispose();
    };
  }, []);

  const handleRoomReady = useCallback((room) => {
    liveKitRoomRef.current = room;
    // Media gone (disconnected, left): never leave the camera held.
    if (!room) freezeRef.current?.end("media_disconnected");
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
    // While a check holds the published video, answer it from the raw camera.
    const video = freezeRef.current?.frameSource() || videoRef.current;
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
        attempt: Number(msg.attempt) || 1,
        prompt,
        label: isOcclusion ? msg.instruction : promptLabel(prompt),
        remaining: Math.ceil(countdownSec),
        phase: "recording",
        progress: "waiting_for_action",
        result: null,
      });
      // The others see the last frame from before the check until it ends
      // (both attempts); this attempt's deadline caps the hold.
      freezeRef.current?.begin(
        msg.check_id || msg.challenge_id || `${msg.type}:${prompt}`,
        deadlineRemainingSec * 1000,
      );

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
          // A final result ends the check: back to the live camera. A
          // failed check is not fatal; the call goes on.
          if (msg.liveness_status === "passed" || msg.liveness_status === "failed") {
            freezeRef.current?.end("result");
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
          // final === false: a second attempt follows at once, still held.
          if (msg.final !== false) freezeRef.current?.end("result");
          break;

        case "check_started":
        case "check_ended":
          // Another participant's check (their video is held meanwhile).
          // Not shown yet; the Trust Dashboard entry carries check_in_progress.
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
        // No socket, no check result: never leave the camera held.
        freezeRef.current?.end("disconnected");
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
      freezeRef.current?.end("unmounted");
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

  // Trust Dashboard: open by default on wide screens. The participants
  // drawer opens by default only where both fit beside the video grid.
  const [trustOpen, setTrustOpen] = useState(
    () => typeof window === "undefined" || window.innerWidth >= 1200,
  );
  const [panelOpen, setPanelOpen] = useState(
    () => typeof window !== "undefined" && window.innerWidth >= 1600,
  );
  const narrowScreen = () => typeof window !== "undefined" && window.innerWidth <= 900;
  // On narrow screens both panels overlay the stage: show one at a time.
  const togglePanel = () => {
    if (!panelOpen && narrowScreen()) setTrustOpen(false);
    setPanelOpen(!panelOpen);
  };
  const toggleTrust = () => {
    if (!trustOpen && narrowScreen()) setPanelOpen(false);
    setTrustOpen(!trustOpen);
  };

  const toolbarExtras = (
    <>
      <span className="cr-toolbar-sep" aria-hidden="true" />
      <button
        type="button"
        className={`btn-icon ${trustOpen ? "is-active" : ""}`}
        aria-label={trustOpen ? "Hide trust dashboard" : "Show trust dashboard"}
        aria-pressed={trustOpen}
        aria-controls="td-panel"
        data-tip="Trust"
        onClick={toggleTrust}
      >
        <ShieldIcon />
      </button>
      <button
        type="button"
        className={`btn-icon ${panelOpen ? "is-active" : ""}`}
        aria-label={panelOpen ? "Hide participants" : "Show participants"}
        aria-pressed={panelOpen}
        aria-controls="cr-drawer"
        data-tip="Participants"
        onClick={togglePanel}
      >
        <UsersIcon />
      </button>
      <button
        type="button"
        className="btn-icon btn-icon-danger cr-leave-icon"
        aria-label="Leave"
        data-tip="Leave call"
        onClick={handleLeave}
      >
        <PhoneOffIcon />
      </button>
    </>
  );

  return (
    <div className="call-shell">
      <style>{callTheme}</style>
      <style>{roomStyles}</style>

      <header className="cr-topbar">
        <div className="cr-topbar-left">
          <span className="cr-mark" aria-hidden="true"><ShieldIcon size={16} strokeWidth={2} /></span>
          <span className="cr-topbar-label">Room</span>
          <span className="cr-roomcode">{roomId}</span>
          <span className="cr-copy-wrap">
            <button type="button" className="btn btn-ghost btn-sm" onClick={handleCopy}>
              {copied ? <CheckIcon size={16} /> : <CopyIcon size={16} />}
              <span className="cr-copy-text">{copied ? "Copied" : "Copy"}</span>
            </button>
            {copied && <span className="cr-copied" role="status">Copied</span>}
          </span>
        </div>
        <CallTimer />
        <div className="cr-topbar-right">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={togglePanel}
            aria-label={`${members.length} participant${members.length === 1 ? "" : "s"}`}
            aria-pressed={panelOpen}
            aria-controls="cr-drawer"
          >
            <UsersIcon size={18} /> {members.length}
          </button>
          <button type="button" className="btn btn-danger" onClick={handleLeave}>Leave call</button>
        </div>
      </header>

      <div className="cr-body">
        <main className="cr-stage">
          <LiveKitCallMedia
            roomId={roomId}
            members={members}
            monitoring={monitoringByParticipant}
            onError={handleMediaError}
            onRoomReady={handleRoomReady}
            onMonitorVideoElement={setMonitorVideoElement}
            toolbarExtras={toolbarExtras}
          />
          {/* Used only to capture frames for explicit liveness challenges. */}
          <canvas ref={canvasRef} style={{ display: "none" }} />

          {notice && (
            <div className="cr-notice toast toast-warning" aria-live="polite">
              <AlertIcon size={16} />
              <span>{notice}</span>
            </div>
          )}
        </main>

        {/* ── Participants drawer ── */}
        <aside id="cr-drawer" className="cr-drawer" hidden={!panelOpen} aria-label="Participants">
          <div className="cr-drawer-head">
            <h2>Participants <span className="pill pill-neutral pill-plain">{members.length}</span></h2>
            <button
              type="button"
              className="btn-icon btn-icon-sm"
              aria-label="Close participants panel"
              onClick={() => setPanelOpen(false)}
            >
              <CloseIcon size={16} />
            </button>
          </div>
          {members.length === 0 && <div className="cr-empty">Waiting for the room…</div>}
          <ul className="cr-people">
            {members.map((member) => {
              const inactive = member.state === "offline" || member.state === "stale";
              const isSelf = member.member_id === selfMemberId;
              const badge = trustBadge(monitoringByParticipant[member.member_id], member);
              return (
                <li className={`cr-person ${inactive ? "inactive" : ""}`} key={member.member_id}>
                  <span className="cr-avatar" aria-hidden="true">{initials(member.name)}</span>
                  <div className="cr-person-main">
                    <div className="cr-person-name">
                      {member.name || "Unknown"}
                      {isSelf && <span className="cr-person-you"> (you)</span>}
                    </div>
                    <div className="cr-person-meta">
                      {member.phone_masked ? `${member.phone_masked} · ` : ""}
                      {inactive ? "Offline" : "In room"}
                    </div>
                  </div>
                  {isSelf ? (
                    <span className="pill pill-neutral pill-plain">You</span>
                  ) : (
                    <span className={`pill ${badge.pill}`} data-badge={badge.key}>
                      {badge.label}
                    </span>
                  )}
                </li>
              );
            })}
          </ul>
          {debugPanel && (
            <div className="cr-monitoring">
              <p className="cr-debug-note">
                Behavioral consistency is reported separately and is not evidence of visual authenticity.
              </p>
              <ParticipantMonitoringPanel
                members={members}
                monitoring={monitoringByParticipant}
                roomId={roomId}
              />
            </div>
          )}
        </aside>

        <TrustDashboard
          members={members}
          monitoring={monitoringByParticipant}
          selfMemberId={selfMemberId}
          open={trustOpen}
          onClose={() => setTrustOpen(false)}
        />
      </div>

      {/* ── Challenge modal ── */}
      {challenge && !fatal && (
        <div className="cr-overlay">
          <div className="cr-modal" role="dialog" aria-modal="true" aria-live="assertive">
            {challenge.phase === "recording" && (
              <>
                <h2 className="cr-modal-kicker">
                  {challenge.kind === "occlusion" ? "Occlusion liveness check" : "Liveness check"}
                </h2>
                <div className="cr-prompt">{challenge.label}</div>
                {challenge.attempt > 1 && <p>Second try, with a different action.</p>}
                {checkPreviewStream && <CheckPreview stream={checkPreviewStream} />}
                <CountdownRing
                  key={`${challenge.kind}-${challenge.challengeId || challenge.prompt}`}
                  value={challenge.remaining}
                />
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
                <div className="spinner" aria-hidden="true" />
              </>
            )}
            {challenge.phase === "result" && (
              challenge.kind === "occlusion" ? (
                <>
                  <div className={`cr-result-icon ${
                    challenge.result === "occlusion_verified"
                      ? "ok"
                      : challenge.result === "challenge_failed" ? "bad" : "warn"
                  }`}>
                    {challenge.result === "occlusion_verified"
                      ? <CheckCircleIcon size={28} />
                      : challenge.result === "challenge_failed"
                        ? <XCircleIcon size={28} />
                        : <AlertIcon size={28} />}
                  </div>
                  <h2>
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
                  <div className={`cr-result-icon ${challenge.result === "failed" ? "bad" : "ok"}`}>
                    {challenge.result === "failed" ? <XCircleIcon size={28} /> : <CheckCircleIcon size={28} />}
                  </div>
                  <h2>{challenge.result === "failed" ? "Check not passed" : "Verified"}</h2>
                  <p>{challenge.result === "failed" ? MSG_CHECK_FAILED : "Liveness check passed — back to the call."}</p>
                </>
              )
            )}
          </div>
        </div>
      )}

      {/* ── Terminal states: 4401 / 4403 / exhausted reconnects ── */}
      {fatal && (
        <div className="cr-overlay">
          <div className="cr-modal" role="alertdialog" aria-modal="true">
            <div className="cr-result-icon bad"><AlertIcon size={28} /></div>
            <h2>{fatal.title}</h2>
            <p>{fatal.message}</p>
            <div className="cr-modal-actions">
              <Link className="btn btn-primary btn-lg" to="/call/join">Re-verify</Link>
              <button className="btn btn-secondary btn-lg" onClick={() => navigate("/profile")}>Back to profile</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
