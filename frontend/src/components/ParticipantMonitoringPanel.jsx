import { Fragment, useEffect, useState } from "react";

function formatValue(value, digits = 3) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "UNAVAILABLE";
}

// yaw/pitch are unitless face-geometry proxies (nose offset / face size), not
// angles; only roll is in degrees.
const HEAD_POSE_FORMAT = {
  yaw: value => `yaw proxy: ${value.toFixed(3)}`,
  pitch: value => `pitch proxy: ${value.toFixed(3)}`,
  roll: value => `roll: ${value.toFixed(1)}°`,
};

function formatHeadPose(headPose) {
  if (!headPose || typeof headPose !== "object") return "UNAVAILABLE";
  const values = Object.keys(HEAD_POSE_FORMAT)
    .filter(key => typeof headPose[key] === "number" && Number.isFinite(headPose[key]))
    .map(key => HEAD_POSE_FORMAT[key](headPose[key]));
  return values.length ? values.join(", ") : "UNAVAILABLE";
}

function formatBlinkFrequency(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(1)
    : "Not measured (live sampling too slow for blinks)";
}

function formatReasons(reasons) {
  return Array.isArray(reasons) && reasons.length ? reasons.join(", ") : "—";
}

/*
 * Freshness on the viewer's own clock. Comparing the server's wall-clock
 * timestamp with this laptop's Date.now() breaks across machines: a few ms
 * of skew makes the age negative and everything reads STALE. CallRoomPage
 * stamps when a timestamp value was first seen here; that is used when
 * present, the server time only as a fallback.
 */
function isFresh(seenAt, serverTimestamp, now, maxAgeMs) {
  const reference = typeof seenAt === "number" && Number.isFinite(seenAt)
    ? seenAt
    : serverTimestamp ? Date.parse(serverTimestamp) : NaN;
  if (!Number.isFinite(reference)) return false;
  if (now <= 0) return true;
  const ageMs = now - reference;
  return ageMs >= 0 && ageMs <= maxAgeMs;
}

function monitoringState(summary, fresh) {
  if (!summary) return "Monitoring unavailable";
  if (summary.video_track_status === "waiting_for_video") return "Waiting for video";
  if (summary.video_track_status === "subscribed") {
    if (!fresh) return "Waiting for video";
    return summary.signal_quality?.status === "good"
      ? "Monitoring"
      : "Insufficient data";
  }
  if (["muted", "unsubscribed", "unpublished"].includes(summary.video_track_status)) {
    return "Waiting for video";
  }
  return "Monitoring unavailable";
}

function baselineLabel(status) {
  if (status === "established") return "Established";
  if (status === "provisional") return "BASELINE PROVISIONAL";
  if (status === "missing" || status === "unavailable") return "Baseline unavailable";
  return "Baseline unavailable";
}

function riskLabel(risk) {
  if (risk?.status === "elevated_risk") return "Elevated behavioral deviation";
  if (risk?.status === "low_risk") return "Low behavioral deviation";
  return "Insufficient data";
}

function gazeLabel(gaze) {
  if (!gaze || typeof gaze !== "object") return "UNAVAILABLE";
  const x = formatValue(gaze.x);
  const y = formatValue(gaze.y);
  return x === "UNAVAILABLE" || y === "UNAVAILABLE" ? "UNAVAILABLE" : `x: ${x}, y: ${y}`;
}

function deepfakeStatusLabel(status) {
  switch (status) {
    case "PROCESSING":
      return "Processing";
    case "INSUFFICIENT_DATA":
      return "Insufficient data";
    case "PRELIMINARY_SIGNAL":
      return "Preliminary uncalibrated model signal; no authenticity verdict";
    default:
      return "Model unavailable";
  }
}

function deepfakeModelAvailability(deepfake) {
  if (deepfake?.model_available === true) return "Available";
  if (deepfake?.status === "PROCESSING") return "Loading";
  return "Unavailable";
}

/*
 * Fused-score detail. The server sends verification_debug only when it has
 * DEEPSHIELD_VERIFICATION_DEBUG on (default: APP_ENV=development); this panel
 * is itself only mounted with ?debug=1. End users only ever see the badge.
 */
function VerificationDebug({ debug }) {
  if (!debug || typeof debug !== "object") {
    return (
      <>
        <dt>Fused score</dt>
        <dd>Not sent by server (DEEPSHIELD_VERIFICATION_DEBUG off)</dd>
      </>
    );
  }
  const signals = debug.signals && typeof debug.signals === "object" ? debug.signals : {};
  const detail = Array.isArray(debug.baseline_detail) ? debug.baseline_detail : [];
  return (
    <>
      <dt>Fused score</dt>
      <dd data-testid="fused-score">
        {typeof debug.score === "number" && Number.isFinite(debug.score)
          ? `${debug.score.toFixed(3)} (verified at ≥ ${formatValue(debug.verified_min_score, 2)})`
          : "Not computed"}
      </dd>
      <dt>Available weight</dt>
      <dd data-testid="available-weight">
        {formatValue(debug.available_weight, 2)} (needs ≥ {formatValue(debug.min_available_weight, 2)})
      </dd>
      {Object.keys(signals).sort().map(name => {
        const signal = signals[name] || {};
        return (
          <Fragment key={name}>
            <dt>Signal: {name}</dt>
            <dd data-testid={`signal-${name}`}>
              value {formatValue(signal.value)} × weight {formatValue(signal.weight, 2)}
              {" → "}contribution {formatValue(signal.contribution)}
            </dd>
          </Fragment>
        );
      })}
      <dt>Baseline detail</dt>
      <dd data-testid="baseline-detail">{formatReasons(detail)}</dd>
    </>
  );
}

function ParticipantCard({ member, summary, now }) {
  const identity = member.member_id;
  const timestamp = summary?.last_processed_frame_at;
  const fresh = isFresh(summary?.client_frame_seen_at, timestamp, now, 5000);
  const features = summary?.live_features || {};
  const quality = summary?.signal_quality;
  const risk = summary?.behavioral_risk;
  const deepfake = summary?.visual_deepfake_detection;
  const deepfakeStatus = deepfakeStatusLabel(deepfake?.status);
  const deepfakeTimestamp = deepfake?.last_observation_at;
  // Unlike frames, a model observation is never assumed fresh before the
  // panel clock has started.
  const deepfakeFresh = now > 0 && isFresh(
    summary?.client_model_observation_seen_at,
    deepfakeTimestamp,
    now,
    (deepfake?.maximum_age_seconds || 30) * 1000,
  );

  return (
    <details className="cr-monitor-card" data-testid={`monitoring-${identity}`}>
      <summary>
        <h3>{member.name || "Unknown participant"}</h3>
        <span className="cr-monitor-summary">
          {riskLabel(risk)} · {baselineLabel(summary?.behavioral_baseline_status)} · Deepfake model {deepfakeModelAvailability(deepfake).toLowerCase()}
        </span>
      </summary>
      <dl>
        <dt>LiveKit participant identity</dt>
        <dd>{identity}</dd>
        <dt>Verification result</dt>
        <dd>
          {summary?.verification_result
            ? `${summary.verification_result.status} (${summary.verification_result.reason})`
            : "UNAVAILABLE"}
        </dd>
        <VerificationDebug debug={summary?.verification_debug} />
        <dt>Video-track status</dt>
        <dd>{summary?.video_track_status || "UNAVAILABLE"}</dd>
        <dt>Monitoring</dt>
        <dd>{monitoringState(summary, fresh)}</dd>
        <dt>Identity verification</dt>
        <dd>{summary?.identity_verification_status || member.identity_verification_status || "UNAVAILABLE"}</dd>
        <dt>Gaze verification</dt>
        <dd>{summary?.gaze_verification_status || member.gaze_verification_status || "UNAVAILABLE"}</dd>
        <dt>Behavioral baseline</dt>
        <dd>{baselineLabel(summary?.behavioral_baseline_status)}</dd>
        <dt>Live EAR</dt>
        <dd>{formatValue(features.ear)}</dd>
        <dt>Blink frequency (per minute)</dt>
        <dd>{formatBlinkFrequency(features.blink_frequency_per_minute)}</dd>
        <dt>Live MAR</dt>
        <dd>{formatValue(features.mar)}</dd>
        <dt>Head pose</dt>
        <dd>{formatHeadPose(features.head_pose)}</dd>
        <dt>Gaze</dt>
        <dd>{gazeLabel(features.gaze)}</dd>
        <dt>Behavioral deviation</dt>
        <dd>{formatValue(summary?.behavioral_deviation)}</dd>
        <dt>Signal quality</dt>
        <dd>
          {quality?.status === "good"
            ? "Good"
            : quality?.status === "unavailable"
              ? "UNAVAILABLE"
              : "Insufficient data"}
        </dd>
        <dt>Signal quality reasons</dt>
        <dd>{formatReasons(quality?.reasons)}</dd>
        <dt>Behavioral risk</dt>
        <dd>{riskLabel(risk)}</dd>
        <dt>Deviation reason codes</dt>
        <dd>{formatReasons(risk?.reason_codes)}</dd>
        <dt>Visual deepfake detection</dt>
        <dd>{deepfakeStatus}</dd>
        <dt>GenConViT model availability</dt>
        <dd>{deepfakeModelAvailability(deepfake)}</dd>
        <dt>Valid model observations</dt>
        <dd>
          {typeof deepfake?.valid_observations === "number"
            ? `${deepfake.valid_observations} / ${deepfake.minimum_observations || 3}`
            : "0 / 3"}
        </dd>
        <dt>Last model observation</dt>
        <dd>
          {deepfakeTimestamp || "UNAVAILABLE"} ({deepfakeFresh ? "FRESH" : "STALE / UNAVAILABLE"})
        </dd>
        <dt>Inference queue</dt>
        <dd>
          {deepfake?.queue_saturated ? "SATURATED" : "Available"}; dropped{" "}
          {typeof deepfake?.dropped_observations === "number"
            ? deepfake.dropped_observations
            : 0}
          , invalid{" "}
          {typeof deepfake?.invalid_observations === "number"
            ? deepfake.invalid_observations
            : 0}
        </dd>
        <dt>Last processed frame</dt>
        <dd>{timestamp || "UNAVAILABLE"} ({fresh ? "FRESH" : "STALE / UNAVAILABLE"})</dd>
      </dl>
    </details>
  );
}

export default function ParticipantMonitoringPanel({ members, monitoring, roomId, now }) {
  const [clock, setClock] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setClock(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const effectiveNow = now ?? clock;

  return (
    <section aria-label="Participant monitoring" className="cr-monitor-panel">
      <h2>Participant monitoring</h2>
      {members.map(member => {
        const candidate = monitoring[member.member_id];
        const summary = candidate
          && candidate.room_id === roomId
          && candidate.participant_identity === member.member_id
          ? candidate
          : null;
        return (
          <ParticipantCard
            key={member.member_id}
            member={member}
            summary={summary}
            now={effectiveNow}
          />
        );
      })}
    </section>
  );
}

