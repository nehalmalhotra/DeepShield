import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  LiveKitRoom,
  RoomAudioRenderer,
  StartAudio,
  VideoTrack,
  useConnectionState,
  useLocalParticipant,
  useParticipants,
  useRoomContext,
  useTracks,
} from "@livekit/components-react";
import { ConnectionState, Track, VideoPresets } from "livekit-client";
import { callHeaders } from "../utils/callApi";
import { callParticipants } from "../utils/livekitParticipants";
import { trustBadge } from "../utils/verificationStatus";
import { CameraIcon, CameraOffIcon, MicIcon, MicOffIcon } from "./icons";
import { initials } from "../utils/callDisplay";

// Camera publishing. The server's monitor analyses this video for the
// deepfake and identity checks, so it needs a sharp face: capture 720p, send
// the top layer at up to 2.5 Mbps, and under bandwidth pressure drop frame
// rate before resolution ("maintain-resolution").
// - dynacast off: the publisher keeps encoding every layer, so the SFU can
//   never pause the 720p layer because no viewer asked for it.
// - adaptiveStream off: a viewer's small tile no longer requests a small
//   layer (on a two-laptop call that dragged the forwarded layer down to
//   320x180 and the monitor's face below GenConViT's minimum).
// - the lowest simulcast layer is 360p, so even a forced downgrade keeps a
//   usable face.
const ROOM_OPTIONS = {
  adaptiveStream: false,
  dynacast: false,
  videoCaptureDefaults: { resolution: VideoPresets.h720.resolution },
  publishDefaults: {
    simulcast: true,
    videoEncoding: { maxBitrate: 2_500_000, maxFramerate: 30 },
    videoSimulcastLayers: [VideoPresets.h360],
    degradationPreference: "maintain-resolution",
  },
};

// Columns x rows for n tiles: 1, 2 side by side, 2x2, then 3 and 4 across.
function gridShape(count) {
  if (count <= 1) return [1, 1];
  if (count === 2) return [2, 1];
  if (count <= 4) return [2, 2];
  if (count <= 6) return [3, 2];
  if (count <= 9) return [3, 3];
  return [4, Math.ceil(count / 4)];
}

// Exactly one user-facing badge per remote participant: the same badge,
// colour and label as the Trust Dashboard (utils/verificationStatus.js).
function VerificationBadge({ identity, member, summary }) {
  const badge = trustBadge(summary, member);
  return (
    <div
      className={`cr-verification pill ${badge.pill}`}
      role="status"
      data-status={badge.key}
      data-testid={`verification-${identity}`}
    >
      {badge.label}
    </div>
  );
}

function MediaRoom({ members, monitoring, onError, onRoomReady, onMonitorVideoElement, toolbarExtras }) {
  const room = useRoomContext();
  const connectionState = useConnectionState();
  const participants = callParticipants(useParticipants());
  const cameraTracks = useTracks([Track.Source.Camera], { onlySubscribed: true });
  const {
    cameraTrack,
    isCameraEnabled,
    isMicrophoneEnabled,
    localParticipant,
  } = useLocalParticipant();
  const monitorVideoRef = useRef(null);
  const memberNames = useMemo(
    () => new Map(members.map((member) => [member.member_id, member.name])),
    [members],
  );
  const membersById = useMemo(
    () => new Map(members.map((member) => [member.member_id, member])),
    [members],
  );
  const connected = connectionState === ConnectionState.Connected;
  const connectionLabel = {
    [ConnectionState.Connected]: "Connected",
    [ConnectionState.Connecting]: "Connecting",
    [ConnectionState.Reconnecting]: "Reconnecting",
    [ConnectionState.Disconnected]: "Disconnected",
  }[connectionState] || "Connecting";

  useEffect(() => {
    onRoomReady(room);
    return () => onRoomReady(null);
  }, [onRoomReady, room]);

  const localVideoTrack = isCameraEnabled ? cameraTrack?.track : undefined;
  useEffect(() => {
    const video = monitorVideoRef.current;
    if (!video || !localVideoTrack) {
      onMonitorVideoElement(null);
      return undefined;
    }

    localVideoTrack.attach(video);
    onMonitorVideoElement(video);
    return () => {
      localVideoTrack.detach(video);
      onMonitorVideoElement(null);
    };
  }, [localVideoTrack, onMonitorVideoElement]);

  const handleToggle = useCallback(async (toggle) => {
    try {
      await toggle();
    } catch (error) {
      onError(error);
    }
  }, [onError]);

  const [cols, rows] = gridShape(participants.length);

  return (
    <>
      <div className="cr-media-stage">
        <div
          className="cr-media-grid"
          data-count={participants.length}
          style={{ "--cols": cols, "--rows": rows }}
        >
          {participants.map((participant) => {
            const trackRef = cameraTracks.find(
              (track) => track.participant.identity === participant.identity,
            );
            const name = memberNames.get(participant.identity) || participant.name || "Participant";
            const micOff = participant.isLocal
              ? !isMicrophoneEnabled
              : participant.isMicrophoneEnabled === false;

            return (
              <div
                className={`cr-media-tile ${participant.isLocal ? "local" : ""} ${participant.isSpeaking ? "speaking" : ""}`}
                key={participant.identity}
                data-participant-id={participant.identity}
              >
                {trackRef ? (
                  <VideoTrack
                    trackRef={trackRef}
                    muted={participant.isLocal}
                    playsInline
                  />
                ) : (
                  <div className="cr-media-placeholder">
                    <span className="cr-avatar" aria-hidden="true">{initials(name)}</span>
                    <small>Camera off</small>
                  </div>
                )}
                <div className="cr-media-chip">
                  {micOff && (
                    <span className="cr-chip-muted" role="img" aria-label="Microphone muted" title="Microphone muted">
                      <MicOffIcon size={14} />
                    </span>
                  )}
                  <span className="cr-media-label">
                    {name}{participant.isLocal ? " (you)" : ""}
                  </span>
                </div>
                {!participant.isLocal && (
                  <VerificationBadge
                    identity={participant.identity}
                    member={membersById.get(participant.identity)}
                    summary={monitoring?.[participant.identity]}
                  />
                )}
              </div>
            );
          })}
        </div>
      </div>

      <video
        ref={monitorVideoRef}
        className="cr-monitor-video"
        playsInline
        muted
        autoPlay
        aria-hidden="true"
      />

      <RoomAudioRenderer />
      <StartAudio className="btn btn-primary cr-audio-start" label="Enable remote audio" />

      <div className="cr-media-controls" role="toolbar" aria-label="Call controls">
        <div className="cr-media-status" role="status" data-state={connectionState}>{connectionLabel}</div>
        <button
          className={`btn-icon ${isMicrophoneEnabled ? "" : "is-off"}`}
          type="button"
          disabled={!connected}
          aria-label={isMicrophoneEnabled ? "Mute microphone" : "Unmute microphone"}
          data-tip={isMicrophoneEnabled ? "Mute microphone" : "Unmute microphone"}
          onClick={() => handleToggle(
            () => localParticipant.setMicrophoneEnabled(!isMicrophoneEnabled),
          )}
        >
          {isMicrophoneEnabled ? <MicIcon /> : <MicOffIcon />}
        </button>
        <button
          className={`btn-icon ${isCameraEnabled ? "" : "is-off"}`}
          type="button"
          disabled={!connected}
          aria-label={isCameraEnabled ? "Turn camera off" : "Turn camera on"}
          data-tip={isCameraEnabled ? "Turn camera off" : "Turn camera on"}
          onClick={() => handleToggle(
            () => localParticipant.setCameraEnabled(!isCameraEnabled),
          )}
        >
          {isCameraEnabled ? <CameraIcon /> : <CameraOffIcon />}
        </button>
        {toolbarExtras}
      </div>
    </>
  );
}

export default function LiveKitCallMedia({
  roomId,
  members,
  monitoring,
  onError,
  onRoomReady,
  onMonitorVideoElement,
  // Optional extra buttons for the control bar (presentation only).
  toolbarExtras = null,
}) {
  const [requestResult, setRequestResult] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    fetch(`/call/rooms/${encodeURIComponent(roomId)}/livekit-token`, {
      method: "POST",
      headers: callHeaders(),
      signal: controller.signal,
    })
      .then(async (response) => {
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          const error = new Error(data.detail || "Could not authorize secure media.");
          error.status = response.status;
          throw error;
        }
        if (typeof data.server_url !== "string" || typeof data.token !== "string") {
          throw new Error("The secure media service returned an invalid response.");
        }
        return data;
      })
      .then((data) => {
        if (active) setRequestResult({ roomId, credentials: data });
      })
      .catch((error) => {
        if (!active || error.name === "AbortError") return;
        setRequestResult({ roomId, error: true });
        onError(error);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [roomId, onError]);

  const result = requestResult?.roomId === roomId ? requestResult : null;
  if (result?.error) {
    return (
      <div className="cr-media-error" role="alert">
        Secure media could not connect. Check the room configuration and try again.
      </div>
    );
  }
  if (!result?.credentials) {
    return (
      <div className="cr-media-loading" role="status">
        <span className="spinner" aria-hidden="true" />
        Connecting to secure media…
      </div>
    );
  }
  const { credentials } = result;

  return (
    <LiveKitRoom
      serverUrl={credentials.server_url}
      token={credentials.token}
      connect
      audio
      video
      onError={onError}
      onMediaDeviceFailure={() => onError(new Error("Camera or microphone permission was denied."))}
      options={ROOM_OPTIONS}
    >
      <MediaRoom
        members={members}
        monitoring={monitoring}
        onError={onError}
        onRoomReady={onRoomReady}
        onMonitorVideoElement={onMonitorVideoElement}
        toolbarExtras={toolbarExtras}
      />
    </LiveKitRoom>
  );
}
