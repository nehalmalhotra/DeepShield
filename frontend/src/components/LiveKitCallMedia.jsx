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
import { ConnectionState, Track } from "livekit-client";
import { callHeaders } from "../utils/callApi";
import { callParticipants } from "../utils/livekitParticipants";
import { verificationLabel, verificationStatus } from "../utils/verificationStatus";

// Exactly one user-facing status per remote participant.
function VerificationBadge({ identity, member, summary }) {
  return (
    <div
      className="cr-verification"
      role="status"
      data-status={verificationStatus(summary, member)}
      data-testid={`verification-${identity}`}
    >
      {verificationLabel(summary, member)}
    </div>
  );
}

function MediaRoom({ members, monitoring, onError, onRoomReady, onMonitorVideoElement }) {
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

  return (
    <>
      <div className="cr-media-status" role="status">{connectionLabel}</div>
      <div className="cr-media-grid">
        {participants.map((participant) => {
          const trackRef = cameraTracks.find(
            (track) => track.participant.identity === participant.identity,
          );
          const name = memberNames.get(participant.identity) || participant.name || "Participant";

          return (
            <div
              className={`cr-media-tile ${participant.isLocal ? "local" : ""}`}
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
                  <span>{name}</span>
                  <small>Camera off</small>
                </div>
              )}
              <div className="cr-media-label">
                {name}{participant.isLocal ? " (you)" : ""}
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

      <video
        ref={monitorVideoRef}
        className="cr-monitor-video"
        playsInline
        muted
        autoPlay
        aria-hidden="true"
      />

      <RoomAudioRenderer />
      <StartAudio className="cp-btn-ghost cr-audio-start" label="Enable remote audio" />

      <div className="cr-media-controls">
        <button
          className="cp-btn-ghost"
          type="button"
          disabled={!connected}
          onClick={() => handleToggle(
            () => localParticipant.setMicrophoneEnabled(!isMicrophoneEnabled),
          )}
        >
          {isMicrophoneEnabled ? "Mute microphone" : "Unmute microphone"}
        </button>
        <button
          className="cp-btn-ghost"
          type="button"
          disabled={!connected}
          onClick={() => handleToggle(
            () => localParticipant.setCameraEnabled(!isCameraEnabled),
          )}
        >
          {isCameraEnabled ? "Turn camera off" : "Turn camera on"}
        </button>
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
    return <div className="cr-media-error" role="alert">Secure media could not connect. Check the room configuration and try again.</div>;
  }
  if (!result?.credentials) {
    return <div className="cr-media-loading" role="status">Connecting to secure media…</div>;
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
      options={{ adaptiveStream: true, dynacast: true }}
    >
      <MediaRoom
        members={members}
        monitoring={monitoring}
        onError={onError}
        onRoomReady={onRoomReady}
        onMonitorVideoElement={onMonitorVideoElement}
      />
    </LiveKitRoom>
  );
}
