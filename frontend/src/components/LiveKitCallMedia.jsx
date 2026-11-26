import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PropTypes from "prop-types";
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
import "@livekit/components-styles";
import { callHeaders } from "../utils/callApi";
import { tileBadge } from "../utils/tileBadge";

/*
 * Two-way audio/video for the call room, over LiveKit (media only).
 *
 * Verification does not depend on this component: the monitor socket in
 * CallRoomPage keeps scoring and escalating whether or not media connects.
 * LiveKit participant identities are DeepShield member_ids (the backend's
 * /call/rooms/{id}/livekit-token sets them), so every tile is matched to its
 * member's state from room_snapshot / member_update and gets a badge.
 */

function TileBadge({ state, flag }) {
  const badge = tileBadge(state);
  return (
    <div className="cr-tile-badges">
      <div className={`cr-tile-badge ${badge.kind}`} data-testid="tile-badge">
        <span className={`cr-tile-dot ${badge.kind}`} />
        {badge.label}
      </div>
      {flag === "recheck_failed" && (
        <div className="cr-tile-flag" data-testid="tile-flag">Re-check failed</div>
      )}
    </div>
  );
}

TileBadge.propTypes = {
  state: PropTypes.string,
  flag: PropTypes.string,
};

function MediaRoom({
  members, ownState, onError, onRoomReady, onMonitorVideoElement, onRecheck, recheckPending,
}) {
  const room = useRoomContext();
  const connectionState = useConnectionState();
  const participants = useParticipants();
  const cameraTracks = useTracks([Track.Source.Camera], { onlySubscribed: true });
  const {
    cameraTrack,
    isCameraEnabled,
    isMicrophoneEnabled,
    localParticipant,
  } = useLocalParticipant();
  const monitorVideoRef = useRef(null);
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

  // The monitor socket's frames come from the same camera track LiveKit
  // publishes, attached to a hidden <video>.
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
          const member = membersById.get(participant.identity);
          const name = member?.name || participant.name || "Participant";
          const state = participant.isLocal ? ownState : member?.state;
          const canRecheck = !participant.isLocal && member
            && (member.state === "green" || member.state === "yellow");
          const pending = !!recheckPending[participant.identity];

          return (
            <div
              className={`cr-media-tile ${participant.isLocal ? "local" : ""}`}
              key={participant.identity}
              data-participant-id={participant.identity}
            >
              {trackRef ? (
                <VideoTrack trackRef={trackRef} muted={participant.isLocal} playsInline />
              ) : (
                <div className="cr-media-placeholder">
                  <span>{name}</span>
                  <small>Camera off</small>
                </div>
              )}
              <TileBadge state={state} flag={participant.isLocal ? null : member?.flag} />
              <div className="cr-media-label">
                {name}{participant.isLocal ? " (you)" : ""}
              </div>
              {!participant.isLocal && member && (
                <button
                  type="button"
                  className="cr-recheck"
                  disabled={!canRecheck || pending}
                  onClick={() => onRecheck(participant.identity)}
                  title="Ask DeepShield to check this person again now"
                >
                  {pending ? "Re-check sent" : "Re-check"}
                </button>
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
        {/* No camera-off button: the monitor frames come from this camera
            track, so turning it off would silently stop verification. */}
        {!isCameraEnabled && (
          <button
            className="cp-btn-ghost"
            type="button"
            disabled={!connected}
            onClick={() => handleToggle(() => localParticipant.setCameraEnabled(true))}
          >
            Turn camera on
          </button>
        )}
      </div>
    </>
  );
}

MediaRoom.propTypes = {
  members: PropTypes.arrayOf(PropTypes.object).isRequired,
  ownState: PropTypes.string,
  onError: PropTypes.func.isRequired,
  onRoomReady: PropTypes.func.isRequired,
  onMonitorVideoElement: PropTypes.func.isRequired,
  onRecheck: PropTypes.func.isRequired,
  recheckPending: PropTypes.object.isRequired,
};

export default function LiveKitCallMedia({
  roomId,
  members,
  ownState = null,
  onError,
  onRoomReady,
  onMonitorVideoElement,
  onRecheck,
  recheckPending = {},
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
          const error = new Error(data.detail || "Could not authorize media.");
          error.status = response.status;
          throw error;
        }
        if (typeof data.server_url !== "string" || typeof data.token !== "string") {
          throw new Error("The media service returned an invalid response.");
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
        Video could not connect. Verification keeps running from your camera.
      </div>
    );
  }
  if (!result?.credentials) {
    return <div className="cr-media-loading" role="status">Connecting video…</div>;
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
        ownState={ownState}
        onError={onError}
        onRoomReady={onRoomReady}
        onMonitorVideoElement={onMonitorVideoElement}
        onRecheck={onRecheck}
        recheckPending={recheckPending}
      />
    </LiveKitRoom>
  );
}

LiveKitCallMedia.propTypes = {
  roomId: PropTypes.string.isRequired,
  members: PropTypes.arrayOf(PropTypes.object).isRequired,
  ownState: PropTypes.string,
  onError: PropTypes.func.isRequired,
  onRoomReady: PropTypes.func.isRequired,
  onMonitorVideoElement: PropTypes.func.isRequired,
  onRecheck: PropTypes.func.isRequired,
  recheckPending: PropTypes.object,
};
