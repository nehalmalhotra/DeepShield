// Identity prefix of the server-side monitoring bot
// (backend/livekit_monitoring.py MONITOR_IDENTITY_PREFIX). Its token is minted
// with hidden=true, so LiveKit should never list it; this filter is the
// client-side backstop in case a server ever issues it without that grant.
export const MONITOR_IDENTITY_PREFIX = "deepshield-monitor-";

export function isMonitorParticipant(participant) {
  return typeof participant?.identity === "string"
    && participant.identity.startsWith(MONITOR_IDENTITY_PREFIX);
}

export function callParticipants(participants) {
  return (participants || []).filter(participant => !isMonitorParticipant(participant));
}
