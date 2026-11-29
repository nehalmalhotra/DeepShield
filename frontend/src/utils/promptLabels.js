// Prompt-key -> human label, and the capture duration each prompt needs.
//
// Shared by the enrollment flow (VerificationPage) and the in-call challenge
// modal (CallRoomPage) so both describe the same backend prompt key with the
// same words and record it for the same number of seconds.

export const PROMPT_LABELS = {
  blink_smile: "Blink, then smile", blink_turn_left: "Blink, then turn your head", blink_turn_right: "Blink, then turn your head",
  blink_turn: "Blink and turn", blink_nod: "Blink and nod",
  smile_turn_left: "Smile, then turn your head", smile_turn_right: "Smile, then turn your head", smile_turn: "Smile, then turn your head", smile_nod: "Smile and nod",
  nod_turn_left: "Nod and turn your head", nod_turn_right: "Nod and turn your head", nod_turn: "Nod and turn your head",
  raise_eyebrows_left: "Raise eyebrows", raise_eyebrows_right: "Raise eyebrows",
  raise_eyebrows_smile: "Raise eyebrows and smile", raise_eyebrows_nod: "Raise eyebrows and nod", raise_eyebrows_blink: "Raise eyebrows and blink",
  open_mouth_blink: "Open mouth and blink", open_mouth_smile: "Open mouth and smile",
  open_mouth_turn_left: "Open your mouth, then turn your head", open_mouth_turn_right: "Open your mouth, then turn your head", open_mouth_turn: "Open your mouth, then turn your head", open_mouth_nod: "Open mouth and nod",
  nod_smile_together: "Nod and smile together", blink_smile_together: "Blink and smile together",
  raise_eyebrows_smile_together: "Raise eyebrows and smile together", nod_open_mouth_together: "Nod and open mouth together",
  blink_open_mouth_together: "Blink and open mouth together", raise_eyebrows_open_mouth_together: "Raise eyebrows and open mouth",
  blink_raise_eyebrows_together: "Blink and raise eyebrows together",
  smile_hold_2sec: "Smile and hold for 2 seconds", blink_hold_3sec: "Blink continuously for 3 seconds",
  move_closer: "Move closer to the camera", continuous_blink_5sec: "Continuously blink for 5 seconds", slow_smile: "Smile slowly",
  occlusion: "Briefly cover part of your face with your hand, then show it again.",
};

/** Human label for a raw prompt key, falling back to the de-underscored key. */
export function promptLabel(promptKey = "") {
  return PROMPT_LABELS[promptKey] || String(promptKey).replace(/_/g, " ");
}

/**
 * Seconds of video to record for a prompt. Accepts either a raw prompt key
 * or an enrollment prompt object carrying max_duration_ms.
 */
export function promptDuration(prompt = "") {
  if (typeof prompt === "object" && prompt?.max_duration_ms) {
    return Math.ceil(prompt.max_duration_ms / 1000);
  }
  const key = prompt;
  if (key.includes("2sec")) return 2;
  if (key.includes("3sec")) return 3;
  if (key.includes("5sec")) return 5;
  if (key.includes("hold")) return 3;
  return 5;
}
