export const ACTION_TIPS = {
  smile: "Smile wide, showing your teeth",
  blink: "Blink normally, once",
  turn_left: "Turn your head clearly to YOUR left and hold briefly",
  turn_right: "Turn your head clearly to YOUR right and hold briefly",
  nod: "Nod your head downward, clearly",
  raise_eyebrows: "Raise your eyebrows high, like you're surprised",
  open_mouth: "Open your mouth wide",
};

// Known multi-word action names, ordered longest-first for greedy matching
const KNOWN_ACTIONS = [
  "raise_eyebrows",
  "open_mouth",
  "turn_left",
  "turn_right",
  "smile",
  "blink",
  "nod",
];

// Time-based prompts have custom instructional text
const TIME_BASED_TEXTS = {
  smile_hold_2sec: "Smile with teeth and HOLD it for 2 full seconds.",
  blink_hold_3sec: "Close your eyes and KEEP them closed for 3 seconds.",
  move_closer: "Slowly lean in closer to the camera.",
  continuous_blink_5sec: "Blink repeatedly (4-5 times) over 5 seconds.",
  slow_smile: "Very slowly build up to a big smile with teeth.",
};

/**
 * Parse two action names from a prompt key using longest-match-first.
 * Returns [actionA, actionB] or null if fewer than 2 found.
 */
function parseActions(key) {
  let remaining = key;
  const found = [];

  for (let pass = 0; pass < 2; pass++) {
    for (const action of KNOWN_ACTIONS) {
      const idx = remaining.indexOf(action);
      if (idx !== -1) {
        found.push(action);
        // Remove matched portion and surrounding underscores
        remaining =
          remaining.slice(0, idx).replace(/_+$/, "") +
          remaining.slice(idx + action.length).replace(/^_+/, "");
        break;
      }
    }
  }

  return found.length >= 2 ? found : null;
}

/**
 * Returns { title, text } for a given prompt key.
 */
export function getInstruction(promptKey) {
  // Time-based custom texts
  if (TIME_BASED_TEXTS[promptKey]) {
    return {
      title: "Timed action",
      text: TIME_BASED_TEXTS[promptKey],
    };
  }

  // Simultaneous prompts (ending in "_together")
  if (promptKey.endsWith("_together")) {
    const withoutSuffix = promptKey.replace(/_together$/, "");
    const actions = parseActions(withoutSuffix);
    if (actions) {
      return {
        title: "Both at the same time",
        text: `${ACTION_TIPS[actions[0]]} AND ${ACTION_TIPS[actions[1]]} — do both together and hold.`,
      };
    }
  }

  // Sequential prompts (two actions in the key)
  const actions = parseActions(promptKey);
  if (actions) {
    return {
      title: "Two actions, one after the other",
      text: `First: ${ACTION_TIPS[actions[0]]}. Then: ${ACTION_TIPS[actions[1]]}.`,
    };
  }

  // Fallback
  return {
    title: "Action required",
    text: promptKey.replace(/_/g, " "),
  };
}
