import { describe, expect, it } from "vitest";

import { PROMPT_LABELS } from "./promptLabels";
import { ACTION_TIPS } from "./promptInstructions";

describe("user-facing prompt labels", () => {
  it("uses direction-neutral wording for directional action variants", () => {
    const directionalPrompts = [
      "blink_turn_left",
      "blink_turn_right",
      "smile_turn_left",
      "smile_turn_right",
      "nod_turn_left",
      "nod_turn_right",
      "raise_eyebrows_left",
      "raise_eyebrows_right",
      "open_mouth_turn_left",
      "open_mouth_turn_right",
    ];

    for (const prompt of directionalPrompts) {
      expect(PROMPT_LABELS[prompt].toLowerCase()).not.toMatch(/\b(left|right)\b/);
    }
  });

  it("uses the same generic instruction for either head-turn direction", () => {
    expect(ACTION_TIPS.turn_left).toBe(ACTION_TIPS.turn_right);
    expect(ACTION_TIPS.turn_left.toLowerCase()).not.toMatch(/\b(left|right)\b/);
  });
});
