// Run with: npm test   (vitest)
import { assert, test } from "vitest";

import {
  START_MARGIN_MS, canStart, challengeTiming, positiveNumber, secondsLeft,
} from "./challengeFlow.js";

const DEFAULTS = { defaultTimeoutSec: 20, fallbackDurationSec: 5 };
const T0 = 1_000_000;

test("deadline runs from when the card appears, using remaining_seconds", () => {
  const timing = challengeTiming(
    { timeout_seconds: 20, remaining_seconds: 12, duration_seconds: 4 }, T0, DEFAULTS,
  );
  assert.strictEqual(timing.deadlineAt, T0 + 12_000);
  assert.strictEqual(timing.durationMs, 4_000);
});

test("falls back to timeout_seconds, then to the defaults", () => {
  assert.strictEqual(challengeTiming({ timeout_seconds: 17 }, T0, DEFAULTS).deadlineAt, T0 + 17_000);
  const bare = challengeTiming({}, T0, DEFAULTS);
  assert.strictEqual(bare.deadlineAt, T0 + 20_000);
  assert.strictEqual(bare.durationMs, 5_000);
});

test("not pressing Start still counts down to zero", () => {
  const timing = challengeTiming({ remaining_seconds: 20, duration_seconds: 5 }, T0, DEFAULTS);
  assert.strictEqual(secondsLeft(timing, T0), 20);
  assert.strictEqual(secondsLeft(timing, T0 + 10_500), 10);
  assert.strictEqual(secondsLeft(timing, T0 + 20_000), 0);
  assert.strictEqual(secondsLeft(timing, T0 + 99_000), 0);
});

test("Start is allowed only while recording + upload margin fits", () => {
  const timing = challengeTiming({ remaining_seconds: 20, duration_seconds: 5 }, T0, DEFAULTS);
  const lastStart = T0 + 20_000 - 5_000 - START_MARGIN_MS;
  assert.strictEqual(canStart(timing, T0), true);
  assert.strictEqual(canStart(timing, lastStart), true);
  assert.strictEqual(canStart(timing, lastStart + 1), false);
});

test("a resumed challenge with too little left cannot be started", () => {
  const timing = challengeTiming({ remaining_seconds: 3, duration_seconds: 5 }, T0, DEFAULTS);
  assert.strictEqual(canStart(timing, T0), false);
});

test("positiveNumber rejects junk", () => {
  assert.strictEqual(positiveNumber("4", 1), 4);
  for (const junk of [0, -1, "x", null, undefined, NaN, Infinity]) {
    assert.strictEqual(positiveNumber(junk, 7), 7);
  }
});
