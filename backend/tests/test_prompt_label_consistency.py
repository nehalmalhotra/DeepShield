from validators import actionChecks, promptMapping
from validators.thresholds import THRESHOLDS

import sessions


def test_directional_prompt_labels_are_generic():
    prompts = (
        "blink_turn_left", "blink_turn_right",
        "raise_eyebrows_left", "raise_eyebrows_right",
        "nod_turn_left", "nod_turn_right",
        "open_mouth_turn_left", "open_mouth_turn_right",
    )
    for prompt in prompts:
        label = promptMapping.PROMPT_LABELS[
            sessions.make_unresolved(prompt)
        ].lower()
        assert "left" not in label
        assert "right" not in label


def test_directional_variants_share_detector_requirements(monkeypatch):
    assert promptMapping.PROMPT_STEPS["raise_eyebrows_left"] == (
        promptMapping.PROMPT_STEPS["raise_eyebrows_right"]
    )
    yaw_threshold = min(
        abs(THRESHOLDS["blink_turn_left"]["yaw"]),
        abs(THRESHOLDS["blink_turn_right"]["yaw"]),
    )

    monkeypatch.setattr(
        actionChecks, "getYaw", lambda _landmarks: yaw_threshold + 0.01,
    )
    assert actionChecks.checkActionCondition("turn_left", object()) is True

    monkeypatch.setattr(
        actionChecks, "getYaw", lambda _landmarks: -yaw_threshold - 0.01,
    )
    assert actionChecks.checkActionCondition("turn_right", object()) is True
