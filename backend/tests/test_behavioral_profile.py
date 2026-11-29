import pytest

from validators.behavioralProfile import build_behavioral_profile


def _observation(
    timestamp,
    window_ms,
    frequency,
    blink_event=None,
):
    return {
        "timestamp_ms": timestamp,
        "monotonic_timestamp_ms": timestamp,
        "frame_quality_status": "valid",
        "quality": {"valid": True, "reasons": ()},
        "ear": 0.4,
        "mar": 0.2,
        "head_pose": {"yaw": 0.1, "pitch": -0.1, "roll_degrees": 2.0},
        "blink_event": blink_event,
        "blink_frequency_per_minute": frequency,
        "observation_window_ms": window_ms,
    }


def _attempt(prompt_id, observations, blink_count):
    return {
        "prompt_id": prompt_id,
        "closed": True,
        "observations": observations,
        "total_received_frames": len(observations),
        "valid_frames": len(observations),
        "invalid_frames": 0,
        "duplicate_frames": 0,
        "observation_duration_ms": 1200.0,
        "completed_blink_cycles": blink_count,
        "frame_quality_rejection_reasons": {},
    }


def test_profile_keeps_blink_rates_separate_by_prompt_window():
    blink = {
        "start_ms": 100.0,
        "end_ms": 200.0,
        "duration_ms": 100.0,
        "inter_blink_interval_ms": None,
    }
    session = {
        "prompts": ["blink_prompt", "still_prompt"],
        "prompt_results_by_index": [
            {"ok": True, "attempt_number": 1},
            {"ok": True, "attempt_number": 1},
        ],
        "behavioral_attempts": {
            (0, 1): _attempt(
                "blink_prompt",
                [
                    _observation(0.0, 0.0, None),
                    _observation(1200.0, 1200.0, 50.0, blink),
                ],
                blink_count=1,
            ),
            (1, 1): _attempt(
                "still_prompt",
                [
                    _observation(0.0, 0.0, None),
                    _observation(1200.0, 1200.0, 0.0),
                ],
                blink_count=0,
            ),
        },
    }

    profile = build_behavioral_profile(session, "session-1")

    rates = profile["features"]["blink"]["frequency_per_minute"]
    assert [(rate["prompt_index"], rate["per_minute"]) for rate in rates] == [
        (0, 50.0),
        (1, 0.0),
    ]
    assert profile["features"]["blink"]["completed_count"] == 1
    assert profile["features"]["eye"]["normalized_ear"]["count"] == 4
    assert profile["features"]["eye"]["normalized_ear"]["mean"] == pytest.approx(0.4)


def test_occlusion_frames_are_excluded_from_every_baseline_statistic():
    occluded = _observation(0.0, 0.0, 99.0)
    occluded["ear"] = 0.05  # a hand over the eyes: nothing like normal behavior
    session = {
        "prompts": ["still_prompt", "occlusion"],
        "prompt_results_by_index": [
            {"ok": True, "attempt_number": 1},
            {"ok": True, "attempt_number": 2},
        ],
        "behavioral_attempts": {
            (0, 1): _attempt(
                "still_prompt",
                [_observation(0.0, 0.0, None), _observation(1200.0, 1200.0, 0.0)],
                blink_count=0,
            ),
            (1, 2): _attempt("occlusion", [occluded] * 5, blink_count=3),
        },
    }

    profile = build_behavioral_profile(session, "session-1")
    current = profile["enrollment_sessions"][-1]

    assert profile["features"]["eye"]["normalized_ear"]["count"] == 2
    assert profile["features"]["eye"]["normalized_ear"]["mean"] == pytest.approx(0.4)
    assert profile["features"]["blink"]["completed_count"] == 0
    assert [p["prompt_id"] for p in current["prompt_summaries"]] == ["still_prompt"]
    assert current["quality"]["valid_frames"] == 2
    assert current["total_observations"] == 2
    assert current["baseline_excluded_prompts"] == [
        {"prompt_index": 1, "prompt_id": "occlusion", "successful_attempt_number": 2},
    ]


def test_occlusion_step_must_still_have_passed():
    session = {
        "prompts": ["still_prompt", "occlusion"],
        "prompt_results_by_index": [
            {"ok": True, "attempt_number": 1},
            {"ok": False, "attempt_number": 1},
        ],
        "behavioral_attempts": {
            (0, 1): _attempt("still_prompt", [_observation(0.0, 0.0, None)], 0),
        },
    }
    with pytest.raises(ValueError, match="behavioral_enrollment_not_successful"):
        build_behavioral_profile(session, "session-1")


def test_profile_requires_a_completed_successful_attempt_for_each_prompt():
    session = {
        "prompts": ["prompt"],
        "prompt_results_by_index": [{"ok": True, "attempt_number": 1}],
        "behavioral_attempts": {},
    }

    with pytest.raises(ValueError, match="behavioral_success_attempt_incomplete"):
        build_behavioral_profile(session, "session-1")


def _history_session(session_id, ear=0.4, duration=1200.0, invalid=0, duplicate=0, received=10):
    return {
        "session_id": session_id,
        "total_observations": received - invalid - duplicate,
        "features": {
            "eye": {"normalized_ear": {"mean": ear, "standard_deviation": 0.02, "count": received}},
            "mouth": {"mar": {"mean": 0.2, "standard_deviation": 0.01, "count": received}},
            "blink": {
                "duration_ms": {"mean": duration, "standard_deviation": 20.0, "count": 2},
                "inter_blink_interval_ms": {"mean": 1000.0, "standard_deviation": 50.0, "count": 2},
                "frequency_per_minute": [{"per_minute": 12.0, "observation_window_ms": 1200.0}],
            },
            "head_movement": {
                "yaw_proxy": {"mean": 0.1, "standard_deviation": 0.01, "count": received},
                "pitch_proxy": {"mean": -0.1, "standard_deviation": 0.01, "count": received},
                "roll_degrees": {"mean": 2.0, "standard_deviation": 0.2, "count": received},
            },
        },
        "quality": {
            "total_received_frames": received,
            "valid_frames": received - invalid - duplicate,
            "invalid_frames": invalid,
            "duplicate_frames": duplicate,
            "observation_duration_ms": 1200.0,
        },
    }


def test_one_session_remains_provisional():
    profile = {
        "enrollment_sessions": [_history_session("session-1")],
    }
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "provisional"
    assert baseline["eligible_session_count"] == 1
    assert "requires_3_eligible_sessions" in baseline["establishment_reasons"]


def test_three_valid_sessions_establish_baseline():
    profile = {
        "enrollment_sessions": [
            _history_session("session-1", ear=0.40),
            _history_session("session-2", ear=0.41),
            _history_session("session-3", ear=0.42),
        ],
    }
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "established"
    assert baseline["eligible_session_count"] == 3
    assert baseline["features"]["eye"]["normalized_ear"]["count"] == 3
    assert baseline["established_at"] is not None


def test_duplicate_low_quality_and_missing_feature_sessions_are_excluded():
    profile = {
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-1"),
            _history_session("session-low-quality", invalid=8),
            {
                "session_id": "session-missing",
                "total_observations": 0,
                "features": {},
                "quality": {
                    "total_received_frames": 1,
                    "valid_frames": 0,
                    "invalid_frames": 1,
                    "duplicate_frames": 0,
                    "observation_duration_ms": 100.0,
                },
            },
        ],
    }
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["eligible_session_count"] == 1
    assert baseline["exclusion_counts"]["duplicate_session"] == 1
    assert baseline["exclusion_counts"]["invalid_frame_ratio_too_high"] == 2
    assert baseline["exclusion_counts"]["insufficient_observation_duration"] == 1


def test_one_inconsistent_feature_is_excluded_but_no_longer_blocks_establishment():
    profile = {
        "enrollment_sessions": [
            _history_session("session-1", ear=0.40),
            _history_session("session-2", ear=0.41),
            _history_session("session-3", ear=1.50),
        ],
    }
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "established"
    assert "normalized_ear" not in baseline["features"].get("eye", {})
    assert baseline["consistency"]["eye.normalized_ear"]["consistent"] is False
    reasons = baseline["establishment_reasons"]
    assert any(reason.startswith("inconsistent_eye_normalized_ear") for reason in reasons)
    assert "established_on_consistent_feature_coverage_4_of_5" in reasons
    assert "inconsistent_features_excluded_from_baseline" in reasons
    assert baseline["consistent_feature_coverage"] == pytest.approx(0.8)


def test_too_few_consistent_features_for_the_live_gate_stay_provisional():
    profile = {
        "enrollment_sessions": [
            _history_session("session-1", ear=0.40),
            _history_session("session-2", ear=0.41),
            _history_session("session-3", ear=1.50),
        ],
    }
    # Make MAR and pitch inconsistent too: 2 of 5 consistent < 0.60 coverage.
    for index, session in enumerate(profile["enrollment_sessions"]):
        session["features"]["mouth"]["mar"]["mean"] = [0.2, 0.2, 0.9][index]
        session["features"]["head_movement"]["pitch_proxy"]["mean"] = [-0.5, 0.0, 0.5][index]
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "provisional"
    assert baseline["consistent_features"] == [
        "head_movement.roll_degrees",
        "head_movement.yaw_proxy",
    ]
    assert (
        "insufficient_consistent_feature_coverage_2_of_5"
        in baseline["establishment_reasons"]
    )


def test_blink_features_take_no_part_in_establishment():
    profile = {
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    # Wildly inconsistent blink statistics must not matter at all.
    for index, session in enumerate(profile["enrollment_sessions"]):
        session["features"]["blink"]["duration_ms"]["mean"] = [50.0, 400.0, 900.0][index]
        for window in session["features"]["blink"]["frequency_per_minute"]:
            window["per_minute"] = [0.0, 30.0, 90.0][index]
    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "established"
    assert not any(key.startswith("blink.") for key in baseline["consistency"])
    assert "blink" not in baseline["features"]
    assert not any("blink" in reason for reason in baseline["establishment_reasons"])
    assert baseline["criteria"]["live_feature_denominator"] == 5


def test_existing_established_baseline_is_preserved_when_new_session_is_bad():
    from validators.behavioralProfile import evaluate_behavioral_baseline

    previous_features = {
        "eye": {
            "normalized_ear": {"mean": 0.4, "standard_deviation": 0.02, "count": 3}
        }
    }
    profile = {
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
            _history_session("session-bad", ear=0.95),
        ],
        "baseline": {
            "status": "established",
            "established_at": "2026-01-01T00:00:00+00:00",
            "features": previous_features,
            "consistency": {},
        },
    }

    baseline = evaluate_behavioral_baseline(profile)

    assert baseline["status"] == "established"
    assert baseline["features"]["eye"]["normalized_ear"]["mean"] == pytest.approx(0.4)


def test_reenrollment_preserves_history_and_existing_established_baseline():
    previous_profile = {
        "version": 1,
        "status": "established",
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-02T00:00:00+00:00",
        "sessions_count": 3,
        "total_observations": 30,
        "features": {},
        "quality": {},
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
        "baseline": {
            "version": 1,
            "status": "established",
            "established_at": "2026-01-02T00:00:00+00:00",
            "features": {
                "eye": {
                    "normalized_ear": {
                        "mean": 0.4,
                        "standard_deviation": 0.01,
                        "count": 3,
                    }
                }
            },
            "consistency": {},
        },
    }
    session = {
        "prompts": ["blink_prompt"],
        "prompt_results_by_index": [{"ok": True, "attempt_number": 1}],
        "behavioral_attempts": {
            (0, 1): _attempt(
                "blink_prompt",
                [_observation(0.0, 0.0, None)],
                blink_count=0,
            )
        },
    }

    profile = build_behavioral_profile(
        session,
        "session-4",
        previous_profile=previous_profile,
    )

    assert profile["sessions_count"] == 4
    assert [item["session_id"] for item in profile["enrollment_sessions"]] == [
        "session-1",
        "session-2",
        "session-3",
        "session-4",
    ]


def test_one_sample_feature_is_excluded_from_baseline():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    for session in profile["enrollment_sessions"]:
        session["features"]["mouth"]["mar"]["count"] = 1

    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert "mar" not in baseline["features"].get("mouth", {})
    assert any(
        "mouth_mar" in reason
        for reason in baseline["establishment_reasons"]
    )


def test_feature_specific_minimum_sessions_are_independent():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }

    import validators.behavioralProfile as behavioral_profile
    from validators.behavioralProfile import evaluate_behavioral_baseline

    key = ("head_movement", "roll_degrees")
    original = behavioral_profile.BEHAVIORAL_FEATURE_MIN_SESSIONS[key]
    behavioral_profile.BEHAVIORAL_FEATURE_MIN_SESSIONS[key] = 4
    try:
        baseline = evaluate_behavioral_baseline(profile)
    finally:
        behavioral_profile.BEHAVIORAL_FEATURE_MIN_SESSIONS[key] = original

    assert "roll_degrees" not in baseline["features"].get("head_movement", {})
    assert "yaw_proxy" in baseline["features"]["head_movement"]
    assert any(
        "head_movement_roll_degrees" in reason
        for reason in baseline["establishment_reasons"]
    )


def test_signed_yaw_pitch_use_standard_deviation_not_cv():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    for index, session in enumerate(profile["enrollment_sessions"]):
        session["features"]["head_movement"]["yaw_proxy"]["mean"] = (
            [-0.1, 0.0, 0.1][index]
        )
        session["features"]["head_movement"]["pitch_proxy"]["mean"] = (
            [-0.01, 0.0, 0.01][index]
        )

    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    yaw = baseline["consistency"]["head_movement.yaw_proxy"]
    pitch = baseline["consistency"]["head_movement.pitch_proxy"]
    assert yaw["method"] == "cross_session_population_standard_deviation"
    assert pitch["method"] == "cross_session_population_standard_deviation"
    assert yaw["coefficient_of_variation"] if "coefficient_of_variation" in yaw else True


def test_near_zero_and_negative_means_are_safe():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    for index, session in enumerate(profile["enrollment_sessions"]):
        session["features"]["head_movement"]["yaw_proxy"]["mean"] = (
            [0.0, 0.0000000001, -0.0000000001][index]
        )

    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    yaw = baseline["consistency"]["head_movement.yaw_proxy"]
    assert yaw["consistent"] is True
    assert yaw["method"] == "cross_session_population_standard_deviation"


def test_roll_uses_circular_statistics():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    for index, session in enumerate(profile["enrollment_sessions"]):
        session["features"]["head_movement"]["roll_degrees"]["mean"] = (
            [358.0, 359.0, 1.0][index]
        )

    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    roll = baseline["consistency"]["head_movement.roll_degrees"]
    assert roll["method"] == "circular_standard_deviation"
    assert roll["consistent"] is True


def test_missing_features_do_not_affect_other_features():
    profile = {
        "status": "provisional",
        "enrollment_sessions": [
            _history_session("session-1"),
            _history_session("session-2"),
            _history_session("session-3"),
        ],
    }
    for session in profile["enrollment_sessions"]:
        session["features"]["mouth"] = {}

    from validators.behavioralProfile import evaluate_behavioral_baseline

    baseline = evaluate_behavioral_baseline(profile)

    assert "mouth" not in baseline["features"]
    assert baseline["eligible_session_count"] == 3


def test_profile_and_nested_baseline_status_mismatch_is_rejected():
    profile = {
        "status": "established",
        "baseline": {"status": "provisional"},
        "enrollment_sessions": [],
    }
    from validators.behavioralProfile import evaluate_behavioral_baseline

    with pytest.raises(ValueError, match="behavioral_profile_status_mismatch"):
        evaluate_behavioral_baseline(profile)
