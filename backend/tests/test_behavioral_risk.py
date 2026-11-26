import math

import pytest

from validators.behavioralRisk import assess_live_behaviour


def _summary(mean, std=0.02, count=3):
    return {"mean": mean, "standard_deviation": std, "count": count}


def _baseline():
    return {
        "version": 1,
        "status": "established",
        "baseline": {
            "version": 1,
            "status": "established",
            "established_at": "2026-01-01T00:00:00+00:00",
            "features": {
                "eye": {"normalized_ear": _summary(0.40, 0.02)},
                "mouth": {"mar": _summary(0.20, 0.01)},
                "blink": {
                    "duration_ms": _summary(100.0, 10.0),
                    "inter_blink_interval_ms": _summary(1000.0, 100.0),
                    "frequency_per_minute": [
                        {"per_minute": 12.0, "observation_window_ms": 1000.0},
                        {"per_minute": 12.5, "observation_window_ms": 1000.0},
                    ],
                },
                "head_movement": {
                    "yaw_proxy": _summary(0.0, 0.05),
                    "pitch_proxy": _summary(-0.1, 0.05),
                    "roll_degrees": _summary(2.0, 1.0),
                },
            },
            "consistency": {
                "eye.normalized_ear": {"consistent": True},
                "mouth.mar": {"consistent": True},
                "blink.duration_ms": {"consistent": True},
                "blink.inter_blink_interval_ms": {"consistent": True},
                "head_movement.yaw_proxy": {"consistent": True},
                "head_movement.pitch_proxy": {"consistent": True},
                "head_movement.roll_degrees": {"consistent": True},
            },
        },
    }


def _live():
    return {
        "ear": [0.40, 0.41, 0.40, 0.39, 0.40],
        "mar": [0.20, 0.20, 0.21, 0.19, 0.20],
        "yaw": [0.0, 0.01, -0.01, 0.0, 0.01],
        "pitch": [-0.1, -0.09, -0.11, -0.10, -0.10],
        "roll": [2.0, 3.0, 1.0, 2.0, 1.0],
        "blink": {
            "completed_blink_count": 4,
            "duration_ms": [100.0, 102.0, 98.0, 100.0],
            "inter_blink_interval_ms": [1000.0, 990.0, 1010.0, 1000.0],
            "frequency_per_minute": [12.0, 12.5, 12.0, 12.5],
        },
    }


def _quality():
    return {
        "total_received_frames": 20,
        "valid_frames": 18,
        "invalid_frames": 1,
        "duplicate_frames": 1,
        "observation_duration_ms": 5000.0,
        "completed_blink_cycles": 4,
    }


def test_valid_established_baseline_returns_low_risk():
    result = assess_live_behaviour(_baseline(), _live(), _quality())

    assert result["status"] == "low_risk"
    assert result["risk"] is not None
    assert result["coverage"] == pytest.approx(1.0)
    assert len(result["usable_features"]) == 8


@pytest.mark.parametrize(
    "baseline",
    [
        None,
        {},
        {"version": 1, "status": "provisional", "baseline": {"status": "provisional"}},
        {"version": 2, "status": "established", "baseline": {"status": "established"}},
    ],
)
def test_missing_provisional_and_malformed_baselines_are_insufficient(baseline):
    result = assess_live_behaviour(baseline, _live(), _quality())

    assert result["status"] == "insufficient"
    assert result["risk"] is None


def test_profile_and_nested_status_mismatch_is_malformed():
    baseline = _baseline()
    baseline["status"] = "provisional"
    result = assess_live_behaviour(baseline, _live(), _quality())

    assert result["status"] == "insufficient"
    assert "profile_baseline_status_mismatch" in result["reason_codes"]


def test_positive_feature_deviation():
    baseline = _baseline()
    live = _live()
    live["ear"] = [0.80, 0.82, 0.79, 0.81, 0.80]

    result = assess_live_behaviour(baseline, live, _quality())

    assert result["feature_details"]["eye.normalized_ear"]["usable"] is True
    assert result["feature_details"]["eye.normalized_ear"]["deviation"] >= 0.65


def test_signed_yaw_pitch_deviation():
    baseline = _baseline()
    live = _live()
    live["yaw"] = [0.5, 0.5, 0.5, 0.5, 0.5]

    result = assess_live_behaviour(baseline, live, _quality())
    detail = result["feature_details"]["head_movement.yaw_proxy"]

    assert detail["method"] == "signed_population_difference"
    assert detail["z_score"] == pytest.approx(10.0)
    assert detail["deviation"] == pytest.approx(1.0)


def test_circular_roll_comparison_wraparound():
    baseline = _baseline()
    live = _live()
    live["roll"] = [358.0, 359.0, 358.0, 359.0, 358.0]

    result = assess_live_behaviour(baseline, live, _quality())
    detail = result["feature_details"]["head_movement.roll_degrees"]

    assert detail["method"] == "circular_angular_distance"
    assert detail["angular_distance_degrees"] == pytest.approx(3.2, abs=0.5)


def test_insufficient_blink_events_is_missing():
    live = _live()
    live["blink"]["completed_blink_count"] = 1

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert "blink.duration_ms" in result["missing_features"]
    assert "blink.inter_blink_interval_ms" in result["missing_features"]


def test_insufficient_frequency_windows_is_missing():
    live = _live()
    live["blink"]["frequency_per_minute"] = [12.0]

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert "blink.frequency_per_minute" in result["missing_features"]


def test_missing_features_are_reported_without_raising():
    live = _live()
    live.pop("ear")
    live["blink"] = {}

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert "eye.normalized_ear" in result["missing_features"]
    assert "blink.duration_ms" in result["missing_features"]


@pytest.mark.parametrize(
    "quality",
    [
        {"total_received_frames": 20, "valid_frames": 2, "invalid_frames": 18,
         "duplicate_frames": 0, "observation_duration_ms": 5000},
        {"total_received_frames": 20, "valid_frames": 18, "invalid_frames": 1,
         "duplicate_frames": 1, "observation_duration_ms": 100},
        {"total_received_frames": 20, "valid_frames": 18, "invalid_frames": 10,
         "duplicate_frames": 5, "observation_duration_ms": 5000},
    ],
)
def test_poor_quality_returns_insufficient(quality):
    result = assess_live_behaviour(_baseline(), _live(), quality)

    assert result["status"] == "insufficient"
    assert result["risk"] is None


def test_one_unusual_feature_does_not_elevate_risk():
    live = _live()
    live["ear"] = [0.80, 0.80, 0.80, 0.80, 0.80]

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert result["status"] == "low_risk"


def test_multiple_consistent_deviations_elevate_risk():
    live = _live()
    live["ear"] = [0.80, 0.80, 0.80, 0.80, 0.80]
    live["mar"] = [0.50, 0.50, 0.50, 0.50, 0.50]
    live["yaw"] = [0.5, 0.5, 0.5, 0.5, 0.5]
    live["pitch"] = [0.5, 0.5, 0.5, 0.5, 0.5]

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert result["status"] == "elevated_risk"
    assert result["risk"] >= 0.65


@pytest.mark.parametrize("invalid", [None, math.nan, math.inf, "bad"])
def test_nonfinite_and_invalid_values_are_missing(invalid):
    live = _live()
    live["ear"] = [invalid, invalid, invalid]

    result = assess_live_behaviour(_baseline(), live, _quality())

    assert "eye.normalized_ear" in result["missing_features"]


def test_near_zero_signed_mean_is_safe():
    baseline = _baseline()
    baseline["baseline"]["features"]["head_movement"]["yaw_proxy"] = _summary(
        0.0000000001, 0.05
    )
    live = _live()

    result = assess_live_behaviour(baseline, live, _quality())

    assert "head_movement.yaw_proxy" in result["usable_features"]
    assert result["risk"] is not None
