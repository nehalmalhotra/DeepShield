import math

import pytest

from validators.behavioralBaselineLoader import (
    load_established_behavioral_baseline,
    load_established_behavioral_baseline_from_collection,
)


def _summary(mean, standard_deviation=0.02, count=3):
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "count": count,
    }


def _valid_profile():
    return {
        "version": 1,
        "status": "established",
        "baseline": {
            "version": 1,
            "status": "established",
            "established_at": "2026-01-01T00:00:00+00:00",
            "features": {
                "eye": {"normalized_ear": _summary(0.4)},
                "mouth": {"mar": _summary(0.2)},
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
                "eye.normalized_ear": {
                    "method": "coefficient_of_variation",
                    "coefficient_of_variation": 0.05,
                    "consistent": True,
                    "session_count": 3,
                },
                "mouth.mar": {
                    "method": "coefficient_of_variation",
                    "coefficient_of_variation": 0.05,
                    "consistent": True,
                    "session_count": 3,
                },
                "blink.duration_ms": {
                    "method": "coefficient_of_variation",
                    "coefficient_of_variation": 0.10,
                    "consistent": True,
                    "session_count": 3,
                },
                "blink.inter_blink_interval_ms": {
                    "method": "coefficient_of_variation",
                    "coefficient_of_variation": 0.10,
                    "consistent": True,
                    "session_count": 3,
                },
                "blink.frequency_per_minute": {
                    "method": "coefficient_of_variation",
                    "coefficient_of_variation": 0.10,
                    "consistent": True,
                    "session_count": 3,
                },
                "head_movement.yaw_proxy": {
                    "method": "cross_session_population_standard_deviation",
                    "dispersion": 0.05,
                    "consistent": True,
                    "session_count": 3,
                },
                "head_movement.pitch_proxy": {
                    "method": "cross_session_population_standard_deviation",
                    "dispersion": 0.05,
                    "consistent": True,
                    "session_count": 3,
                },
                "head_movement.roll_degrees": {
                    "method": "circular_standard_deviation",
                    "dispersion": 0.10,
                    "consistent": True,
                    "session_count": 3,
                },
            },
        },
    }


def test_valid_established_baseline_is_loaded():
    result = load_established_behavioral_baseline(_valid_profile())

    assert result["status"] == "available"
    assert result["snapshot"]["status"] == "established"
    assert result["snapshot"]["features"]["eye"]["normalized_ear"]["mean"] == 0.4


@pytest.mark.parametrize(
    "profile",
    [
        None,
        {},
        {"version": 1, "status": "established"},
    ],
)
def test_missing_profile_or_baseline_is_unavailable(profile):
    result = load_established_behavioral_baseline(profile)

    assert result["status"] == "unavailable"
    assert result["snapshot"] is None


def test_provisional_baseline_is_unavailable():
    profile = _valid_profile()
    profile["status"] = "provisional"
    profile["baseline"]["status"] = "provisional"

    result = load_established_behavioral_baseline(profile)

    assert result["status"] == "unavailable"
    assert "provisional_profile" in result["reason_codes"]


def test_profile_baseline_status_mismatch_is_unavailable():
    profile = _valid_profile()
    profile["status"] = "provisional"

    result = load_established_behavioral_baseline(profile)

    assert result["status"] == "unavailable"
    assert "profile_baseline_status_mismatch" in result["reason_codes"]


@pytest.mark.parametrize("profile_version", [None, 0, 2, "1"])
def test_unsupported_profile_versions_are_unavailable(profile_version):
    profile = _valid_profile()
    profile["version"] = profile_version

    result = load_established_behavioral_baseline(profile)

    assert result["status"] == "unavailable"
    assert "unsupported_profile_version" in result["reason_codes"]


def test_unsupported_baseline_versions_are_unavailable():
    profile = _valid_profile()
    profile["baseline"]["version"] = 2

    result = load_established_behavioral_baseline(profile)

    assert result["status"] == "unavailable"
    assert "unsupported_baseline_version" in result["reason_codes"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda s: s["features"]["eye"].pop("normalized_ear"),
        lambda s: s["features"]["mouth"].pop("mar"),
        lambda s: s["features"]["head_movement"].pop("yaw_proxy"),
        lambda s: s["features"]["blink"].pop("duration_ms"),
    ],
)
def test_missing_feature_summaries_are_excluded(mutation):
    profile = _valid_profile()
    mutation(profile["baseline"])

    result = load_established_behavioral_baseline(profile)

    assert result["status"] in {"available", "unavailable"}
    if result["snapshot"] is not None:
        snapshot_features = result["snapshot"]["features"]
        assert (
            "normalized_ear" not in snapshot_features.get("eye", {})
            or "mar" not in snapshot_features.get("mouth", {})
            or "yaw_proxy" not in snapshot_features.get("head_movement", {})
            or "duration_ms" not in snapshot_features.get("blink", {})
        )


@pytest.mark.parametrize(
    "bad_value",
    [None, "bad", math.nan, math.inf, -math.inf],
)
def test_invalid_means_are_rejected(bad_value):
    profile = _valid_profile()
    profile["baseline"]["features"]["eye"]["normalized_ear"]["mean"] = bad_value

    result = load_established_behavioral_baseline(profile)

    assert "invalid_feature_mean" in result["reason_codes"] or (
        result["snapshot"] is None
    )


@pytest.mark.parametrize("bad_std", [None, "bad", math.nan, math.inf, -1.0])
def test_invalid_standard_deviations_are_rejected(bad_std):
    profile = _valid_profile()
    profile["baseline"]["features"]["eye"]["normalized_ear"]["standard_deviation"] = bad_std

    result = load_established_behavioral_baseline(profile)

    assert "invalid_feature_standard_deviation" in result["reason_codes"] or (
        result["snapshot"] is None
    )


@pytest.mark.parametrize("bad_count", [None, 0, -1, 1.5, "3"])
def test_invalid_feature_counts_are_rejected(bad_count):
    profile = _valid_profile()
    profile["baseline"]["features"]["eye"]["normalized_ear"]["count"] = bad_count

    result = load_established_behavioral_baseline(profile)

    assert "invalid_feature_count" in result["reason_codes"] or (
        result["snapshot"] is None
    )


def test_missing_consistency_metadata_is_unavailable():
    profile = _valid_profile()
    profile["baseline"]["consistency"].pop("eye.normalized_ear")

    result = load_established_behavioral_baseline(profile)

    assert "missing_consistency_metadata" in result["reason_codes"]


def test_invalid_consistency_method_is_unavailable():
    profile = _valid_profile()
    profile["baseline"]["consistency"]["eye.normalized_ear"]["method"] = "wrong"

    result = load_established_behavioral_baseline(profile)

    assert "invalid_consistency_method" in result["reason_codes"]


def test_snapshot_is_independent_of_original_document():
    original = _valid_profile()
    result = load_established_behavioral_baseline(original)
    snapshot = result["snapshot"]

    original["baseline"]["features"]["eye"]["normalized_ear"]["mean"] = 0.99
    original["baseline"]["consistency"]["eye.normalized_ear"]["coefficient_of_variation"] = 0.99

    assert snapshot["features"]["eye"]["normalized_ear"]["mean"] == 0.4
    assert snapshot["consistency"]["eye.normalized_ear"]["coefficient_of_variation"] == 0.05


class _LookupFailureCollection:
    def find_one(self, _query):
        raise ConnectionError("simulated lookup failure")


class _WriteTrapCollection:
    def __init__(self, user):
        self.user = user
        self.write_calls = 0

    def find_one(self, _query):
        return self.user

    def update_one(self, *_args, **_kwargs):
        self.write_calls += 1
        raise AssertionError("loader must not write")

    def insert_one(self, *_args, **_kwargs):
        self.write_calls += 1
        raise AssertionError("loader must not write")


def test_mongodb_lookup_failure_is_unavailable():
    result = load_established_behavioral_baseline_from_collection(
        _LookupFailureCollection(),
        "9876543210",
    )

    assert result["status"] == "unavailable"
    assert result["reason_codes"] == ["database_lookup_failed"] or result[
        "reason_codes"
    ] == ["missing_profile"]


def test_loader_performs_no_database_writes():
    collection = _WriteTrapCollection({"behavioral_profile": _valid_profile()})

    result = load_established_behavioral_baseline_from_collection(
        collection,
        "9876543210",
    )

    assert result["status"] == "available"
    assert collection.write_calls == 0
