from database.mongo import _InMemoryCollection
from scripts.reevaluate_behavioral_baselines import reevaluate_provisional_profiles
from validators.behavioralProfile import evaluate_behavioral_baseline

from tests.test_behavioral_profile import _history_session


def _provisional_profile(sessions):
    profile = {
        "version": 1,
        "status": "provisional",
        "sessions_count": len(sessions),
        "enrollment_sessions": sessions,
    }
    profile["baseline"] = {"version": 1, "status": "provisional", "features": {}}
    return profile


def _collection():
    collection = _InMemoryCollection()
    # Three sessions with one inconsistent feature: provisional under the old
    # rule, establishable now.
    collection.insert_one({
        "phone": "9000000001",
        "member_id": "member-sim",
        "behavioral_profile": _provisional_profile([
            _history_session("s1", ear=0.40),
            _history_session("s2", ear=0.41),
            _history_session("s3", ear=1.50),
        ]),
    })
    collection.insert_one({
        "phone": "9000000002",
        "member_id": "member-one-session",
        "behavioral_profile": _provisional_profile([_history_session("s1")]),
    })
    collection.insert_one({"phone": "9000000003", "member_id": "member-dim"})
    return collection


def test_dry_run_reports_without_writing():
    collection = _collection()

    report = reevaluate_provisional_profiles(collection)

    by_member = {entry["member_id"]: entry for entry in report}
    assert set(by_member) == {"member-sim", "member-one-session"}
    assert by_member["member-sim"]["new_status"] == "established"
    assert by_member["member-one-session"]["new_status"] == "provisional"
    assert not any(entry["written"] for entry in report)
    stored = collection.find_one({"member_id": "member-sim"})
    assert stored["behavioral_profile"]["status"] == "provisional"


def test_apply_establishes_from_stored_sessions_only():
    collection = _collection()

    report = reevaluate_provisional_profiles(collection, apply=True)

    assert [entry["member_id"] for entry in report if entry["written"]] == ["member-sim"]
    profile = collection.find_one({"member_id": "member-sim"})["behavioral_profile"]
    assert profile["status"] == "established"
    assert profile["baseline"]["status"] == "established"
    assert len(profile["enrollment_sessions"]) == 3  # no new enrollment needed
    assert collection.find_one({"member_id": "member-one-session"})[
        "behavioral_profile"
    ]["status"] == "provisional"
    # A re-run finds nothing left to do for the established profile.
    again = reevaluate_provisional_profiles(collection, apply=True)
    assert "member-sim" not in {entry["member_id"] for entry in again}


def test_established_result_matches_the_live_loader():
    from validators.behavioralBaselineLoader import load_established_behavioral_baseline

    collection = _collection()
    reevaluate_provisional_profiles(collection, apply=True)
    profile = collection.find_one({"member_id": "member-sim"})["behavioral_profile"]

    loaded = load_established_behavioral_baseline(profile)
    assert loaded["status"] == "available"
    assert "eye" not in loaded["snapshot"]["features"]  # inconsistent EAR excluded
    assert evaluate_behavioral_baseline(profile)["status"] == "established"
