"""Face template provenance (finding G): new templates carry a marker
saying how they were made; templates without one keep the date inference."""
from datetime import timedelta

import api.main as main
from api.face_utils import FACE_TEMPLATE_PROVENANCE


def _user(verified_at=None, marker=None):
    user = {"identity_verification": {"verified_at": verified_at}}
    if marker is not None:
        user["face_encoding_provenance"] = marker
    return user


AFTER = main.MEDIAPIPE_BOX_ENCODER_SINCE + timedelta(days=1)
BEFORE = main.MEDIAPIPE_BOX_ENCODER_SINCE - timedelta(days=1)


def test_a_new_marker_is_the_current_encoder_settings_plus_a_time():
    marker = main._new_template_provenance(AFTER)
    assert marker == {**FACE_TEMPLATE_PROVENANCE, "recorded_at": AFTER}
    assert main._new_template_provenance()["recorded_at"].tzinfo is not None


def test_the_marker_wins_over_the_date_inference():
    provenance = main._template_provenance(
        _user(BEFORE, main._new_template_provenance(AFTER))
    )
    assert provenance["encoder"] == "mediapipe_box"
    assert provenance["source"] == "marker"
    assert provenance["marker_version"] == FACE_TEMPLATE_PROVENANCE["version"]
    assert provenance["verified_at"] == BEFORE


def test_a_marker_from_another_box_source_is_reported_as_such():
    marker = {**FACE_TEMPLATE_PROVENANCE, "box_source": "dlib_hog"}
    provenance = main._template_provenance(_user(AFTER, marker))
    assert provenance == {
        "encoder": "dlib_hog", "verified_at": AFTER,
        "source": "marker", "marker_version": 1,
    }


def test_legacy_templates_without_a_marker_keep_the_date_inference():
    assert main._template_provenance(_user(BEFORE)) == {
        "encoder": "predates_mediapipe_box", "verified_at": BEFORE, "source": "inferred",
    }
    assert main._template_provenance(_user(AFTER))["encoder"] == "mediapipe_box"
    assert main._template_provenance(_user(None)) == {
        "encoder": "unknown", "verified_at": None, "source": "inferred",
    }
    assert main._template_provenance(None)["encoder"] == "unknown"


def test_a_malformed_marker_is_ignored():
    for marker in ({}, {"version": "1", "encoder": "x", "box_source": "y"}, "dlib"):
        provenance = main._template_provenance(_user(BEFORE, marker))
        assert provenance["source"] == "inferred"
        assert provenance["encoder"] == "predates_mediapipe_box"


def test_naive_mongo_dates_are_read_as_utc_on_both_paths():
    naive = AFTER.replace(tzinfo=None)
    for marker in (None, main._new_template_provenance(AFTER)):
        assert main._template_provenance(_user(naive, marker))["verified_at"] == AFTER


def test_the_log_fragment_names_the_provenance_source():
    line = main._log_template_provenance(main._template_provenance(_user(BEFORE)))
    assert line.endswith("template_provenance=inferred")
    assert "template_encoder=predates_mediapipe_box" in line
