"""docs/ws-protocol.md is the extension's contract — keep it true.

These are not documentation-style tests: each one pins a constant or a wire
field that the doc states verbatim, so a backend change that silently breaks
the published contract fails here.
"""
import re
from pathlib import Path

import api.main as main
import escalation
import ml_signals
import rooms
import sessions

DOC = Path(__file__).resolve().parents[2] / "docs" / "ws-protocol.md"


def _doc_text():
    return DOC.read_text(encoding="utf-8")


def test_doc_exists():
    assert DOC.is_file()


def test_documented_constants_match_the_code():
    text = _doc_text()

    assert escalation.HIGH_THRESHOLD == 0.85
    assert escalation.LOW_THRESHOLD == 0.60
    assert main.CALL_TOKEN_TTL_SECONDS == 3600
    assert sessions.SESSION_TIMEOUT_SECONDS == 600
    assert rooms.ROOM_ID_LENGTH == 6

    assert "| `HIGH_THRESHOLD` | 0.85 |" in text
    assert "| `LOW_THRESHOLD` | 0.60 |" in text
    assert "| `CALL_TOKEN_TTL_SECONDS` | 3600 |" in text
    assert rooms.ROOM_ID_ALPHABET in text


def test_documented_close_codes_are_the_ones_the_code_sends():
    """The set of app-defined close codes in the code == the set in the doc.

    Matched by value rather than by source text, so a `close(code=X if ... else
    Y)` still counts -- but a NEW code added to either side without the other
    fails here.
    """
    source = Path(main.__file__).read_text(encoding="utf-8")

    in_code = set()
    for call in re.findall(r"websocket\.close\(code=([^)]*)\)", source):
        in_code.update(int(n) for n in re.findall(r"4\d{3}", call))

    text = _doc_text()
    in_doc = {int(n) for n in re.findall(r"^\| (4\d{3}) \|", text, re.MULTILINE)}

    assert in_code == {4401, 4403, 4409}, in_code
    assert in_code == in_doc, f"code={in_code} doc={in_doc}"


def test_documented_detector_contract_matches_the_unavailable_stub():
    result = ml_signals.score_frame(None)

    assert result["status"] == "not_implemented"
    assert result["score"] is None
    assert result["signals"] is None
    text = _doc_text()
    assert '"visual_deepfake_detection_status": "not_implemented"' in text
    assert "confidence value" in text


def test_every_prompt_key_is_documented_with_its_duration():
    text = _doc_text()

    for prompt in sessions.PROMPTS:
        assert f"`{prompt}`" in text, f"{prompt} missing from the prompt table"

    # The five prompts with a non-default duration are listed individually.
    for prompt in sorted(sessions.TIME_BASED_PROMPTS):
        duration = main.challenge_duration_seconds(prompt)
        assert f"| `{prompt}` | {duration} |" in text


def test_every_route_in_the_app_is_documented():
    text = _doc_text()
    undocumented = []

    for route in main.app.routes:
        path = getattr(route, "path", "")
        if not path.startswith(("/auth", "/enroll", "/call")):
            continue
        if f"`{path}" not in text:
            undocumented.append(path)

    assert not undocumented, f"routes missing from docs/ws-protocol.md: {undocumented}"


def test_documented_message_types_are_the_ones_implemented():
    text = _doc_text()

    for message_type in (
        "status", "challenge", "occlusion_challenge", "occlusion_progress",
        "occlusion_result", "error", "room_snapshot", "member_update",
        "monitoring_snapshot", "monitoring_update", "check_started", "check_ended",
    ):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type

    for message_type in (
        "frame", "challenge_response", "occlusion_frame", "occlusion_finish",
    ):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type


def test_occlusion_challenge_wire_fields_are_documented():
    text = _doc_text()

    for field in (
        "challenge_id", "prompt", "instruction", "timeout_seconds",
        "duration_seconds", "next_frame_sequence", "remaining_seconds",
    ):
        assert f"| `{field}` |" in text
    for message_type in ("occlusion_frame", "occlusion_finish"):
        assert f"`{message_type}`" in text


def test_every_field_the_server_puts_in_a_challenge_is_documented():
    """A field added to challenge_message() without a doc row fails here."""
    text = _doc_text()

    for field in main.challenge_message("blink_smile"):
        if field == "type":
            continue
        assert f"| `{field}` |" in text, f"challenge.{field} is not documented"

    # remaining_seconds is the one clients must count down from.
    assert "| `remaining_seconds` | number |" in text
    assert "**What to count down from.**" in text


def test_doc_records_that_client_frames_are_rejected_and_passed_is_debug_gated():
    text = _doc_text()

    assert "client_frames_not_authoritative" in text
    assert "Client assertion honored only in explicit development debug mode" in text
    assert "Outside the debug gate the result is server-decided" in text


def test_doc_records_the_signalling_relay_fields():
    text = _doc_text()

    assert "| `from` | string | **server** |" in text
    assert "| `to` | string | client |" in text
    # Grouped by room, not by token — the whole point of the rewrite.
    assert "not by call token" in text


def test_trust_dashboard_contract_is_documented():
    import verification_fusion as fusion

    text = _doc_text()
    assert "#### `trust_dashboard`" in text
    assert "**every member of the\nroom**" in text
    for field in ("overall", "badge", "label", "reason", "updated_at"):
        assert f"| `{field}` |" in text, field
    for field in ("score", "available", "weight"):
        assert f"| `signals.<name>.{field}` |" in text, field
    for name in fusion.PUBLIC_SIGNAL_NAMES.values():
        assert f'"{name}": {{"score"' in text, name
    for badge, label in fusion.BADGE_LABELS.items():
        assert f'`"{badge}"`' in text and f'`"{label}"`' in text
    for reason in fusion.REASONS:
        assert f'`"{reason}"`' in text, reason
    assert fusion.BADGE_GREEN_MIN == 0.80 and "(≥ 0.80)" in text
    assert fusion.BADGE_YELLOW_MIN == 0.50 and "(≥ 0.50)" in text
    assert fusion.FUSION_MIN_AVAILABLE_WEIGHT == 0.55 and "0.55 of weight" in text
    weights = fusion.FUSION_WEIGHTS
    assert (
        f"face match {weights['face_match']:.2f}, behavioral {weights['behavioral']:.2f},\n"
        f"GenConViT {weights['genconvit']:.2f}, liveness {weights['liveness']:.2f}"
    ) in text


def test_check_in_progress_contract_is_documented():
    """check_started / check_ended fields, outcomes and the hold rules."""
    text = _doc_text()

    started = main.check_started_message(
        "m", {"check_id": "c", "kind": "liveness", "started_at": 1.0, "deadline_at": 2.0},
    )
    ended = main.check_ended_message("m", "c", "liveness", "passed")
    for field in set(started) | set(ended):
        assert f"| `{field}` |" in text, field
    for outcome in main.CHECK_OUTCOMES:
        assert f'`"{outcome}"`' in text, outcome
    for kind in (main.CHECK_KIND_LIVENESS, main.CHECK_KIND_OCCLUSION):
        assert f'`"{kind}"`' in text, kind
    assert "### Checks in progress" in text
    assert "skips their frames" in text
    for field in ("check_in_progress", "check_id", "check_deadline_at"):
        assert f"| `members[].{field}` |" in text, field
    assert "| `check_in_progress` | boolean |" in text
    # The checked participant gets the id in its own challenge messages.
    assert "check_id" in main.challenge_message("blink_smile", check_id="c")
    assert "check_id" in main.occlusion_challenge_message({
        "challenge_id": "c", "prompt": "cover_mouth", "last_frame_sequence": None,
    })


def test_attempts_and_no_revocation_are_documented():
    text = _doc_text()

    assert main.CHECK_MAX_ATTEMPTS == 2 and "| `CHECK_MAX_ATTEMPTS` | 2 |" in text
    assert main.DEFAULT_CHALLENGE_DURATION_SECONDS == 4.0
    assert "| `CHALLENGE_CAPTURE_SECONDS` | 4.0 |" in text
    assert "A failed check never revokes the call token" in text
    assert "No occlusion outcome revokes a call token" in text
    for prompt in sorted(main.IN_CALL_EXCLUDED_PROMPTS):
        assert f"`{prompt}`" in text and "never issued in calls" in text
    # occlusion_result carries the attempt and whether another follows.
    for field in ("attempt", "final"):
        assert f'"{field}":' in text.split("### `occlusion_result`")[1].split("###")[0]
    assert "| `liveness_reason` |" in text
