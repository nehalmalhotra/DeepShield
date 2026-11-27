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

    # Every verdict threshold in escalation.py is in the table at its value.
    for name, fmt in [
        ("MATCH_DISTANCE", "{:.2f}"), ("MISMATCH_DISTANCE", "{:.2f}"),
        ("WINDOW_SIZE", "{}"), ("TRIGGER_COUNT", "{}"),
        ("NO_FACE_YELLOW_SECONDS", "{}"),
        ("JOIN_MAX_FRAMES", "{}"), ("JOIN_MIN_MATCHING_FRAMES", "{}"),
        ("FRAME_WATCHDOG_SECONDS", "{}"),
        ("JOIN_MAX_ATTEMPTS", "{}"), ("JOIN_ATTEMPT_WINDOW_SECONDS", "{}"),
        ("JOIN_COOLDOWN_SECONDS", "{}"),
    ]:
        value = fmt.format(getattr(escalation, name))
        assert f"| `{name}` | {value} | `escalation.py` |" in text, name


def test_the_periodic_challenge_is_gone_from_the_doc():
    text = _doc_text()
    assert "CHALLENGE_INTERVAL_SECONDS" not in text
    assert "Issued only when the state enters `yellow`." in text


def test_documented_close_codes_are_the_ones_the_code_sends():
    """The set of app-defined close codes in the code == the set in the doc.

    Matched by value rather than by source text, so a `close(code=X if ... else
    Y)` still counts -- but a NEW code added to either side without the other
    fails here.
    """
    source = Path(main.__file__).read_text(encoding="utf-8")

    # Every application close goes through _close_ws / _reject_ws, so the
    # codes in use are exactly WS_CLOSE_REASONS -- and no bare close(code=4xxx)
    # bypasses it.
    assert not re.findall(r"websocket\.close\(code=4\d{3}", source)
    in_code = set(main.WS_CLOSE_REASONS)

    text = _doc_text()
    in_doc = {int(n) for n in re.findall(r"^\| (4\d{3}) \|", text, re.MULTILINE)}

    assert in_code == {4401, 4403, 4409}, in_code
    assert in_code == in_doc, f"code={in_code} doc={in_doc}"
    # The documented reason string is the one actually sent.
    for code, reason in main.WS_CLOSE_REASONS.items():
        assert re.search(rf"^\| {code} \| `{reason}` \|", text, re.MULTILINE), (code, reason)


def test_documented_signals_keys_match_score_frame():
    signals = ml_signals.score_frame(None)["signals"]

    assert set(signals) == {"face_match", "face_distance", "face_count", "reason"}
    text = _doc_text()
    for key in signals:
        assert re.search(rf"^\| `{key}` \| (number|string) \|", text, re.MULTILINE), key
    # The placeholder signals are gone, from the code and from the contract.
    assert "PLACEHOLDER" not in text
    assert "genconvit" not in text
    assert "geometry" not in text


def test_every_signals_reason_is_documented():
    text = _doc_text()
    reasons = {
        escalation.REASON_BAD_FRAME, escalation.REASON_NO_BASELINE,
        escalation.REASON_NO_FACE, escalation.REASON_MULTIPLE_FACES,
        "match", main._debug_frame_result(0.5)["signals"]["reason"],
    }
    for reason in reasons:
        assert f"| `{reason}` |" in text, reason


def test_every_join_refusal_reason_is_documented():
    """The client only ever sees verification_failed; the reasons the server
    logs are listed in the join section."""
    text = _doc_text()
    assert "| `/call/join-verify`, `/call/join-occlusion` | `verification_failed` |" in text
    assert main.JOIN_REFUSED_MESSAGE in text
    for reason in ("gaze_check_failed", "no_frames", "no_face", "multiple_faces",
                   "face_mismatch", "occlusion:<detail>", "unknown_join_check"):
        assert f"| `{reason}` |" in text, reason
    assert "No face landmarks detected" not in text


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

    for message_type in ("status", "challenge", "error", "room_snapshot", "member_update"):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type

    for message_type in ("frame", "challenge_response"):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type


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


def test_doc_records_that_passed_is_debug_gated():
    """The client-asserted challenge result is debug-only, and the gate is off
    unless DEBUG_METRICS=1; §3 must say so in the same terms as debug_score,
    or an extension author will trust it."""
    text = _doc_text()

    gate = "Honoured **only** when `DEBUG_METRICS=1` is set explicitly"
    # Stated for BOTH the frame debug_score and the challenge_response passed.
    assert text.count(gate) >= 2
    # The old default-on-in-development wording must not survive anywhere.
    assert "when `DEBUG_METRICS` is unset and `APP_ENV=development`" not in text
    assert "the same gate as `debug_score`" in text
    assert "the result is server-decided" in text


def test_doc_records_the_signalling_relay_fields():
    text = _doc_text()

    assert "| `from` | string | **server** |" in text
    assert "| `to` | string | client |" in text
    # Grouped by room, not by token — the whole point of the rewrite.
    assert "not by call token" in text


def test_challenge_resolution_details_are_documented():
    """Every detail the server can put on a challenge-resolving status."""
    text = _doc_text()
    details = {
        main.CHALLENGE_PASSED, "action_failed", "face_mismatch", "no_face",
        "multiple_faces", "no_frames", "no_challenge", "timeout",
    }
    for detail in details:
        assert re.search(rf"^\| `{detail}` \|", text, re.MULTILINE), detail
    assert "`debug_passed` / `debug_failed`" in text
    assert "| `detail` | string | absent |" in text


def test_episode_cap_and_challenge_face_rule_are_documented():
    text = _doc_text()
    assert f"| `MAX_YELLOW_EPISODES` | {escalation.MAX_YELLOW_EPISODES} | `escalation.py` |" in text
    assert (f"| `YELLOW_EPISODE_WINDOW_SECONDS` | {escalation.YELLOW_EPISODE_WINDOW_SECONDS} "
            "| `escalation.py` |") in text
    assert "the challenge passes only if **both** hold" in text
    assert "The deadline runs from when the challenge is **issued**" in text
