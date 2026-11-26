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


def test_documented_signals_keys_match_the_stub():
    signals = ml_signals.score_frame(None)["signals"]

    assert set(signals) == {"face_match", "genconvit", "geometry"}
    text = _doc_text()
    for key in signals:
        assert f"| `{key}` | number | 0..1 |" in text
    assert "PLACEHOLDER" in text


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


def test_doc_records_that_passed_is_debug_gated():
    """The client-asserted challenge result is debug-only; §3 must say so in
    the same terms as debug_score, or an extension author will trust it."""
    text = _doc_text()

    gate = (
        "Honoured only when `APP_ENV=development` and `DEBUG_METRICS=1`, "
        "or when `APP_ENV=development` and `DEBUG_METRICS` is unset"
    )
    # Stated for BOTH the frame debug_score and the challenge_response passed.
    assert text.count(gate) >= 2
    assert "the same gate as `debug_score`" in text
    assert "the result is server-decided" in text


def test_doc_records_the_signalling_relay_fields():
    text = _doc_text()

    assert "| `from` | string | **server** |" in text
    assert "| `to` | string | client |" in text
    # Grouped by room, not by token — the whole point of the rewrite.
    assert "not by call token" in text
