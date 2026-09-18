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
    source = Path(main.__file__).read_text(encoding="utf-8")

    assert "code=4401" in source
    assert "code=4403" in source
    text = _doc_text()
    assert "| 4401 |" in text and "| 4403 |" in text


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

    for message_type in ("status", "challenge", "error", "room_snapshot", "member_update"):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type

    for message_type in ("frame", "challenge_response"):
        assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type
