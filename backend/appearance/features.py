"""users.appearance_features: optional, top level, next to face_encoding.

    {"hairline": {"version": 1, "vector_or_data": [...], "quality": 0.8,
                  "captured_at": datetime}, ...}

Users enrolled before it existed have no such field: they load as {} and
every baseline check is simply skipped for them.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timezone

from appearance.registry import baseline_checks

logger = logging.getLogger("deepshield.appearance")


def _valid_entry(entry):
    if not isinstance(entry, dict):
        return False
    quality = entry.get("quality")
    return (
        type(entry.get("version")) is int
        and "vector_or_data" in entry
        and isinstance(quality, (int, float))
        and not isinstance(quality, bool)
        and math.isfinite(quality)
        and 0.0 <= quality <= 1.0
        and isinstance(entry.get("captured_at"), datetime)
    )


def load_appearance_features(user):
    """The user's well-formed appearance entries ({} for a legacy user, a
    missing user or a malformed field). Never raises."""
    features = user.get("appearance_features") if isinstance(user, dict) else None
    if not isinstance(features, dict):
        return {}
    return {
        str(name): entry for name, entry in features.items()
        if isinstance(name, str) and _valid_entry(entry)
    }


def make_baseline_entry(check, extracted, captured_at=None):
    """A BaselineEntry from check.extract()'s result, or None if unusable."""
    if not isinstance(extracted, dict) or "vector_or_data" not in extracted:
        return None
    entry = {
        "version": check.version,
        "vector_or_data": extracted["vector_or_data"],
        "quality": extracted.get("quality"),
        "captured_at": captured_at or datetime.now(timezone.utc),
    }
    return entry if _valid_entry(entry) else None


def build_appearance_features(frames, checks=None, captured_at=None):
    """{name: entry} from enrollment frames for every registered baseline
    check ({} when none is registered or none could extract)."""
    checks = baseline_checks() if checks is None else checks
    if not checks or not frames:
        return {}
    captured_at = captured_at or datetime.now(timezone.utc)
    features = {}
    for name, check in checks.items():
        try:
            entry = make_baseline_entry(check, check.extract(list(frames)), captured_at)
        except Exception:
            logger.exception("Appearance extraction %s failed; not stored.", name)
            entry = None
        if entry is not None:
            features[name] = entry
    return features
