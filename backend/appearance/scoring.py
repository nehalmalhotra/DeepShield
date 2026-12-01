"""Per-check weights and the combined appearance score fed to fusion.

Two weights must both be above 0 before appearance changes anything:
- DEEPSHIELD_APPEARANCE_WEIGHT_<NAME> (default 0): the check's share of the
  appearance score, among the checks that returned a value;
- DEEPSHIELD_FUSION_WEIGHT_APPEARANCE (default 0, verification_fusion.py):
  the appearance score's weight in the fused verification score.
"""
from __future__ import annotations

import logging
import math
import os

from appearance.registry import registered_checks

logger = logging.getLogger("deepshield.appearance")


def _unit(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and 0.0 <= number <= 1.0 else None


def check_weight(name, environ=None):
    """The configured weight of one check, 0 when unset."""
    environ = os.environ if environ is None else environ
    variable = f"DEEPSHIELD_APPEARANCE_WEIGHT_{name.upper()}"
    raw = environ.get(variable)
    if raw is None or not str(raw).strip():
        return 0.0
    weight = _unit(raw)
    if weight is None:
        raise RuntimeError(f"{variable} must be a number between 0 and 1")
    return weight


def enabled_checks(checks=None, weights=None):
    """{name: (check, weight)} for checks whose weight is above 0."""
    checks = registered_checks() if checks is None else checks
    result = {}
    for name, check in checks.items():
        weight = (weights or {}).get(name) if weights is not None else check_weight(name)
        if weight and weight > 0:
            result[name] = (check, weight)
    return result


def any_enabled(checks=None, weights=None):
    return bool(enabled_checks(checks, weights))


def appearance_score(live_frames, appearance_features, checks=None, weights=None):
    """Weighted mean of the enabled checks' scores, or None when none could
    judge. A baseline check without a stored entry is skipped; a check that
    raises or returns anything but a value in [0, 1] counts as None."""
    features = appearance_features if isinstance(appearance_features, dict) else {}
    total, weighted = 0.0, 0.0
    for name, (check, weight) in enabled_checks(checks, weights).items():
        entry = features.get(name) if check.needs_baseline else None
        if check.needs_baseline and entry is None:
            continue
        try:
            value = _unit(check.score(list(live_frames or ()), entry))
        except Exception:
            logger.exception("Appearance check %s failed; treated as unable to judge.", name)
            value = None
        if value is None:
            continue
        total += weight
        weighted += weight * value
    return weighted / total if total > 0 else None
