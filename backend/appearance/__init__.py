"""Appearance checks (hairline, face-neck boundary, ...): a plug-in point.

Contract and hand-off notes: docs/CONTRACTS.md. Everything here is a no-op
until a check is registered in appearance/checks/ AND given a weight above 0.
"""
from appearance.features import (
    build_appearance_features,
    load_appearance_features,
    make_baseline_entry,
)
from appearance.interface import AppearanceCheck, BaselineEntry, LiveFrame
from appearance.registry import (
    baseline_checks,
    register,
    registered_checks,
    unregister,
)
from appearance.scoring import (
    any_enabled,
    appearance_score,
    check_weight,
    enabled_checks,
)

__all__ = [
    "AppearanceCheck", "BaselineEntry", "LiveFrame",
    "register", "unregister", "registered_checks", "baseline_checks",
    "load_appearance_features", "make_baseline_entry", "build_appearance_features",
    "check_weight", "enabled_checks", "any_enabled", "appearance_score",
]
