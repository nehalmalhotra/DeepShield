"""No-op checks: templates for new checks and fixtures for tests.

Not in appearance/checks/, so they are never registered automatically.
"""
from __future__ import annotations

from appearance.interface import AppearanceCheck


class NoopBaselineCheck(AppearanceCheck):
    name = "noop_baseline"
    needs_baseline = True

    def extract(self, frames):
        return None              # nothing usable: no entry is stored

    def score(self, live_frames, baseline_entry):
        return None              # cannot judge


class NoopConsistencyCheck(AppearanceCheck):
    name = "noop_consistency"
    needs_baseline = False

    def score(self, live_frames, baseline_entry):
        return None
