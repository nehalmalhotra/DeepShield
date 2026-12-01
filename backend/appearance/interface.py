"""The contract every appearance check implements (docs/CONTRACTS.md).

Two kinds of check:

- Baseline checks (needs_baseline = True), e.g. hairline, shoulder-to-face
  ratio: extract() turns enrollment frames into data stored on the user
  (users.appearance_features[<name>]); score() compares live frames with it.
- Consistency checks (needs_baseline = False), e.g. face vs neck skin and
  lighting at a face-swap boundary: score() judges live frames alone and
  baseline_entry is always None; extract() is never called.

score() returns a consistency in [0, 1] (1 = consistent with the genuine,
enrolled participant) or None when it cannot judge: hair or neck occluded,
too few usable frames, poor light, no baseline. None is never treated as 0
or 1; the signal is simply left out of the fused score.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, List, Optional, TypedDict


class LiveFrame(TypedDict):
    """One analysed frame handed to a check (server-internal, never stored)."""

    image_bgr: Any                 # numpy uint8 array, H x W x 3, BGR
    landmarks: Optional[list]      # MediaPipe Face Mesh points (.x/.y/.z normalized,
                                   # 478 with iris) of the single face, or None
    timestamp: float               # seconds, monotonic within one call/enrollment


class BaselineEntry(TypedDict):
    """users.appearance_features[<check name>]."""

    version: int                   # the check's version when it was extracted
    vector_or_data: Any            # BSON/JSON-serialisable: list of floats, dict, ...
    quality: float                 # 0..1, how reliable the extraction was
    captured_at: datetime          # UTC


class AppearanceCheck(ABC):
    #: Registry key, users.appearance_features key and the suffix of its
    #: weight variable DEEPSHIELD_APPEARANCE_WEIGHT_<NAME>. lower_snake_case.
    name: str = ""
    #: Bump when extract()'s output changes shape; score() receives the
    #: stored entry with its version and must return None for one it can't read.
    version: int = 1
    needs_baseline: bool = True

    def extract(self, frames: List[LiveFrame]) -> Optional[dict]:
        """Baseline checks: {"vector_or_data": ..., "quality": 0..1} from
        enrollment frames, or None when nothing usable was seen (the user is
        then stored without this entry). Consistency checks: not called."""
        return None

    @abstractmethod
    def score(
        self, live_frames: List[LiveFrame], baseline_entry: Optional[BaselineEntry],
    ) -> Optional[float]:
        """Consistency in [0, 1], or None when it cannot judge."""
