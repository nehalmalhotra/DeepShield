"""
baseline_builder.py

Builds a per-user behavioral baseline from enrollment frames.
Signals captured:
  - rPPG (remote photoplethysmography)
  - Blink pattern
  - Head motion dynamics
  - Lip-sync coordination
  - Facial geometry landmarks
"""

import numpy as np
from dataclasses import dataclass, asdict
from typing import List


@dataclass
class UserBaseline:
    user_id: str
    rppg_vector: List[float]
    blink_pattern: dict        # {"avg_rate": float, "variance": float, "rhythm": list}
    head_motion_vector: List[float]
    lip_sync_vector: List[float]
    face_geometry: List[float]
    version: int = 1


class BaselineBuilder:
    """
    Aggregates signal extractors over enrollment frames
    and produces a UserBaseline.
    """

    def __init__(self, rppg_extractor, blink_detector, head_motion_tracker, lip_sync_analyzer):
        self.rppg = rppg_extractor
        self.blink = blink_detector
        self.head_motion = head_motion_tracker
        self.lip_sync = lip_sync_analyzer

    def build(self, user_id: str, enrollment_frames: list, audio_chunks: list) -> UserBaseline:
        """
        Args:
            user_id: Unique user identifier.
            enrollment_frames: List of BGR numpy arrays (webcam frames).
            audio_chunks: Corresponding audio segments for lip-sync.

        Returns:
            UserBaseline ready for database storage.
        """
        rppg_vec = self.rppg.extract(enrollment_frames)
        blink_pat = self.blink.analyze(enrollment_frames)
        head_vec = self.head_motion.analyze(enrollment_frames)
        lip_vec = self.lip_sync.analyze(enrollment_frames, audio_chunks)
        face_geo = self._extract_face_geometry(enrollment_frames)

        return UserBaseline(
            user_id=user_id,
            rppg_vector=rppg_vec.tolist(),
            blink_pattern=blink_pat,
            head_motion_vector=head_vec.tolist(),
            lip_sync_vector=lip_vec.tolist(),
            face_geometry=face_geo.tolist(),
        )

    def _extract_face_geometry(self, frames: list) -> np.ndarray:
        """
        Compute mean pairwise landmark distances across enrollment frames.
        Serves as a facial geometry fingerprint.
        """
        # TODO: integrate MediaPipe Face Mesh landmark extraction
        raise NotImplementedError("Implement with MediaPipe Face Mesh")


class AnomalyScorer:
    """
    Compares live signals against a stored baseline using cosine similarity.
    Returns a suspicion score in [0.0, 1.0].
    """

    def score(self, live_signals: dict, baseline: UserBaseline) -> float:
        """
        Args:
            live_signals: Dict with keys matching baseline fields.
            baseline: Stored UserBaseline for this user.

        Returns:
            suspicion_score: 0.0 = identical to baseline, 1.0 = maximum deviation.
        """
        scores = []

        for key in ["rppg_vector", "head_motion_vector", "lip_sync_vector", "face_geometry"]:
            live_vec = np.array(live_signals[key])
            base_vec = np.array(getattr(baseline, key))
            cosine_sim = self._cosine_similarity(live_vec, base_vec)
            scores.append(1.0 - cosine_sim)  # deviation = 1 - similarity

        return float(np.mean(scores))

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)
