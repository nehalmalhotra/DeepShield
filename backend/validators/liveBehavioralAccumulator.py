"""In-memory rolling behavioural observation accumulator for live calls."""

import math
import os
import threading
from collections import deque

from validators.behavioralFeatures import (
    BehavioralFeatureExtractor,
    BEHAVIORAL_CLOSED_EAR_THRESHOLD,
    BEHAVIORAL_OPEN_EAR_THRESHOLD,
)


def _read_positive_float(name, default):
    value = os.getenv(name)
    if value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number <= 0:
        raise RuntimeError(f"{name} must be positive")
    return number


LIVE_BEHAVIORAL_WINDOW_MS = _read_positive_float(
    "LIVE_BEHAVIORAL_WINDOW_MS", 7000.0
)
LIVE_BEHAVIORAL_MAX_FRAME_GAP_MS = _read_positive_float(
    "LIVE_BEHAVIORAL_MAX_FRAME_GAP_MS", 1500.0
)
try:
    LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES = int(
        os.getenv("LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES", "10000")
    )
except (TypeError, ValueError, OverflowError) as exc:
    raise RuntimeError(
        "LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES must be an integer"
    ) from exc
if LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES < 100:
    raise RuntimeError("LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES must be at least 100")


class LiveBehavioralAccumulator:
    """Thread-safe, call-local rolling behavioural observations."""

    def __init__(
        self,
        window_ms=LIVE_BEHAVIORAL_WINDOW_MS,
        max_frame_gap_ms=LIVE_BEHAVIORAL_MAX_FRAME_GAP_MS,
        closed_ear_threshold=BEHAVIORAL_CLOSED_EAR_THRESHOLD,
        open_ear_threshold=BEHAVIORAL_OPEN_EAR_THRESHOLD,
    ):
        window_ms = float(window_ms)
        max_frame_gap_ms = float(max_frame_gap_ms)
        if not math.isfinite(window_ms) or window_ms <= 0:
            raise ValueError("invalid_live_window")
        if not math.isfinite(max_frame_gap_ms) or max_frame_gap_ms <= 0:
            raise ValueError("invalid_live_max_frame_gap")

        self.window_ms = window_ms
        self.max_frame_gap_ms = max_frame_gap_ms
        self.lock = threading.RLock()
        self.extractor = BehavioralFeatureExtractor(
            closed_ear_threshold=closed_ear_threshold,
            open_ear_threshold=open_ear_threshold,
            max_frame_gap_ms=max_frame_gap_ms,
            minimum_window_ms=min(window_ms, 1000.0),
        )
        self.seen_frame_ids = set()
        self.seen_frame_hashes = set()
        self.seen_frame_ids_deque = deque()
        self.seen_frame_hashes_deque = deque()

        self.total_received_frames = 0
        self.valid_frames = 0
        self.invalid_frames = 0
        self.duplicate_frames = 0
        self.completed_blink_cycles = 0
        self.rejection_reasons = {}
        self.last_accepted_monotonic_timestamp_ms = None
        self.observation_duration_ms = 0.0

        self._ear = deque()
        self._mar = deque()
        self._yaw = deque()
        self._pitch = deque()
        self._roll = deque()
        self._blink_durations = deque()
        self._blink_intervals = deque()
        self._frequency_windows = {}
        # (timestamp, outcome) for every timestamped frame, so quality ratios
        # can be judged over the rolling window instead of since track start.
        self._frame_outcomes = deque()
        self._latest_outcome_timestamp = None

    def _remember(self, frame_id, frame_hash):
        if isinstance(frame_id, str) and frame_id:
            if frame_id not in self.seen_frame_ids:
                self.seen_frame_ids.add(frame_id)
                self.seen_frame_ids_deque.append(frame_id)
        if isinstance(frame_hash, str) and frame_hash:
            if frame_hash not in self.seen_frame_hashes:
                self.seen_frame_hashes.add(frame_hash)
                self.seen_frame_hashes_deque.append(frame_hash)

        while len(self.seen_frame_ids) > LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES:
            old = self.seen_frame_ids_deque.popleft()
            self.seen_frame_ids.discard(old)
        while len(self.seen_frame_hashes) > LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES:
            old = self.seen_frame_hashes_deque.popleft()
            self.seen_frame_hashes.discard(old)

    def _reject(self, timestamp, reason):
        self.invalid_frames += 1
        self._record_outcome(timestamp, "invalid")
        self.rejection_reasons[reason] = (
            self.rejection_reasons.get(reason, 0) + 1
        )
        self.extractor._reset_window()
        return {
            "frame_quality_status": "invalid",
            "quality": {"valid": False, "reasons": (reason,)},
            "ear": None,
            "mar": None,
            "head_pose": None,
            "blink_event": None,
            "blink_count": 0,
            "timestamp_ms": timestamp,
            "observation_window_ms": 0.0,
            "blink_frequency_per_minute": None,
        }

    def _duplicate(self, timestamp, reason, frame_id, frame_hash):
        self.duplicate_frames += 1
        self._record_outcome(timestamp, "duplicate")
        self.rejection_reasons[reason] = (
            self.rejection_reasons.get(reason, 0) + 1
        )
        self._remember(frame_id, frame_hash)
        return {
            "frame_quality_status": "duplicate",
            "quality": {"valid": False, "reasons": (reason,)},
            "ear": None,
            "mar": None,
            "head_pose": None,
            "blink_event": None,
            "blink_count": 0,
            "timestamp_ms": timestamp,
            "observation_window_ms": 0.0,
            "blink_frequency_per_minute": None,
        }

    def _expire(self, latest_timestamp):
        cutoff = latest_timestamp - self.window_ms
        for values in (
            self._ear,
            self._mar,
            self._yaw,
            self._pitch,
            self._roll,
            self._blink_durations,
            self._blink_intervals,
        ):
            while values and values[0][0] < cutoff:
                values.popleft()
        for frequency_timestamp in list(self._frequency_windows):
            if frequency_timestamp < cutoff:
                del self._frequency_windows[frequency_timestamp]
        if self._ear:
            earliest = self._ear[0][0]
            self.observation_duration_ms = max(
                0.0,
                latest_timestamp - earliest,
            )
        else:
            self.observation_duration_ms = 0.0

    def _record_outcome(self, timestamp, outcome):
        if timestamp is None or not math.isfinite(timestamp):
            return
        if (
            self._latest_outcome_timestamp is None
            or timestamp > self._latest_outcome_timestamp
        ):
            self._latest_outcome_timestamp = timestamp
        self._frame_outcomes.append((timestamp, outcome))
        self._expire_outcomes()

    def _expire_outcomes(self):
        if self._latest_outcome_timestamp is None:
            return
        cutoff = self._latest_outcome_timestamp - self.window_ms
        while self._frame_outcomes and self._frame_outcomes[0][0] < cutoff:
            self._frame_outcomes.popleft()

    def _window_counts(self):
        self._expire_outcomes()
        counts = {"valid": 0, "invalid": 0, "duplicate": 0}
        for _timestamp, outcome in self._frame_outcomes:
            counts[outcome] += 1
        return {
            "window_received_frames": len(self._frame_outcomes),
            "window_valid_frames": counts["valid"],
            "window_invalid_frames": counts["invalid"],
            "window_duplicate_frames": counts["duplicate"],
        }

    @staticmethod
    def _append(values, timestamp, value):
        number = None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            number = None
        if number is not None and math.isfinite(number):
            values.append((timestamp, number))

    def process(
        self,
        landmarks,
        monotonic_timestamp_ms,
        frame_id=None,
        frame_sequence_index=None,
        frame_hash=None,
    ):
        """Process one frame and return an observation plus quality metadata."""
        with self.lock:
            self.total_received_frames += 1

            try:
                timestamp = float(monotonic_timestamp_ms)
            except (TypeError, ValueError, OverflowError):
                timestamp = None

            if timestamp is None or not math.isfinite(timestamp):
                if isinstance(frame_id, str) and frame_id:
                    self._remember(frame_id, frame_hash)
                return self._reject(None, "invalid_timestamp")

            if (
                isinstance(frame_id, str)
                and frame_id
                and frame_id in self.seen_frame_ids
            ):
                return self._duplicate(
                    timestamp,
                    "duplicate_frame_id",
                    frame_id,
                    frame_hash,
                )

            if (
                isinstance(frame_hash, str)
                and frame_hash
                and frame_hash in self.seen_frame_hashes
            ):
                return self._duplicate(
                    timestamp,
                    "duplicate_frame_content",
                    frame_id,
                    frame_hash,
                )

            if (
                self.last_accepted_monotonic_timestamp_ms is not None
                and timestamp <= self.last_accepted_monotonic_timestamp_ms
            ):
                self._remember(frame_id, frame_hash)
                return self._reject(timestamp, "non_monotonic_timestamp")

            if (
                self.last_accepted_monotonic_timestamp_ms is not None
                and timestamp
                - self.last_accepted_monotonic_timestamp_ms
                > self.max_frame_gap_ms
            ):
                self._remember(frame_id, frame_hash)
                self._reject(timestamp, "excessive_timestamp_gap")
                self.last_accepted_monotonic_timestamp_ms = timestamp
                self.extractor._reset_window()
                return {
                    "frame_quality_status": "invalid",
                    "quality": {
                        "valid": False,
                        "reasons": ("excessive_timestamp_gap",),
                    },
                    "ear": None,
                    "mar": None,
                    "head_pose": None,
                    "blink_event": None,
                    "blink_count": 0,
                    "timestamp_ms": timestamp,
                    "observation_window_ms": 0.0,
                    "blink_frequency_per_minute": None,
                }

            self._remember(frame_id, frame_hash)
            features = self.extractor.process(landmarks, timestamp)
            quality = features["quality"]

            if not quality["valid"]:
                self.invalid_frames += 1
                self._record_outcome(timestamp, "invalid")
                for reason in quality["reasons"]:
                    self.rejection_reasons[str(reason)] = (
                        self.rejection_reasons.get(str(reason), 0) + 1
                    )
                self.last_accepted_monotonic_timestamp_ms = None
                self.observation_duration_ms = 0.0
                self._ear.clear()
                self._mar.clear()
                self._yaw.clear()
                self._pitch.clear()
                self._roll.clear()
                return {
                    **features,
                    "frame_quality_status": "invalid",
                    "frame_sequence_index": frame_sequence_index,
                }

            previous_timestamp = self.last_accepted_monotonic_timestamp_ms
            self.valid_frames += 1
            self._record_outcome(timestamp, "valid")
            self.last_accepted_monotonic_timestamp_ms = timestamp
            if previous_timestamp is not None:
                delta = timestamp - previous_timestamp
                if 0 < delta <= self.max_frame_gap_ms:
                    self.observation_duration_ms += delta

            self._append(self._ear, timestamp, features["ear"])
            self._append(self._mar, timestamp, features["mar"])
            if isinstance(features["head_pose"], dict):
                self._append(
                    self._yaw,
                    timestamp,
                    features["head_pose"].get("yaw"),
                )
                self._append(
                    self._pitch,
                    timestamp,
                    features["head_pose"].get("pitch"),
                )
                self._append(
                    self._roll,
                    timestamp,
                    features["head_pose"].get("roll_degrees"),
                )

            blink_event = features["blink_event"]
            if isinstance(blink_event, dict):
                self.completed_blink_cycles += 1
                self._append(
                    self._blink_durations,
                    timestamp,
                    blink_event.get("duration_ms"),
                )
                self._append(
                    self._blink_intervals,
                    timestamp,
                    blink_event.get("inter_blink_interval_ms"),
                )

            frequency = features["blink_frequency_per_minute"]
            window_start = features["observation_window_ms"]
            if frequency is not None and math.isfinite(float(frequency)):
                key = float(timestamp)
                if (
                    isinstance(window_start, (int, float))
                    and math.isfinite(float(window_start))
                    and float(window_start) >= min(
                        self.window_ms, 1000.0
                    )
                ):
                    self._frequency_windows[key] = float(frequency)

            self._expire(timestamp)
            return {
                **features,
                "frame_quality_status": "valid",
                "frame_sequence_index": frame_sequence_index,
            }

    def snapshot(self):
        """Return only derived live values and quality metadata."""
        with self.lock:
            latest = self.last_accepted_monotonic_timestamp_ms
            if latest is not None:
                self._expire(latest)

            ear = [value for _timestamp, value in self._ear]
            mar = [value for _timestamp, value in self._mar]
            yaw = [value for _timestamp, value in self._yaw]
            pitch = [value for _timestamp, value in self._pitch]
            roll = [value for _timestamp, value in self._roll]
            blink_durations = [
                value for _timestamp, value in self._blink_durations
            ]
            blink_intervals = [
                value for _timestamp, value in self._blink_intervals
            ]
            frequencies = [
                value
                for _timestamp, value in sorted(
                    self._frequency_windows.items()
                )
            ]

            quality = {
                "total_received_frames": self.total_received_frames,
                "valid_frames": self.valid_frames,
                "invalid_frames": self.invalid_frames,
                "duplicate_frames": self.duplicate_frames,
                "observation_duration_ms": self.observation_duration_ms,
                "valid_observation_window_ms": self.observation_duration_ms,
                "completed_blink_cycles": self.completed_blink_cycles,
                "frame_quality_rejection_reasons": dict(
                    self.rejection_reasons
                ),
                **self._window_counts(),
            }
            live_features = {
                "ear": ear,
                "mar": mar,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "blink": {
                    "completed_blink_count": self.completed_blink_cycles,
                    "duration_ms": blink_durations,
                    "inter_blink_interval_ms": blink_intervals,
                    "frequency_per_minute": frequencies,
                },
            }
            return {
                "live_features": live_features,
                "quality": quality,
            }
