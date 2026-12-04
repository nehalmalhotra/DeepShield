from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import statistics
import os
import time
from typing import TYPE_CHECKING, Awaitable, Callable, Mapping

import numpy as np

import cv_engine

from .config import GenConViTConfig
from .schemas import (
    DeepfakeInferenceResult,
    InferenceErrorCode,
    InferenceStatus,
)

if TYPE_CHECKING:
    from .service import DeepfakeInferenceService


LOGGER = logging.getLogger(__name__)

UNAVAILABLE = "UNAVAILABLE"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
PROCESSING = "PROCESSING"
PRELIMINARY_SIGNAL = "PRELIMINARY_SIGNAL"
_PUBLIC_STATUSES = {
    UNAVAILABLE,
    INSUFFICIENT_DATA,
    PROCESSING,
    PRELIMINARY_SIGNAL,
}

ParticipantChanged = Callable[[str, str], Awaitable[None]]
AllParticipantsChanged = Callable[[], Awaitable[None]]


@dataclass(frozen=True)
class DeepfakeWorkerSettings:
    enabled: bool = False
    allow_cpu: bool = False
    sample_interval_seconds: float = 3.0
    queue_capacity: int = 8
    max_inferences_per_second: int = 4
    observation_window_size: int = 5
    minimum_observations: int = 3
    maximum_observation_age_seconds: float = 30.0
    maximum_job_age_seconds: float = 12.0

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "DeepfakeWorkerSettings":
        values = os.environ if environ is None else environ

        def boolean(name: str, default: bool) -> bool:
            value = values.get(name)
            if value is None:
                return default
            lowered = value.strip().lower()
            if lowered not in {"true", "false"}:
                raise ValueError(f"{name} must be 'true' or 'false'")
            return lowered == "true"

        def integer(name: str, default: int, low: int, high: int) -> int:
            try:
                value = int(values.get(name, str(default)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        def number(name: str, default: float, low: float, high: float) -> float:
            try:
                value = float(values.get(name, str(default)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a number") from exc
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        window_size = integer(
            "DEEPSHIELD_GENCONVIT_OBSERVATION_WINDOW_SIZE", 5, 1, 16
        )
        minimum_observations = integer(
            "DEEPSHIELD_GENCONVIT_MIN_OBSERVATIONS", 3, 1, window_size
        )
        return cls(
            enabled=boolean("DEEPSHIELD_GENCONVIT_ENABLED", False),
            allow_cpu=boolean("DEEPSHIELD_GENCONVIT_ALLOW_CPU", False),
            sample_interval_seconds=number(
                "DEEPSHIELD_GENCONVIT_SAMPLE_INTERVAL_SECONDS", 3.0, 2.0, 4.0
            ),
            queue_capacity=integer(
                "DEEPSHIELD_GENCONVIT_QUEUE_CAPACITY", 8, 1, 32
            ),
            max_inferences_per_second=integer(
                "DEEPSHIELD_GENCONVIT_MAX_INFERENCES_PER_SECOND", 4, 1, 8
            ),
            observation_window_size=window_size,
            minimum_observations=minimum_observations,
            maximum_observation_age_seconds=number(
                "DEEPSHIELD_GENCONVIT_MAX_OBSERVATION_AGE_SECONDS",
                30.0,
                10.0,
                120.0,
            ),
            maximum_job_age_seconds=number(
                "DEEPSHIELD_GENCONVIT_MAX_JOB_AGE_SECONDS", 12.0, 1.0, 60.0
            ),
        )


@dataclass
class _Observation:
    raw_logits: tuple[float, float]
    observed_at: str
    monotonic_time: float
    track_sid: str


@dataclass
class _ParticipantState:
    track_sid: str
    observations: deque[_Observation]
    dropped_observations: int = 0
    invalid_observations: int = 0


@dataclass
class _InferenceJob:
    room_id: str
    participant_identity: str
    track_sid: str
    frame_id: str
    enqueued_monotonic: float
    observed_at: str
    face_crop_rgb: np.ndarray | None
    frame_bgr: np.ndarray | None = None
    landmarks: list | None = None
    # Log-only: frame / face size and sharpness from the monitor's gate.
    quality: dict | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.room_id, self.participant_identity, self.track_sid)


def _real_share(raw_logits: tuple[float, float]) -> float:
    """Softmax share of class 1 (REAL) from (fake, real) logits."""
    fake_logit, real_logit = raw_logits
    peak = max(fake_logit, real_logit)
    fake = math.exp(fake_logit - peak)
    real = math.exp(real_logit - peak)
    return real / (fake + real)


class DeepfakeInferenceWorker:
    """Single-consumer, bounded scheduler for server-approved LiveKit crops."""

    def __init__(
        self,
        *,
        settings: DeepfakeWorkerSettings | None = None,
        inference_service: DeepfakeInferenceService | None = None,
        model_config: GenConViTConfig | None = None,
        on_participant_changed: ParticipantChanged | None = None,
        on_all_participants_changed: AllParticipantsChanged | None = None,
    ) -> None:
        self.configuration_error: Exception | None = None
        try:
            self.settings = settings or DeepfakeWorkerSettings.from_env()
        except ValueError as exc:
            self.settings = DeepfakeWorkerSettings()
            self.configuration_error = exc
            LOGGER.error("Invalid GenConViT worker configuration (%s)", exc)

        self.model_config = model_config
        self.inference_service = inference_service
        if self.settings.enabled and self.inference_service is None:
            try:
                from .service import DeepfakeInferenceService

                self.model_config = self.model_config or GenConViTConfig.from_env()
                self.inference_service = DeepfakeInferenceService(self.model_config)
            except Exception as exc:
                self.configuration_error = exc
                LOGGER.error(
                    "GenConViT configuration is unavailable (%s)",
                    type(exc).__name__,
                )

        if not self.settings.enabled:
            # Otherwise "Model unavailable" leaves no trace in the startup log.
            LOGGER.warning(
                "GenConViT worker disabled: DEEPSHIELD_GENCONVIT_ENABLED is not "
                "'true'; the visual deepfake signal is unavailable."
            )

        self._on_participant_changed = on_participant_changed
        self._on_all_participants_changed = on_all_participants_changed
        self._queue: asyncio.Queue[_InferenceJob] = asyncio.Queue(
            maxsize=self.settings.queue_capacity
        )
        self._queue_event = asyncio.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="deepshield-genconvit",
        )
        self._task: asyncio.Task | None = None
        self._closing = False
        self._stopping = False
        self._startup_attempted = False
        self._model_ready = False
        self._global_status = (
            PROCESSING
            if self.settings.enabled and self.configuration_error is None
            else UNAVAILABLE
        )
        self._active_tracks: dict[tuple[str, str], str] = {}
        self._states: dict[tuple[str, str], _ParticipantState] = {}
        self._last_sample_attempt: dict[tuple[str, str], float] = {}
        self._pending_keys: set[tuple[str, str, str]] = set()
        self._global_submissions: deque[float] = deque()
        self._recent_frame_ids: OrderedDict[
            tuple[str, str, str, str], float
        ] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled and self.configuration_error is None

    async def start(self) -> None:
        if not self.enabled or self._closing:
            return
        if self._startup_attempted:
            return
        self._startup_attempted = True
        if self.inference_service is None:
            self._global_status = UNAVAILABLE
            await self._notify_all()
            return
        self._stopping = False
        self._task = asyncio.create_task(
            self._run(), name="deepshield-genconvit-worker"
        )

    def register_track(
        self, room_id: str, participant_identity: str, track_sid: str
    ) -> None:
        self.clear_participant(room_id, participant_identity)
        key = (room_id, participant_identity)
        self._active_tracks[key] = track_sid
        self._states[key] = _ParticipantState(
            track_sid=track_sid,
            observations=deque(maxlen=self.settings.observation_window_size),
        )

    def clear_track(
        self, room_id: str, participant_identity: str, track_sid: str
    ) -> None:
        key = (room_id, participant_identity)
        if self._active_tracks.get(key) != track_sid:
            return
        self._active_tracks.pop(key, None)
        self._states.pop(key, None)
        self._last_sample_attempt.pop(key, None)
        self._remove_recent_frame_ids(room_id, participant_identity, track_sid)
        self._discard_queued_jobs(
            lambda job: job.room_id == room_id
            and job.participant_identity == participant_identity
            and job.track_sid == track_sid
        )
        self._pending_keys.discard((room_id, participant_identity, track_sid))

    def clear_participant(self, room_id: str, participant_identity: str) -> None:
        key = (room_id, participant_identity)
        track_sid = self._active_tracks.pop(key, None)
        self._states.pop(key, None)
        self._last_sample_attempt.pop(key, None)
        self._remove_recent_frame_ids(room_id, participant_identity)
        self._discard_queued_jobs(
            lambda job: job.room_id == room_id
            and job.participant_identity == participant_identity
        )
        if track_sid is not None:
            self._pending_keys.discard((room_id, participant_identity, track_sid))

    def clear_room(self, room_id: str) -> None:
        identities = {
            identity
            for candidate_room, identity in self._active_tracks
            if candidate_room == room_id
        }
        identities.update(
            identity
            for candidate_room, identity in self._states
            if candidate_room == room_id
        )
        for identity in identities:
            self.clear_participant(room_id, identity)

    def should_sample(
        self, room_id: str, participant_identity: str, track_sid: str
    ) -> bool:
        if not self.enabled or self._global_status == UNAVAILABLE:
            return False
        participant_key = (room_id, participant_identity)
        if self._active_tracks.get(participant_key) != track_sid:
            return False
        if (room_id, participant_identity, track_sid) in self._pending_keys:
            return False
        now = time.monotonic()
        previous = self._last_sample_attempt.get(participant_key)
        return (
            previous is None
            or now - previous >= self.settings.sample_interval_seconds
        )

    def record_invalid_observation(
        self, room_id: str, participant_identity: str, track_sid: str
    ) -> None:
        participant_key = (room_id, participant_identity)
        state = self._states.get(participant_key)
        if (
            state is None
            or state.track_sid != track_sid
            or not self.should_sample(room_id, participant_identity, track_sid)
        ):
            return
        self._last_sample_attempt[participant_key] = time.monotonic()
        state.invalid_observations += 1

    def record_dropped_observation(
        self, room_id: str, participant_identity: str, track_sid: str
    ) -> None:
        participant_key = (room_id, participant_identity)
        state = self._states.get(participant_key)
        if (
            state is None
            or state.track_sid != track_sid
            or not self.should_sample(room_id, participant_identity, track_sid)
        ):
            return
        self._last_sample_attempt[participant_key] = time.monotonic()
        state.dropped_observations += 1

    def submit(
        self,
        room_id: str,
        participant_identity: str,
        track_sid: str,
        frame_id: str,
        face_crop_rgb: np.ndarray,
    ) -> bool:
        return self._submit_job(
            room_id,
            participant_identity,
            track_sid,
            frame_id,
            face_crop_rgb=face_crop_rgb,
        )

    def submit_face_landmarks(
        self,
        room_id: str,
        participant_identity: str,
        track_sid: str,
        frame_id: str,
        frame_bgr: np.ndarray,
        landmarks: list,
        quality: dict | None = None,
    ) -> bool:
        return self._submit_job(
            room_id,
            participant_identity,
            track_sid,
            frame_id,
            frame_bgr=frame_bgr,
            landmarks=landmarks,
            quality=quality,
        )

    def _submit_job(
        self,
        room_id: str,
        participant_identity: str,
        track_sid: str,
        frame_id: str,
        *,
        face_crop_rgb: np.ndarray | None = None,
        frame_bgr: np.ndarray | None = None,
        landmarks: list | None = None,
        quality: dict | None = None,
    ) -> bool:
        if not self.should_sample(room_id, participant_identity, track_sid):
            return False

        participant_key = (room_id, participant_identity)
        state = self._states.get(participant_key)
        if state is None or state.track_sid != track_sid:
            return False

        now = time.monotonic()
        self._last_sample_attempt[participant_key] = now
        valid_crop = (
            isinstance(face_crop_rgb, np.ndarray)
            and face_crop_rgb.ndim == 3
            and face_crop_rgb.shape[2] == 3
            and face_crop_rgb.shape[0] > 0
            and face_crop_rgb.shape[1] > 0
            and max(face_crop_rgb.shape[:2]) <= 4096
            and face_crop_rgb.dtype == np.uint8
        )
        valid_frame = (
            isinstance(frame_bgr, np.ndarray)
            and frame_bgr.ndim == 3
            and frame_bgr.shape[2] == 3
            and frame_bgr.shape[0] > 1
            and frame_bgr.shape[1] > 1
            and frame_bgr.shape[0] * frame_bgr.shape[1] <= 2_073_600
            and frame_bgr.dtype == np.uint8
            and isinstance(landmarks, list)
            and 1 <= len(landmarks) <= 512
        )
        if (
            not isinstance(frame_id, str)
            or not frame_id
            or len(frame_id) > 256
            or not (valid_crop ^ valid_frame)
        ):
            state.invalid_observations += 1
            return False

        frame_key = (room_id, participant_identity, track_sid, frame_id)
        self._prune_recent_frame_ids(now)
        if frame_key in self._recent_frame_ids:
            state.dropped_observations += 1
            return False
        self._recent_frame_ids[frame_key] = now
        while len(self._recent_frame_ids) > 256:
            self._recent_frame_ids.popitem(last=False)

        while (
            self._global_submissions
            and now - self._global_submissions[0] >= 1.0
        ):
            self._global_submissions.popleft()
        if len(self._global_submissions) >= self.settings.max_inferences_per_second:
            state.dropped_observations += 1
            return False
        if self._queue.full():
            state.dropped_observations += 1
            return False

        self._global_submissions.append(now)
        job = _InferenceJob(
            room_id=room_id,
            participant_identity=participant_identity,
            track_sid=track_sid,
            frame_id=frame_id,
            enqueued_monotonic=now,
            observed_at=datetime.now(timezone.utc).isoformat(),
            face_crop_rgb=(
                np.array(face_crop_rgb, copy=True) if valid_crop else None
            ),
            frame_bgr=frame_bgr if valid_frame else None,
            landmarks=landmarks if valid_frame else None,
            quality=dict(quality) if isinstance(quality, dict) else None,
        )
        self._queue.put_nowait(job)
        self._pending_keys.add(job.key)
        self._queue_event.set()
        return True

    def snapshot(self, room_id: str, participant_identity: str) -> dict:
        participant_key = (room_id, participant_identity)
        state = self._states.get(participant_key)
        now = time.monotonic()
        if state is not None:
            self._prune_observations(state, now)
        valid_observations = len(state.observations) if state else 0
        pending = (
            state is not None
            and (room_id, participant_identity, state.track_sid)
            in self._pending_keys
        )

        if self._global_status == UNAVAILABLE:
            status = UNAVAILABLE
        elif self._global_status == PROCESSING or pending:
            status = PROCESSING
        elif valid_observations >= self.settings.minimum_observations:
            status = PRELIMINARY_SIGNAL
        else:
            status = INSUFFICIENT_DATA

        last_observation_at = (
            state.observations[-1].observed_at
            if state is not None and state.observations
            else None
        )
        return {
            "status": status if status in _PUBLIC_STATUSES else UNAVAILABLE,
            "model_available": self._model_ready,
            "valid_observations": valid_observations,
            "minimum_observations": self.settings.minimum_observations,
            "last_observation_at": last_observation_at,
            "maximum_age_seconds": (
                self.settings.maximum_observation_age_seconds
            ),
            "queue_saturated": self._queue.full(),
            "dropped_observations": (
                state.dropped_observations if state is not None else 0
            ),
            "invalid_observations": (
                state.invalid_observations if state is not None else 0
            ),
            "interpretation": "uncalibrated",
        }

    def advisory_consistency(
        self, room_id: str, participant_identity: str
    ) -> float | None:
        """Server-internal advisory value for verification fusion, or None.

        Median softmax share of class 1 (REAL, per the pinned upstream
        pred_func.py) over the fresh observation window. Uncalibrated: it is
        never published, and it is None until the model is ready and the
        minimum number of fresh observations exists.
        """
        if not self._model_ready or self._global_status == UNAVAILABLE:
            return None
        state = self._states.get((room_id, participant_identity))
        if state is None:
            return None
        self._prune_observations(state, time.monotonic())
        if len(state.observations) < self.settings.minimum_observations:
            return None
        # Median, not mean: one compressed or mid-blink frame that reads as
        # "fake" no longer drags a genuine participant down; a real fake,
        # which reads low on most frames, still does.
        return statistics.median(
            _real_share(observation.raw_logits) for observation in state.observations
        )

    def _log_score(self, job: _InferenceJob, state: _ParticipantState) -> None:
        """GENCONVIT_SCORE: this frame's REAL share, the median over the
        fresh window, and the input it came from, per participant."""
        quality = job.quality or {}

        def size(value):
            return (
                f"{value[0]}x{value[1]}"
                if isinstance(value, (tuple, list)) and len(value) == 2
                else "N/A"
            )

        sharpness = quality.get("sharpness")
        shares = [_real_share(o.raw_logits) for o in state.observations]
        LOGGER.info(
            "GENCONVIT_SCORE room=%s participant=%s real_share=%.3f "
            "median=%.3f observations=%d frame=%s face=%s sharpness=%s "
            "skipped_before=%s",
            job.room_id,
            job.participant_identity,
            shares[-1],
            statistics.median(shares),
            len(shares),
            size(quality.get("frame")),
            size(quality.get("face")),
            f"{sharpness:.1f}" if isinstance(sharpness, (int, float)) else "N/A",
            quality.get("skipped_before", "N/A"),
        )

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stopping = True
        self._discard_queued_jobs(lambda _job: True)
        self._queue_event.set()
        if self._task is not None and not self._task.done():
            await self._task
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._active_tracks.clear()
        self._states.clear()
        self._pending_keys.clear()

    def _initialize_model(self) -> None:
        import torch

        config = getattr(self.inference_service, "config", self.model_config)
        device = getattr(config, "device", "auto")
        cuda_available = torch.cuda.is_available()
        if device == "cuda" and not cuda_available:
            raise RuntimeError(
                "CUDA was requested but is unavailable"
            )
        if device == "auto" and not cuda_available and not self.settings.allow_cpu:
            raise RuntimeError(
                "CUDA is unavailable; CPU inference requires explicit configuration "
                "(DEEPSHIELD_GENCONVIT_DEVICE=cpu or DEEPSHIELD_GENCONVIT_ALLOW_CPU=true)"
            )
        self.inference_service.initialize()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._executor, self._initialize_model)
        except Exception as exc:
            self._global_status = UNAVAILABLE
            self._model_ready = False
            self._discard_queued_jobs(lambda _job: True)
            cause = exc.__cause__
            LOGGER.error(
                "GenConViT worker initialization failed (%s: %s)%s",
                type(exc).__name__,
                exc,
                f"; caused by {type(cause).__name__}: {cause}" if cause else "",
            )
            await self._notify_all()
            return

        self._model_ready = True
        self._global_status = INSUFFICIENT_DATA
        await self._notify_all()

        while not self._stopping:
            if self._queue.empty():
                self._queue_event.clear()
                if self._queue.empty() and not self._stopping:
                    await self._queue_event.wait()
                continue
            job = self._queue.get_nowait()
            await self._process_job(loop, job)

    async def _process_job(
        self, loop: asyncio.AbstractEventLoop, job: _InferenceJob
    ) -> None:
        participant_key = (job.room_id, job.participant_identity)
        state = self._states.get(participant_key)
        try:
            if not self._job_is_current(job):
                return
            if time.monotonic() - job.enqueued_monotonic > (
                self.settings.maximum_job_age_seconds
            ):
                if state is not None:
                    state.dropped_observations += 1
                return
            await self._notify_participant(job.room_id, job.participant_identity)
            if not self._job_is_current(job):
                return

            try:
                result = await loop.run_in_executor(
                    self._executor,
                    self._infer_job,
                    job,
                )
            except Exception as exc:
                if self._job_is_current(job) or self._is_model_wide_inference_failure(
                    exc
                ):
                    self._mark_unavailable(exc)
                else:
                    LOGGER.warning(
                        "Discarded stale GenConViT inference failure (%s)",
                        type(exc).__name__,
                    )
                return

            if not isinstance(result, DeepfakeInferenceResult):
                self._mark_unavailable(
                    ValueError("model returned an invalid inference result")
                )
                return
            if result.status is InferenceStatus.UNAVAILABLE:
                self._mark_unavailable(
                    RuntimeError("model inference returned unavailable")
                )
                return

            if result.status is InferenceStatus.AVAILABLE:
                logits = result.raw_logits
                if (
                    not isinstance(logits, tuple)
                    or len(logits) != 2
                    or not all(
                        isinstance(value, (int, float))
                        and math.isfinite(value)
                        for value in logits
                    )
                ):
                    self._mark_unavailable(
                        ValueError("model returned invalid raw logits")
                    )
                    return
            elif result.status is not InferenceStatus.INSUFFICIENT_DATA:
                self._mark_unavailable(
                    ValueError("model returned an invalid inference status")
                )
                return

            if not self._job_is_current(job):
                return
            state = self._states.get(participant_key)
            if state is None or state.track_sid != job.track_sid:
                return
            if result.status is InferenceStatus.AVAILABLE:
                self._prune_observations(state, time.monotonic())
                state.observations.append(
                    _Observation(
                        raw_logits=(float(logits[0]), float(logits[1])),
                        observed_at=job.observed_at,
                        monotonic_time=job.enqueued_monotonic,
                        track_sid=job.track_sid,
                    )
                )
                self._log_score(job, state)
            else:
                state.invalid_observations += 1
        finally:
            job.face_crop_rgb = None
            job.frame_bgr = None
            job.landmarks = None
            self._pending_keys.discard(job.key)
            self._queue.task_done()
            if self._global_status == UNAVAILABLE:
                await self._notify_all()
            else:
                await self._notify_participant(
                    job.room_id,
                    job.participant_identity,
                )

    def _infer_job(self, job: _InferenceJob) -> DeepfakeInferenceResult:
        face_crop_rgb = job.face_crop_rgb
        if face_crop_rgb is None and job.frame_bgr is not None:
            face_crop_rgb = cv_engine.extract_face_crop_rgb(
                job.frame_bgr,
                job.landmarks,
            )
        if face_crop_rgb is None:
            return DeepfakeInferenceResult(
                status=InferenceStatus.INSUFFICIENT_DATA,
                error_code=InferenceErrorCode.INVALID_INPUT,
                message="LiveKit face crop is unusable",
            )
        return self.inference_service.infer(face_crop_rgb)

    def _mark_unavailable(self, error: Exception) -> None:
        self._model_ready = False
        self._global_status = UNAVAILABLE
        self._discard_queued_jobs(lambda _job: True)
        LOGGER.error("GenConViT inference became unavailable (%s)", type(error).__name__)

    @staticmethod
    def _is_model_wide_inference_failure(error: Exception) -> bool:
        import torch

        return isinstance(
            error,
            (MemoryError, torch.cuda.OutOfMemoryError),
        )

    def _job_is_current(self, job: _InferenceJob) -> bool:
        return (
            self._active_tracks.get((job.room_id, job.participant_identity))
            == job.track_sid
        )

    def _prune_observations(
        self, state: _ParticipantState, now: float
    ) -> None:
        while (
            state.observations
            and now - state.observations[0].monotonic_time
            > self.settings.maximum_observation_age_seconds
        ):
            state.observations.popleft()

    def _prune_recent_frame_ids(self, now: float) -> None:
        while self._recent_frame_ids:
            _, timestamp = next(iter(self._recent_frame_ids.items()))
            if now - timestamp <= 30.0:
                break
            self._recent_frame_ids.popitem(last=False)

    def _remove_recent_frame_ids(
        self,
        room_id: str,
        participant_identity: str,
        track_sid: str | None = None,
    ) -> None:
        for key in list(self._recent_frame_ids):
            if (
                key[0] == room_id
                and key[1] == participant_identity
                and (track_sid is None or key[2] == track_sid)
            ):
                self._recent_frame_ids.pop(key, None)

    def _discard_queued_jobs(self, should_discard: Callable[[_InferenceJob], bool]) -> None:
        retained: list[_InferenceJob] = []
        while not self._queue.empty():
            job = self._queue.get_nowait()
            self._queue.task_done()
            if should_discard(job):
                self._pending_keys.discard(job.key)
                job.face_crop_rgb = None
                job.frame_bgr = None
                job.landmarks = None
            else:
                retained.append(job)
        for job in retained:
            self._queue.put_nowait(job)
        if self._queue.empty():
            self._queue_event.clear()

    async def _notify_participant(self, room_id: str, identity: str) -> None:
        callback = self._on_participant_changed
        if callback is None:
            return
        try:
            await callback(room_id, identity)
        except Exception:
            LOGGER.exception("Could not publish GenConViT participant status")

    async def _notify_all(self) -> None:
        callback = self._on_all_participants_changed
        if callback is None:
            return
        try:
            await callback()
        except Exception:
            LOGGER.exception("Could not publish GenConViT availability status")
