import asyncio
from threading import Event, Lock
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cv_engine
from deepfake.schemas import DeepfakeInferenceResult, InferenceStatus
from deepfake.worker import (
    DeepfakeInferenceWorker,
    DeepfakeWorkerSettings,
    INSUFFICIENT_DATA,
    PRELIMINARY_SIGNAL,
    UNAVAILABLE,
)


def _settings(**overrides):
    values = {
        "enabled": True,
        "allow_cpu": True,
        "sample_interval_seconds": 2.0,
        "queue_capacity": 4,
        "max_inferences_per_second": 8,
        "observation_window_size": 3,
        "minimum_observations": 1,
        "maximum_observation_age_seconds": 10.0,
        "maximum_job_age_seconds": 5.0,
    }
    values.update(overrides)
    return DeepfakeWorkerSettings(**values)


def _result():
    return DeepfakeInferenceResult(
        status=InferenceStatus.AVAILABLE,
        raw_logits=(-0.2, 0.4),
    )


async def _wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    assert predicate(), "condition was not met before timeout"


def test_settings_are_disabled_by_default_and_validate_bounds():
    settings = DeepfakeWorkerSettings.from_env({})
    assert settings.enabled is False
    assert settings.sample_interval_seconds == 3.0
    assert settings.queue_capacity == 8
    assert settings.minimum_observations == 3

    try:
        DeepfakeWorkerSettings.from_env({
            "DEEPSHIELD_GENCONVIT_ENABLED": "true",
            "DEEPSHIELD_GENCONVIT_SAMPLE_INTERVAL_SECONDS": "1",
        })
    except ValueError as exc:
        assert "SAMPLE_INTERVAL_SECONDS" in str(exc)
    else:
        raise AssertionError("out-of-range sampling interval was accepted")


def test_worker_serializes_calls_and_returns_only_uncalibrated_metadata():
    class FakeService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.initialize_count = 0
            self.active_calls = 0
            self.maximum_active_calls = 0
            self.lock = Lock()

        def initialize(self):
            self.initialize_count += 1

        def infer(self, _crop):
            with self.lock:
                self.active_calls += 1
                self.maximum_active_calls = max(
                    self.maximum_active_calls,
                    self.active_calls,
                )
            time.sleep(0.02)
            with self.lock:
                self.active_calls -= 1
            return _result()

    async def run():
        service = FakeService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(maximum_observation_age_seconds=0.2),
            inference_service=service,
        )
        await worker.start()
        await worker.start()
        await _wait_until(lambda: worker._model_ready)

        worker.register_track("room-a", "member-a", "track-a")
        worker.register_track("room-b", "member-b", "track-b")
        crop = np.zeros((16, 16, 3), dtype=np.uint8)
        assert worker.submit("room-a", "member-a", "track-a", "frame-a", crop)
        assert worker.submit("room-b", "member-b", "track-b", "frame-b", crop)
        await _wait_until(
            lambda: (
                worker.snapshot("room-a", "member-a")["valid_observations"] == 1
                and worker.snapshot("room-b", "member-b")["valid_observations"] == 1
            )
        )

        snapshot = worker.snapshot("room-a", "member-a")
        assert snapshot["status"] == PRELIMINARY_SIGNAL
        assert snapshot["model_available"] is True
        assert snapshot["interpretation"] == "uncalibrated"
        assert "raw_logits" not in snapshot
        assert "probability" not in snapshot
        assert "verdict" not in snapshot
        assert service.initialize_count == 1
        assert service.maximum_active_calls == 1

        worker.clear_track("room-a", "member-a", "track-a")
        assert worker.snapshot("room-a", "member-a")["status"] == INSUFFICIENT_DATA
        assert worker.snapshot("room-a", "member-a")["valid_observations"] == 0
        await asyncio.sleep(0.21)
        assert worker.snapshot("room-b", "member-b")["status"] == INSUFFICIENT_DATA
        assert worker.snapshot("room-b", "member-b")["valid_observations"] == 0
        await worker.close()

    asyncio.run(run())


def test_face_region_is_cropped_and_converted_on_the_worker_thread():
    class CropService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.received_crop = None

        def initialize(self):
            return None

        def infer(self, face_crop_rgb):
            self.received_crop = face_crop_rgb.copy()
            return _result()

    async def run():
        service = CropService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "track")
        frame_bgr = np.empty((20, 20, 3), dtype=np.uint8)
        frame_bgr[:] = (10, 20, 30)
        landmarks = [
            cv_engine.Point(0.1, 0.1, 0.0),
            cv_engine.Point(0.9, 0.9, 0.0),
        ]
        assert worker.submit_face_landmarks(
            "room",
            "member",
            "track",
            "frame",
            frame_bgr,
            landmarks,
        )
        await _wait_until(
            lambda: worker.snapshot("room", "member")["valid_observations"] == 1
        )
        assert service.received_crop.shape == (20, 20, 3)
        assert service.received_crop[0, 0].tolist() == [30, 20, 10]
        await worker.close()

    asyncio.run(run())


def test_queue_is_bounded_and_reports_dropped_jobs():
    class BlockingService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.inference_count = 0

        def initialize(self):
            return None

        def infer(self, _crop):
            self.inference_count += 1
            self.started.set()
            self.release.wait(timeout=2)
            return _result()

    async def run():
        service = BlockingService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(
                queue_capacity=1,
                maximum_job_age_seconds=0.05,
            ),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        for identity in ("a", "b", "c"):
            worker.register_track("room", identity, f"track-{identity}")

        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "a", "track-a", "frame-a", crop)
        assert await asyncio.to_thread(service.started.wait, 1)
        assert worker.submit("room", "b", "track-b", "frame-b", crop)
        assert not worker.submit("room", "c", "track-c", "frame-c", crop)
        saturated = worker.snapshot("room", "c")
        assert saturated["queue_saturated"] is True
        assert saturated["dropped_observations"] == 1

        await asyncio.sleep(0.06)
        service.release.set()
        await _wait_until(
            lambda: (
                service.inference_count == 1
                and worker.snapshot("room", "b")["dropped_observations"] == 1
                and worker._queue.empty()
            )
        )
        await worker.close()

    asyncio.run(run())


def test_cpu_fallback_requires_explicit_configuration(monkeypatch):
    class FakeService:
        config = SimpleNamespace(device="auto")

        def __init__(self):
            self.initialize_count = 0

        def initialize(self):
            self.initialize_count += 1

        def infer(self, _crop):
            return _result()

    async def run():
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        service = FakeService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(allow_cpu=False),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(
            lambda: worker.snapshot("room", "member")["status"] == UNAVAILABLE
        )
        assert service.initialize_count == 0
        await worker.close()

        cpu_service = FakeService()
        cpu_worker = DeepfakeInferenceWorker(
            settings=_settings(allow_cpu=True),
            inference_service=cpu_service,
        )
        await cpu_worker.start()
        await _wait_until(lambda: cpu_worker._model_ready)
        assert cpu_service.initialize_count == 1
        await cpu_worker.close()

    asyncio.run(run())


def test_missing_model_stays_unavailable_without_a_fake_observation():
    class MissingModelService:
        config = SimpleNamespace(device="cpu")

        def initialize(self):
            raise FileNotFoundError("checkpoint is missing")

        def infer(self, _crop):
            raise AssertionError("an unavailable model must not infer")

    async def run():
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=MissingModelService(),
        )
        worker.register_track("room", "member", "track")
        await worker.start()
        await _wait_until(
            lambda: worker.snapshot("room", "member")["status"] == UNAVAILABLE
        )
        snapshot = worker.snapshot("room", "member")
        assert snapshot["model_available"] is False
        assert snapshot["valid_observations"] == 0
        assert not worker.submit(
            "room",
            "member",
            "track",
            "frame",
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
        await worker.close()

    asyncio.run(run())


def test_stale_track_results_are_discarded_after_replacement():
    class BlockingService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.started = Event()
            self.release = Event()

        def initialize(self):
            return None

        def infer(self, _crop):
            self.started.set()
            self.release.wait(timeout=2)
            return _result()

    async def run():
        service = BlockingService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "old-track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "old-track", "frame", crop)
        assert await asyncio.to_thread(service.started.wait, 1)

        worker.register_track("room", "member", "new-track")
        service.release.set()
        await _wait_until(
            lambda: worker._pending_keys == set()
        )
        snapshot = worker.snapshot("room", "member")
        assert snapshot["valid_observations"] == 0
        assert snapshot["status"] == INSUFFICIENT_DATA
        await worker.close()

    asyncio.run(run())


def test_track_replacement_during_notification_skips_inference():
    class CountingService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.inference_count = 0

        def initialize(self):
            return None

        def infer(self, _crop):
            self.inference_count += 1
            return _result()

    async def run():
        service = CountingService()
        notification_started = asyncio.Event()
        notification_released = asyncio.Event()
        notification_finished = asyncio.Event()
        notification_count = 0

        async def notify(_room, _identity):
            nonlocal notification_count
            notification_count += 1
            if notification_count == 1:
                notification_started.set()
                await notification_released.wait()
            else:
                notification_finished.set()

        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
            on_participant_changed=notify,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "old-track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "old-track", "frame", crop)
        await _wait_until(notification_started.is_set)

        try:
            worker.register_track("room", "member", "new-track")
            notification_released.set()
            await _wait_until(notification_finished.is_set)
            assert service.inference_count == 0
            assert worker.snapshot("room", "member")["model_available"] is True
            assert worker.snapshot("room", "member")["valid_observations"] == 0
        finally:
            notification_released.set()
            await worker.close()

    asyncio.run(run())


def test_participant_departure_during_notification_skips_inference():
    class CountingService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.inference_count = 0

        def initialize(self):
            return None

        def infer(self, _crop):
            self.inference_count += 1
            return _result()

    async def run():
        service = CountingService()
        notification_started = asyncio.Event()
        notification_released = asyncio.Event()
        notification_finished = asyncio.Event()
        notification_count = 0

        async def notify(_room, _identity):
            nonlocal notification_count
            notification_count += 1
            if notification_count == 1:
                notification_started.set()
                await notification_released.wait()
            else:
                notification_finished.set()

        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
            on_participant_changed=notify,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "track", "frame", crop)
        await _wait_until(notification_started.is_set)

        try:
            worker.clear_participant("room", "member")
            notification_released.set()
            await _wait_until(notification_finished.is_set)
            assert service.inference_count == 0
            assert worker.snapshot("room", "member")["model_available"] is True
        finally:
            notification_released.set()
            await worker.close()

    asyncio.run(run())


def test_stale_inference_exception_does_not_disable_worker():
    class BlockingFailureService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.finished = Event()

        def initialize(self):
            return None

        def infer(self, _crop):
            self.started.set()
            try:
                self.release.wait(timeout=2)
                raise RuntimeError("participant inference failed")
            finally:
                self.finished.set()

    async def run():
        service = BlockingFailureService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "old-track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "old-track", "frame", crop)
        assert await asyncio.to_thread(service.started.wait, 1)

        try:
            worker.register_track("room", "member", "new-track")
            service.release.set()
            assert await asyncio.to_thread(service.finished.wait, 1)
            assert worker._model_ready is True
            assert worker.snapshot("room", "member")["status"] == INSUFFICIENT_DATA
        finally:
            service.release.set()
            await worker.close()

    asyncio.run(run())


def test_active_track_inference_exception_marks_worker_unavailable():
    class FailingService:
        config = SimpleNamespace(device="cpu")

        def initialize(self):
            return None

        def infer(self, _crop):
            raise RuntimeError("model inference failed")

    async def run():
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=FailingService(),
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "track", "frame", crop)

        try:
            await _wait_until(
                lambda: worker.snapshot("room", "member")["status"] == UNAVAILABLE
            )
            assert worker.snapshot("room", "member")["model_available"] is False
        finally:
            await worker.close()

    asyncio.run(run())


def test_other_participant_continues_after_stale_job_is_discarded():
    class CountingService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.inference_count = 0

        def initialize(self):
            return None

        def infer(self, _crop):
            self.inference_count += 1
            return _result()

    async def run():
        service = CountingService()
        notification_started = asyncio.Event()
        notification_released = asyncio.Event()

        async def notify(_room, identity):
            if identity == "member-a" and not notification_started.is_set():
                notification_started.set()
                await notification_released.wait()

        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
            on_participant_changed=notify,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member-a", "track-a")
        worker.register_track("room", "member-b", "track-b")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member-a", "track-a", "frame-a", crop)
        await _wait_until(notification_started.is_set)
        assert worker.submit("room", "member-b", "track-b", "frame-b", crop)

        try:
            worker.clear_participant("room", "member-a")
            notification_released.set()
            await _wait_until(
                lambda: worker.snapshot("room", "member-b")["valid_observations"] == 1
            )
            assert service.inference_count == 1
            assert worker.snapshot("room", "member-b")["model_available"] is True
            assert worker.snapshot("room", "member-a")["status"] == INSUFFICIENT_DATA
        finally:
            notification_released.set()
            await worker.close()

    asyncio.run(run())


def test_stale_cuda_oom_still_marks_worker_unavailable():
    class BlockingOutOfMemoryService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.finished = Event()

        def initialize(self):
            return None

        def infer(self, _crop):
            self.started.set()
            try:
                self.release.wait(timeout=2)
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            finally:
                self.finished.set()

    async def run():
        service = BlockingOutOfMemoryService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "old-track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "old-track", "frame", crop)
        assert await asyncio.to_thread(service.started.wait, 1)

        try:
            worker.register_track("room", "member", "new-track")
            service.release.set()
            assert await asyncio.to_thread(service.finished.wait, 1)
            await _wait_until(
                lambda: worker.snapshot("room", "member")["status"] == UNAVAILABLE
            )
            assert worker.snapshot("room", "member")["model_available"] is False
        finally:
            service.release.set()
            await worker.close()

    asyncio.run(run())


def test_stale_unavailable_model_result_still_disables_worker():
    class BlockingUnavailableService:
        config = SimpleNamespace(device="cpu")

        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.finished = Event()

        def initialize(self):
            return None

        def infer(self, _crop):
            self.started.set()
            try:
                self.release.wait(timeout=2)
                return DeepfakeInferenceResult(
                    status=InferenceStatus.UNAVAILABLE,
                )
            finally:
                self.finished.set()

    async def run():
        service = BlockingUnavailableService()
        worker = DeepfakeInferenceWorker(
            settings=_settings(),
            inference_service=service,
        )
        await worker.start()
        await _wait_until(lambda: worker._model_ready)
        worker.register_track("room", "member", "old-track")
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        assert worker.submit("room", "member", "old-track", "frame", crop)
        assert await asyncio.to_thread(service.started.wait, 1)

        try:
            worker.register_track("room", "member", "new-track")
            service.release.set()
            assert await asyncio.to_thread(service.finished.wait, 1)
            await _wait_until(
                lambda: worker.snapshot("room", "member")["status"] == UNAVAILABLE
            )
            assert worker.snapshot("room", "member")["model_available"] is False
        finally:
            service.release.set()
            await worker.close()

    asyncio.run(run())



def test_advisory_consistency_is_internal_and_needs_minimum_observations():
    from deepfake.worker import _Observation

    worker = DeepfakeInferenceWorker(
        settings=_settings(minimum_observations=2, observation_window_size=3),
        inference_service=SimpleNamespace(config=SimpleNamespace(device="cpu")),
    )
    worker.register_track("room", "a", "track-a")
    assert worker.advisory_consistency("room", "a") is None  # model not ready

    worker._model_ready = True
    worker._global_status = INSUFFICIENT_DATA
    state = worker._states[("room", "a")]
    state.observations.append(
        _Observation((0.0, 0.0), "2025-01-01T00:00:00+00:00", time.monotonic(), "track-a")
    )
    assert worker.advisory_consistency("room", "a") is None  # 1 < minimum

    state.observations.append(
        _Observation((0.0, 2.0), "2025-01-01T00:00:01+00:00", time.monotonic(), "track-a")
    )
    real_share = 1.0 / (1.0 + np.exp(-2.0))
    assert worker.advisory_consistency("room", "a") == pytest.approx(
        (0.5 + real_share) / 2
    )
    snapshot = worker.snapshot("room", "a")
    assert "advisory_consistency" not in snapshot
    assert not any(isinstance(value, float) and 0.5 < value < 1.0
                   for key, value in snapshot.items()
                   if key != "maximum_age_seconds")
    asyncio.run(worker.close())


def test_disabled_worker_says_why_in_the_startup_log(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="deepfake.worker"):
        worker = DeepfakeInferenceWorker(settings=_settings(enabled=False))
    assert worker.snapshot("room", "a")["status"] == UNAVAILABLE
    assert any(
        "DEEPSHIELD_GENCONVIT_ENABLED" in record.getMessage()
        for record in caplog.records
    )
    asyncio.run(worker.close())


def test_initialization_failure_logs_the_reason_not_just_the_type(caplog):
    import logging

    class FailingService:
        config = SimpleNamespace(device="cpu")

        def initialize(self):
            raise RuntimeError("GenConViT ED checkpoint does not exist: x.pth")

    async def run():
        worker = DeepfakeInferenceWorker(
            settings=_settings(), inference_service=FailingService()
        )
        await worker.start()
        await worker._task
        assert worker.snapshot("room", "a")["status"] == UNAVAILABLE
        await worker.close()

    with caplog.at_level(logging.ERROR, logger="deepfake.worker"):
        asyncio.run(run())
    assert any("checkpoint does not exist" in r.getMessage() for r in caplog.records)
