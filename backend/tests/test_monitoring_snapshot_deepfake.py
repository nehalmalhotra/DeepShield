"""monitoring_snapshot reports the worker's real deepfake state for a
participant whose first monitoring summary has not been published yet."""
import asyncio
import time

import pytest

import livekit_monitoring as monitoring
from deepfake.worker import (
    INSUFFICIENT_DATA,
    DeepfakeInferenceWorker,
    DeepfakeWorkerSettings,
    _Observation,
)

from tests.test_livekit_monitoring import _room_with_members


class _NeverLoadedService:
    config = None

    def initialize(self):  # pragma: no cover - the worker is never started
        raise AssertionError("not started in this test")


def _worker(enabled=True):
    return DeepfakeInferenceWorker(
        settings=DeepfakeWorkerSettings(enabled=enabled, minimum_observations=3),
        inference_service=_NeverLoadedService() if enabled else None,
    )


def _model_ready(worker, room_id, identity, observations):
    worker._model_ready = True
    worker._global_status = INSUFFICIENT_DATA
    worker.register_track(room_id, identity, "TR_cam")
    state = worker._states[(room_id, identity)]
    for index in range(observations):
        state.observations.append(_Observation(
            raw_logits=(-1.0, 1.0),
            observed_at="2026-11-30T00:00:00+00:00",
            monotonic_time=time.monotonic(),
            track_sid="TR_cam",
        ))


def _snapshot_entry(worker_setup, enabled=True):
    room_id = _room_with_members(("member-a", "Alice"))

    async def run():
        service = monitoring.LiveKitMonitoringService()
        await service.deepfake_worker.close()
        service.deepfake_worker = _worker(enabled)
        worker_setup(service.deepfake_worker, room_id)
        room_monitor = monitoring.RoomMonitor(service, room_id)
        room_monitor.connected = True  # connected, but nothing published yet
        service.monitors[room_id] = room_monitor
        try:
            (entry,) = service.snapshot(room_id)
            return entry
        finally:
            service.monitors.pop(room_id, None)
            await service.close()

    return asyncio.run(run())


@pytest.mark.parametrize("label, enabled, setup, status, model_available", [
    ("worker disabled", False, lambda w, r: None, "UNAVAILABLE", False),
    ("model loading", True, lambda w, r: None, "PROCESSING", False),
    ("ready, too few observations", True,
     lambda w, r: _model_ready(w, r, "member-a", 1), "INSUFFICIENT_DATA", True),
    ("ready, enough observations", True,
     lambda w, r: _model_ready(w, r, "member-a", 3), "PRELIMINARY_SIGNAL", True),
])
def test_snapshot_before_the_first_summary_reports_the_worker_state(
    label, enabled, setup, status, model_available
):
    entry = _snapshot_entry(setup, enabled)

    assert entry["video_track_status"] == "waiting_for_video", label
    detection = entry["visual_deepfake_detection"]
    assert detection["status"] == status, label
    assert detection["model_available"] is model_available, label
    assert entry["visual_deepfake_detection_status"] == status.lower(), label
    assert detection["interpretation"] == "uncalibrated"
    # The snapshot never carries raw logits.
    assert "raw_logits" not in str(entry)
