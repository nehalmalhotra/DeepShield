from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import threading
import time

import numpy as np
import pytest
import torch

from deepfake.config import GenConViTConfig
from deepfake.genconvit_ed import (
    LoadedGenConViTED,
    ModelInitializationError,
    load_strict_checkpoint,
    resolve_execution,
    verify_checkpoint,
)
from deepfake.preprocessing import InvalidFaceCropError, preprocess_face_crop
from deepfake.schemas import (
    InferenceErrorCode,
    InferenceStatus,
)
from deepfake.service import DeepfakeInferenceService, ServiceState


class FakeModel(torch.nn.Module):
    def __init__(self, logits=(1.5, -0.25), delay=0):
        super().__init__()
        self.logits = logits
        self.delay = delay
        self.input_shape = None
        self.active_calls = 0
        self.max_active_calls = 0
        self._calls_lock = threading.Lock()

    def forward(self, image):
        with self._calls_lock:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            self.input_shape = tuple(image.shape)
            if self.delay:
                time.sleep(self.delay)
            return torch.tensor([self.logits], device=image.device)
        finally:
            with self._calls_lock:
                self.active_calls -= 1


def make_loaded_model(model=None, device="cpu", precision="fp32"):
    model = model or FakeModel()
    dtype = torch.float16 if precision == "fp16" else torch.float32
    return LoadedGenConViTED(
        model=model,
        device=torch.device(device),
        dtype=dtype,
        precision=precision,
    )


def make_service(model=None, loader=None):
    if loader is None:
        loader = lambda _config: make_loaded_model(model)
    return DeepfakeInferenceService(GenConViTConfig(), model_loader=loader)


def test_preprocess_resizes_converts_and_imagenet_normalizes_rgb_crop():
    crop = np.zeros((96, 128, 3), dtype=np.uint8)
    crop[:, :, 0] = 255

    tensor = preprocess_face_crop(crop)

    assert tuple(tensor.shape) == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor[0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229)
    assert tensor[0, 1, 0, 0].item() == pytest.approx((0 - 0.456) / 0.224)
    assert tensor[0, 2, 0, 0].item() == pytest.approx((0 - 0.406) / 0.225)


@pytest.mark.parametrize(
    "crop",
    [
        np.empty((0, 224, 3), dtype=np.uint8),
        np.zeros((224, 224), dtype=np.uint8),
        np.zeros((224, 224, 4), dtype=np.uint8),
        np.zeros((224, 224, 3), dtype=np.float32),
    ],
)
def test_invalid_crops_are_rejected(crop):
    with pytest.raises(InvalidFaceCropError):
        preprocess_face_crop(crop)


def test_preprocessing_does_not_mutate_original_crop():
    crop = np.arange(60 * 80 * 3, dtype=np.uint8).reshape((60, 80, 3))
    original = crop.copy()

    preprocess_face_crop(crop)

    np.testing.assert_array_equal(crop, original)


def test_resolve_execution_falls_back_to_cpu_and_fp16_is_explicit():
    device, dtype = resolve_execution(GenConViTConfig(), cuda_available=False)
    assert device.type == "cpu"
    assert dtype is torch.float32

    with pytest.raises(ModelInitializationError, match="explicitly requested"):
        resolve_execution(GenConViTConfig(device="cuda"), cuda_available=False)

    fp16_config = GenConViTConfig(precision="fp16")
    device, dtype = resolve_execution(fp16_config, cuda_available=True)
    assert device.type == "cuda"
    assert dtype is torch.float16
    with pytest.raises(ModelInitializationError, match="only on CUDA"):
        resolve_execution(fp16_config, cuda_available=False)


def test_checkpoint_loading_requires_strict_state_dict_match(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    invalid_state = torch.nn.Linear(3, 2).state_dict()
    checkpoint_path = tmp_path / "wrong-shape.pth"
    torch.save(invalid_state, checkpoint_path)
    checksum = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    with pytest.raises(ModelInitializationError, match="strict state-dict"):
        load_strict_checkpoint(model, checkpoint_path, checksum)


def test_service_initializes_model_only_once():
    model = FakeModel()
    calls = []

    def loader(config):
        calls.append(config)
        return make_loaded_model(model)

    service = DeepfakeInferenceService(GenConViTConfig(), model_loader=loader)

    service.initialize()
    service.initialize()

    assert len(calls) == 1
    assert service.state is ServiceState.READY


def test_single_image_keeps_batch_dimension_and_returns_raw_logits():
    model = FakeModel(logits=(1.5, -0.25))
    service = make_service(model)
    service.initialize()

    result = service.infer(np.zeros((224, 224, 3), dtype=np.uint8))

    assert model.input_shape == (1, 3, 224, 224)
    assert result.status is InferenceStatus.AVAILABLE
    assert result.raw_logits == (1.5, -0.25)
    assert result.output_type == "raw_logits"
    assert result.class_index_labels == ("FAKE", "REAL")
    assert not hasattr(result, "probability")
    assert not hasattr(result, "predicted_class")


def test_invalid_crop_returns_insufficient_data_result():
    service = make_service()
    service.initialize()

    result = service.infer(np.empty((0, 224, 3), dtype=np.uint8))

    assert result.status is InferenceStatus.INSUFFICIENT_DATA
    assert result.error_code is InferenceErrorCode.INVALID_INPUT
    assert result.raw_logits is None


def test_inference_before_initialization_is_explicitly_unavailable():
    result = make_service().infer(np.zeros((224, 224, 3), dtype=np.uint8))

    assert result.status is InferenceStatus.UNAVAILABLE
    assert result.error_code is InferenceErrorCode.MODEL_NOT_INITIALIZED
    assert result.raw_logits is None


def test_missing_checkpoint_failure_never_returns_a_prediction(tmp_path: Path):
    def missing_checkpoint(_config):
        verify_checkpoint(
            tmp_path / "missing.pth",
            GenConViTConfig().expected_checkpoint_sha256,
        )

    service = DeepfakeInferenceService(
        GenConViTConfig(), model_loader=missing_checkpoint
    )
    with pytest.raises(ModelInitializationError, match="checkpoint does not exist"):
        service.initialize()

    result = service.infer(np.zeros((224, 224, 3), dtype=np.uint8))
    assert result.status is InferenceStatus.UNAVAILABLE
    assert result.error_code is InferenceErrorCode.MODEL_UNAVAILABLE
    assert result.raw_logits is None


def test_concurrent_inference_calls_are_serialized():
    model = FakeModel(delay=0.02)
    service = make_service(model)
    service.initialize()
    crop = np.zeros((224, 224, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(service.infer, [crop] * 6))

    assert all(result.status is InferenceStatus.AVAILABLE for result in results)
    assert model.max_active_calls == 1
