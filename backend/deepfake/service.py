from __future__ import annotations

import logging
import math
import threading
from enum import Enum
from typing import Callable

import numpy as np
import torch

from .config import GenConViTConfig
from .genconvit_ed import (
    LoadedGenConViTED,
    ModelInitializationError,
    load_genconvit_ed,
)
from .preprocessing import InvalidFaceCropError, preprocess_face_crop
from .schemas import (
    DeepfakeInferenceResult,
    InferenceErrorCode,
    InferenceStatus,
)


LOGGER = logging.getLogger(__name__)
ModelLoader = Callable[[GenConViTConfig], LoadedGenConViTED]


class ServiceState(str, Enum):
    NEW = "new"
    READY = "ready"
    UNAVAILABLE = "unavailable"


class DeepfakeInferenceService:
    """Explicitly initialized, batch-one service with serialized model access."""

    def __init__(
        self,
        config: GenConViTConfig | None = None,
        model_loader: ModelLoader = load_genconvit_ed,
    ) -> None:
        self.config = config or GenConViTConfig.from_env()
        self._model_loader = model_loader
        self._lock = threading.Lock()
        self._state = ServiceState.NEW
        self._loaded: LoadedGenConViTED | None = None
        self._initialization_error: Exception | None = None

    @property
    def state(self) -> ServiceState:
        with self._lock:
            return self._state

    def initialize(self) -> None:
        with self._lock:
            if self._state is ServiceState.READY:
                return
            if self._state is ServiceState.UNAVAILABLE:
                raise ModelInitializationError(
                    "GenConViT ED initialization previously failed"
                ) from self._initialization_error

            try:
                self._loaded = self._model_loader(self.config)
            except Exception as exc:
                self._state = ServiceState.UNAVAILABLE
                self._initialization_error = exc
                LOGGER.exception("GenConViT ED initialization failed")
                raise ModelInitializationError(
                    f"GenConViT ED initialization failed: {exc}"
                ) from exc

            self._state = ServiceState.READY

    def infer(self, face_crop_rgb: np.ndarray) -> DeepfakeInferenceResult:
        try:
            input_tensor = preprocess_face_crop(face_crop_rgb)
        except InvalidFaceCropError as exc:
            return DeepfakeInferenceResult(
                status=InferenceStatus.INSUFFICIENT_DATA,
                error_code=InferenceErrorCode.INVALID_INPUT,
                message=str(exc),
            )

        with self._lock:
            if self._state is not ServiceState.READY or self._loaded is None:
                error_code = (
                    InferenceErrorCode.MODEL_UNAVAILABLE
                    if self._state is ServiceState.UNAVAILABLE
                    else InferenceErrorCode.MODEL_NOT_INITIALIZED
                )
                return DeepfakeInferenceResult(
                    status=InferenceStatus.UNAVAILABLE,
                    error_code=error_code,
                    message="GenConViT ED is not available for inference",
                )

            loaded = self._loaded
            try:
                model_input = input_tensor.to(
                    device=loaded.device,
                    dtype=loaded.dtype,
                )
                with torch.inference_mode():
                    model_output = loaded.model(model_input)
                if (
                    not isinstance(model_output, torch.Tensor)
                    or tuple(model_output.shape) != (1, 2)
                ):
                    raise ValueError(
                        "GenConViT ED must return a tensor with shape (1, 2)"
                    )

                raw_logits = tuple(
                    float(value)
                    for value in model_output.detach()
                    .to(device="cpu", dtype=torch.float32)[0]
                    .tolist()
                )
                if not all(math.isfinite(value) for value in raw_logits):
                    raise ValueError("GenConViT ED returned non-finite logits")
            except Exception:
                LOGGER.exception("GenConViT ED inference failed")
                return DeepfakeInferenceResult(
                    status=InferenceStatus.UNAVAILABLE,
                    error_code=InferenceErrorCode.INFERENCE_FAILED,
                    message="GenConViT ED inference failed",
                    device=str(loaded.device),
                    precision=loaded.precision,
                )

            return DeepfakeInferenceResult(
                status=InferenceStatus.AVAILABLE,
                raw_logits=raw_logits,
                device=str(loaded.device),
                precision=loaded.precision,
            )
