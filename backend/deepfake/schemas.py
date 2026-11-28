from dataclasses import dataclass
from enum import Enum


class InferenceStatus(str, Enum):
    AVAILABLE = "available"
    INSUFFICIENT_DATA = "insufficient_data"
    UNAVAILABLE = "unavailable"


class InferenceErrorCode(str, Enum):
    INVALID_INPUT = "invalid_input"
    MODEL_NOT_INITIALIZED = "model_not_initialized"
    MODEL_UNAVAILABLE = "model_unavailable"
    INFERENCE_FAILED = "inference_failed"
    INVALID_MODEL_OUTPUT = "invalid_model_output"


# Verified against upstream model/pred_func.py: real_or_fake(index) applies index ^ 1.
CLASS_INDEX_LABELS = ("FAKE", "REAL")


@dataclass(frozen=True)
class DeepfakeInferenceResult:
    status: InferenceStatus
    raw_logits: tuple[float, float] | None = None
    class_index_labels: tuple[str, str] = CLASS_INDEX_LABELS
    output_type: str = "raw_logits"
    device: str | None = None
    precision: str | None = None
    error_code: InferenceErrorCode | None = None
    message: str | None = None
