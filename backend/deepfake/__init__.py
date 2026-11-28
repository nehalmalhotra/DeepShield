from typing import TYPE_CHECKING, Any

from .config import GenConViTConfig
from .schemas import DeepfakeInferenceResult, InferenceErrorCode, InferenceStatus

if TYPE_CHECKING:
    from .service import DeepfakeInferenceService


def __getattr__(name: str) -> Any:
    if name == "DeepfakeInferenceService":
        from .service import DeepfakeInferenceService

        return DeepfakeInferenceService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DeepfakeInferenceService",
    "DeepfakeInferenceResult",
    "GenConViTConfig",
    "InferenceErrorCode",
    "InferenceStatus",
]
