import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


GENCONVIT_SOURCE_COMMIT = "2c1d0bd7eecea94926595781a744e3f4b8b55290"
GENCONVIT_ED_CHECKPOINT_SHA256 = (
    "86f0c2e875016435def7d031b357bda5dc0061367290d73de121186df3f03f8c"
)


@dataclass(frozen=True)
class GenConViTConfig:
    source_path: Path | None = None
    checkpoint_path: Path | None = None
    device: str = "auto"
    precision: str = "fp32"
    expected_source_commit: str = GENCONVIT_SOURCE_COMMIT
    expected_checkpoint_sha256: str = GENCONVIT_ED_CHECKPOINT_SHA256

    def __post_init__(self) -> None:
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path))
        if self.checkpoint_path is not None:
            object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if self.precision not in {"fp32", "fp16"}:
            raise ValueError("precision must be 'fp32' or 'fp16'")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", self.expected_checkpoint_sha256):
            raise ValueError("expected_checkpoint_sha256 must be a SHA-256 hex digest")

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "GenConViTConfig":
        values = os.environ if environ is None else environ
        source_path = values.get("DEEPSHIELD_GENCONVIT_SOURCE_PATH")
        checkpoint_path = values.get("DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH")
        return cls(
            source_path=Path(source_path) if source_path else None,
            checkpoint_path=Path(checkpoint_path) if checkpoint_path else None,
            device=values.get("DEEPSHIELD_GENCONVIT_DEVICE", "auto").strip().lower(),
            precision=values.get(
                "DEEPSHIELD_GENCONVIT_PRECISION", "fp32"
            ).strip().lower(),
        )
