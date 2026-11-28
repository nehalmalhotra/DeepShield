from __future__ import annotations

import hashlib
import importlib.util
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

import torch
import yaml
from torch import nn

from .config import GenConViTConfig


LOGGER = logging.getLogger(__name__)


class ModelInitializationError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedGenConViTED:
    model: nn.Module
    device: torch.device
    dtype: torch.dtype
    precision: str


def resolve_execution(
    config: GenConViTConfig, cuda_available: bool | None = None
) -> tuple[torch.device, torch.dtype]:
    available = torch.cuda.is_available() if cuda_available is None else cuda_available
    if config.device == "cuda" and not available:
        raise ModelInitializationError(
            "CUDA was explicitly requested but is not available"
        )

    if config.device == "cpu":
        device = torch.device("cpu")
    elif config.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if available else "cpu")

    if config.precision == "fp16" and device.type != "cuda":
        raise ModelInitializationError("FP16 is supported only on CUDA")
    dtype = torch.float16 if config.precision == "fp16" else torch.float32
    return device, dtype


def verify_checkpoint(
    checkpoint_path: Path, expected_sha256: str
) -> None:
    if not checkpoint_path.is_file():
        raise ModelInitializationError(
            f"GenConViT ED checkpoint does not exist: {checkpoint_path}"
        )

    digest = hashlib.sha256()
    try:
        with checkpoint_path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ModelInitializationError(
            f"Unable to read GenConViT ED checkpoint: {checkpoint_path}"
        ) from exc

    if digest.hexdigest().lower() != expected_sha256.lower():
        raise ModelInitializationError(
            "GenConViT ED checkpoint SHA-256 does not match the configured digest"
        )


def _load_checkpoint_state(model: nn.Module, checkpoint_path: Path) -> None:
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise ModelInitializationError(
            "Unable to deserialize the GenConViT ED checkpoint"
        ) from exc

    state_dict = (
        checkpoint.get("state_dict")
        if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint
        else checkpoint
    )
    if not isinstance(state_dict, Mapping):
        raise ModelInitializationError(
            "GenConViT ED checkpoint does not contain a state dictionary"
        )

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ModelInitializationError(
            "GenConViT ED checkpoint failed strict state-dict validation"
        ) from exc


def load_strict_checkpoint(
    model: nn.Module, checkpoint_path: Path, expected_sha256: str
) -> None:
    verify_checkpoint(checkpoint_path, expected_sha256)
    _load_checkpoint_state(model, checkpoint_path)


def _verify_source_revision(source_path: Path, expected_commit: str) -> None:
    if not source_path.is_dir():
        raise ModelInitializationError(
            f"GenConViT source directory does not exist: {source_path}"
        )
    try:
        result = subprocess.run(
            ["git", "-C", str(source_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ModelInitializationError(
            "Unable to verify the GenConViT source revision; provide the pinned git checkout"
        ) from exc

    actual_commit = result.stdout.strip()
    if actual_commit != expected_commit:
        raise ModelInitializationError(
            "GenConViT source revision mismatch: "
            f"expected {expected_commit}, found {actual_commit or 'unknown'}"
        )


def _load_architecture_class(source_path: Path) -> type[nn.Module]:
    model_dir = source_path / "model"
    model_file = model_dir / "genconvit_ed.py"
    if not model_file.is_file():
        raise ModelInitializationError(
            f"Pinned GenConViT ED source is missing: {model_file}"
        )
    try:
        import timm  # noqa: F401
    except ImportError as exc:
        raise ModelInitializationError(
            "GenConViT ED requires timm==0.6.5; install the backend requirements"
        ) from exc

    package_name = "_deepshield_genconvit_" + hashlib.sha1(
        str(model_dir.resolve()).encode("utf-8")
    ).hexdigest()[:12]
    package = sys.modules.get(package_name)
    if package is None:
        package = ModuleType(package_name)
        package.__path__ = [str(model_dir)]  # type: ignore[attr-defined]
        package.__package__ = package_name
        sys.modules[package_name] = package

    module_name = f"{package_name}.genconvit_ed"
    cached_module = sys.modules.get(module_name)
    if cached_module is None:
        spec = importlib.util.spec_from_file_location(module_name, model_file)
        if spec is None or spec.loader is None:
            raise ModelInitializationError(
                "Unable to load the pinned GenConViT ED architecture module"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    else:
        module = cached_module

    architecture_class: Any = getattr(module, "GenConViTED", None)
    if not isinstance(architecture_class, type) or not issubclass(
        architecture_class, nn.Module
    ):
        raise ModelInitializationError(
            "Pinned GenConViT source does not expose GenConViTED"
        )
    return architecture_class


def load_genconvit_ed(config: GenConViTConfig) -> LoadedGenConViTED:
    if config.source_path is None:
        raise ModelInitializationError(
            "Set DEEPSHIELD_GENCONVIT_SOURCE_PATH to the pinned GenConViT checkout"
        )
    source_path = config.source_path.expanduser().resolve()
    checkpoint_path = (
        config.checkpoint_path.expanduser().resolve()
        if config.checkpoint_path is not None
        else source_path / "weight" / "genconvit_ed_inference.pth"
    )

    device, dtype = resolve_execution(config)
    _verify_source_revision(source_path, config.expected_source_commit)
    verify_checkpoint(checkpoint_path, config.expected_checkpoint_sha256)

    config_path = source_path / "model" / "config.yaml"
    if not config_path.is_file():
        raise ModelInitializationError(
            f"GenConViT configuration file does not exist: {config_path}"
        )
    try:
        with config_path.open("r", encoding="utf-8") as file:
            model_config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise ModelInitializationError(
            "Unable to read the pinned GenConViT model configuration"
        ) from exc
    if not isinstance(model_config, Mapping):
        raise ModelInitializationError("GenConViT model configuration is invalid")

    architecture_class = _load_architecture_class(source_path)
    try:
        model = architecture_class(model_config, pretrained=False)
        _load_checkpoint_state(model, checkpoint_path)
        model.eval()
        model.to(device=device, dtype=dtype)
    except ModelInitializationError:
        raise
    except Exception as exc:
        raise ModelInitializationError(
            "GenConViT ED model construction or device transfer failed"
        ) from exc

    LOGGER.info(
        "Loaded pinned GenConViT ED model on %s with %s precision",
        device,
        config.precision,
    )
    return LoadedGenConViTED(
        model=model,
        device=device,
        dtype=dtype,
        precision=config.precision,
    )
