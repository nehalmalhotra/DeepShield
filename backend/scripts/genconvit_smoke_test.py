"""Load GenConViT ED exactly as the backend does and time inference.

Reads backend/.env (variables already set in the shell win, as with
load_dotenv in api/main.py), builds DeepfakeInferenceService from
GenConViTConfig.from_env() and reports device, precision, model load time,
median / p95 latency over N inferences, the raw logits and peak GPU memory.

The output is raw, uncalibrated model logits (index 0 = FAKE, 1 = REAL).
They are not an authenticity verdict; a synthetic crop says nothing about
accuracy and is only for timing.

Usage (from backend/, with the root .venv):
  python scripts/genconvit_smoke_test.py
  python scripts/genconvit_smoke_test.py --image C:\\path\\to\\face_photo.jpg
  $env:DEEPSHIELD_GENCONVIT_PRECISION="fp16"; python scripts/genconvit_smoke_test.py
"""

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(BACKEND / ".env")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from deepfake import DeepfakeInferenceService, GenConViTConfig  # noqa: E402


def synthetic_crop(size=224, seed=0):
    """A deterministic face-sized RGB crop (skin-tone gradient plus noise)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    base = np.stack([200 - 40 * y, 160 - 30 * y + 10 * x, 130 - 20 * y], axis=-1)
    noise = rng.normal(0, 8, (size, size, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def image_crop(path):
    """The one face in a photo, cropped the way the LiveKit worker crops it."""
    import cv2
    import cv_engine

    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"Cannot read image: {path}")
    landmarks, faces = cv_engine.extract_landmarks_with_face_count(frame)
    if faces != 1:
        raise SystemExit(f"Expected exactly one face in {path}, found {faces}")
    crop = cv_engine.extract_face_crop_rgb(frame, landmarks)
    if crop is None:
        raise SystemExit(f"Could not crop the face in {path}")
    return crop


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", help="photo with exactly one face (optional)")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    config = GenConViTConfig.from_env()
    print(f"torch {torch.__version__} (CUDA build {torch.version.cuda}), "
          f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"config: device={config.device} precision={config.precision}")
    print(f"source: {config.source_path}")
    print(f"checkpoint: {config.checkpoint_path}")

    service = DeepfakeInferenceService(config)
    started = time.perf_counter()
    service.initialize()  # verifies commit + SHA-256, strict weights-only load
    load_seconds = time.perf_counter() - started
    loaded = service._loaded
    print(f"loaded on {loaded.device} ({loaded.precision}) in {load_seconds:.2f} s")

    crops = {"synthetic 224x224": synthetic_crop()}
    if args.image:
        crops[f"face from {Path(args.image).name}"] = image_crop(args.image)

    for label, crop in crops.items():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        warmup = service.infer(crop)  # first call pays CUDA/cuDNN setup
        if warmup.raw_logits is None:
            raise SystemExit(f"Inference failed: {warmup.status} {warmup.message}")
        latencies = []
        result = warmup
        for _ in range(args.runs):
            started = time.perf_counter()
            result = service.infer(crop)
            latencies.append((time.perf_counter() - started) * 1000.0)
        fake, real = result.raw_logits
        peak = max(fake, real)
        real_share = math.exp(real - peak) / (math.exp(fake - peak) + math.exp(real - peak))
        print(f"\n[{label}] crop {crop.shape[1]}x{crop.shape[0]}")
        print(f"  latency over {args.runs} runs: median {statistics.median(latencies):.1f} ms, "
              f"p95 {percentile(latencies, 0.95):.1f} ms (after 1 warm-up)")
        print(f"  raw logits (FAKE, REAL): ({fake:.4f}, {real:.4f}); "
              f"softmax REAL share {real_share:.3f} (uncalibrated)")
        if torch.cuda.is_available() and loaded.device.type == "cuda":
            print(f"  GPU memory: peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
                  f"reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
