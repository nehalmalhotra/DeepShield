# GenConViT ED inference

This package provides one-crop, ED-only inference. It is not connected to FastAPI
startup or browser-submitted images. Its optional LiveKit worker is disabled by
default and loads the shared model asynchronously when server-side room
monitoring starts.

## Runtime configuration

Configure paths outside the repository:

- `DEEPSHIELD_GENCONVIT_SOURCE_PATH`: checkout of `erprogs/GenConViT` at
  `2c1d0bd7eecea94926595781a744e3f4b8b55290`.
- `DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH`: path to
  `genconvit_ed_inference.pth`. If omitted, the module checks the checkout's
  `weight` directory.
- `DEEPSHIELD_GENCONVIT_DEVICE`: `auto` (default), `cpu`, or `cuda`.
- `DEEPSHIELD_GENCONVIT_PRECISION`: `fp32` (default) or `fp16`. FP16 requires
  CUDA; it is never selected implicitly.
- `DEEPSHIELD_GENCONVIT_ENABLED`: set to `true` to enable the optional LiveKit
  worker. A missing or invalid model configuration leaves the signal
  unavailable and does not block calls or behavioral monitoring.
- `DEEPSHIELD_GENCONVIT_ALLOW_CPU`: set to `true` to permit CPU fallback when
  `DEVICE=auto` and CUDA is unavailable. Setting `DEVICE=cpu` explicitly also
  opts into CPU inference. CPU inference is not enabled by default.
- `DEEPSHIELD_GENCONVIT_SAMPLE_INTERVAL_SECONDS`: per-participant sampling
  interval, bounded to 2–4 seconds (default 3).
- `DEEPSHIELD_GENCONVIT_QUEUE_CAPACITY`: maximum queued crops (default 8).
- `DEEPSHIELD_GENCONVIT_MAX_INFERENCES_PER_SECOND`: global submission limit
  (default 4).
- `DEEPSHIELD_GENCONVIT_OBSERVATION_WINDOW_SIZE`,
  `DEEPSHIELD_GENCONVIT_MIN_OBSERVATIONS`, and
  `DEEPSHIELD_GENCONVIT_MAX_OBSERVATION_AGE_SECONDS`: bounded per-participant
  aggregation settings (defaults 5, 3, and 30 seconds).

The adapter verifies the source commit and checkpoint SHA-256 before loading.
It constructs `GenConViTED(..., pretrained=False)`, loads with
`strict=True`, and does not load the VAE. Model loading is explicit; importing
this package does not initialize or download a model.

The LiveKit worker is a single-consumer with a bounded queue and per-participant
sample/duplicate/staleness limits. It receives only quality-approved
single-face regions from server-subscribed camera tracks; the RGB crop is
created on its dedicated worker thread, outside the behavioral frame-work
semaphore. Queued frames are already downsampled and bounded by queue capacity.
Queued work and observations are cleared when a track or participant ends.
Room events contain availability, observation counts, timestamps, and queue
health only; raw logits stay in the worker's short-lived rolling window and are
never interpreted as a confidence, probability, or real/fake verdict. The
preliminary state means only that the minimum number of raw model observations
is available; it is not calibrated.

Current backend deployments use CPU-only PyTorch unless configured otherwise.
The worker will remain unavailable rather than silently loading onto CPU when
CUDA is unavailable and CPU operation has not been explicitly enabled.

## Local GPU setup (Windows)

Model files live outside the repository. The layout used on the development
laptop:

```
C:\DeepShieldModels\
  GenConViT\                     git checkout of erprogs/GenConViT at 2c1d0bd7…
  genconvit_ed_inference.pth     ED checkpoint (238,174,949 bytes)
  pip-freeze-before.txt          package versions before the CUDA install
```

1. **CUDA PyTorch** (NVIDIA GPU with a driver for CUDA 12.1 or newer). Stop the
   backend first: Windows locks torch's DLLs while it runs. This replaces only
   torch/torchvision in the venv; `requirements.txt` keeps the CPU pins that
   teammates use.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps --force-reinstall `
     torch==2.3.0+cu121 torchvision==0.18.0+cu121 --index-url https://download.pytorch.org/whl/cu121
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   Roll back to the CPU build with the same flags and
   `torch==2.3.0 torchvision==0.18.0` from the default index.

2. **Source checkout**:

   ```powershell
   git clone https://github.com/erprogs/GenConViT C:\DeepShieldModels\GenConViT
   git -C C:\DeepShieldModels\GenConViT checkout 2c1d0bd7eecea94926595781a744e3f4b8b55290
   git -C C:\DeepShieldModels\GenConViT rev-parse HEAD
   ```

3. **Checkpoint** from the Hugging Face model repo `Deressa/GenConViT`. Some
   networks' DNS does not resolve `huggingface.co`; DNS-over-HTTPS avoids that
   without changing system DNS settings:

   ```powershell
   curl.exe -L --fail --doh-url https://dns.google/dns-query `
     -o C:\DeepShieldModels\genconvit_ed_inference.pth `
     https://huggingface.co/Deressa/GenConViT/resolve/main/genconvit_ed_inference.pth
   certutil -hashfile C:\DeepShieldModels\genconvit_ed_inference.pth SHA256
   ```

   The digest must equal `GENCONVIT_ED_CHECKPOINT_SHA256` in `config.py`
   (`86f0c2e8…03f8c`); the loader refuses any other file. Never edit the
   expected hash to make a download fit.

4. **backend/.env** (absolute paths, never committed): set
   `DEEPSHIELD_GENCONVIT_ENABLED=true`, `DEEPSHIELD_GENCONVIT_SOURCE_PATH`,
   `DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH`, and `DEEPSHIELD_GENCONVIT_DEVICE=cuda`
   (or `auto`) with `DEEPSHIELD_GENCONVIT_PRECISION=fp32`.

5. **Smoke test** without a call (from `backend/`):

   ```powershell
   python scripts\genconvit_smoke_test.py            # optional: --image <photo with one face>
   ```

   It prints the device, load time, median/p95 latency and raw logits.

6. **Restart the backend.** The model loads once, when the first room's LiveKit
   monitor starts, and a failed load is **not retried until the backend
   restarts**. After fixing paths or files, restart it. Success is logged as
   `Loaded pinned GenConViT ED model on cuda with fp32 precision`; failures as
   `GenConViT worker initialization failed (...)`.

The Trust Dashboard's "Deepfake check" score is the mean softmax REAL share of
the last raw logits (`DeepfakeInferenceWorker.advisory_consistency`). It is
uncalibrated raw model output, not an authenticity verdict.

Example:

```python
from deepfake import DeepfakeInferenceService, GenConViTConfig

service = DeepfakeInferenceService(GenConViTConfig.from_env())
service.initialize()
result = service.infer(rgb_face_crop)
```

Inputs are a single `uint8` NumPy array in `(height, width, 3)` RGB order.
Preprocessing resizes to 224×224, scales to `[0, 1]`, and applies ImageNet
mean/std normalization. Results expose raw logits only. The class-index metadata
is `0 = FAKE`, `1 = REAL`, verified from the pinned upstream
`model/pred_func.py`; the service does not choose a class or produce a
probability, confidence, or authenticity verdict.

## Attribution and licensing

The architecture implementation is loaded from the upstream
[GenConViT source repository](https://github.com/erprogs/GenConViT), pinned to
commit `2c1d0bd7eecea94926595781a744e3f4b8b55290`. Its repository `LICENSE`
identifies the source code as MIT licensed.

The separately hosted
[GenConViT model/checkpoint card](https://huggingface.co/Deressa/GenConViT)
declares **CC BY-NC 4.0**. That model-weight license is distinct from the
source-code MIT license; the source license does not replace or override the
checkpoint terms. This academic project must observe the non-commercial
restriction and provide the required attribution. Attribute the model to
Deressa Wodajo et al., “Deepfake Video Detection Using Generative Convolutional
Vision Transformer” ([arXiv:2307.07036](https://arxiv.org/abs/2307.07036)).

The ED checkpoint is intentionally not stored in this repository. No VAE
checkpoint or separate pretrained backbone weights are used.
