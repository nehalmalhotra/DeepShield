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
