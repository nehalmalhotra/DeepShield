# Contracts

Integration points other code can build on without editing the core files.

## Appearance checks (`backend/appearance/`)

Appearance checks compare how someone looks on the call with their
enrollment (hairline, body proportions), or look for signs of a face swap in
the live video alone. They feed one optional signal, `appearance`, into the
fused verification score (`backend/verification_fusion.py`).

### The interface (`appearance/interface.py`)

```python
class AppearanceCheck(ABC):
    name: str              # lower_snake_case; registry key, users.appearance_features key
    version: int = 1       # bump when extract()'s output changes shape
    needs_baseline: bool   # True: baseline check; False: consistency check

    def extract(self, frames: list[LiveFrame]) -> dict | None: ...
    def score(self, live_frames: list[LiveFrame],
              baseline_entry: BaselineEntry | None) -> float | None: ...
```

- **Baseline checks** (`needs_baseline = True`, e.g. hairline,
  shoulder-to-face ratio). At enrollment, `extract()` gets the identity frames
  of every step (frontal, single face, up to 3 per step). It returns
  `{"vector_or_data": ..., "quality": 0..1}`, or `None` when nothing usable was
  seen. The server stores the result as `users.appearance_features[name]`, with
  `version` and `captured_at` added. In a call, `score()` gets the live frames
  and that stored entry. A user without an entry (a legacy user, or one whose
  extraction returned `None`) is skipped, and `score()` is not called.
- **Consistency checks** (`needs_baseline = False`, e.g. face vs neck skin
  tone and lighting at the swap boundary). They judge live frames alone.
  `baseline_entry` is always `None`, and `extract()` is never called.
- `LiveFrame` is `{"image_bgr": uint8 HxWx3 BGR array, "landmarks": MediaPipe
  Face Mesh points (.x/.y/.z normalized, 478 with iris) or None, "timestamp":
  seconds}`. Frames are server-internal and never stored.
- `score()` returns a **consistency in [0, 1]** (1 = consistent with the
  genuine, enrolled participant). It returns **`None` when it cannot judge**:
  the region is occluded (hair under a hat or hood, neck covered), too few
  usable frames, poor light, or a stored entry with a `version` it can't read.
  `None` is never treated as 0 or 1; the signal is left out. An exception,
  or a value outside [0, 1], is logged and treated as `None`.
- In a call, the monitor samples one decoded single-face frame every 2 s into
  a buffer of the last 5, then scores the checks on that buffer in a worker
  thread. This only happens while at least one check is enabled.

### The stored field

`users.appearance_features` is optional and sits at the top level, next to
`face_encoding`:

```json
{"hairline": {"version": 1, "vector_or_data": [0.12, 0.40], "quality": 0.8,
              "captured_at": "2026-12-01T12:00:00Z"}}
```

Users without it load as `{}` (`appearance.load_appearance_features`).
Malformed entries are dropped on load. The field is written only when at
least one baseline check produced an entry, so enrolling with no checks
changes nothing.

### Registry and weights

- Every module in `appearance/checks/` is imported on first use. A module
  registers its check with `@register` on the class. A module that fails to
  import is logged and skipped.
- Two weights must both be above 0 before a check changes anything:
  - `DEEPSHIELD_APPEARANCE_WEIGHT_<NAME>` (default 0): the check's share of
    the appearance score, among the checks that returned a value.
  - `DEEPSHIELD_FUSION_WEIGHT_APPEARANCE` (default 0): the appearance score's
    weight in the fused score.
- While either weight is 0, the fused score, badge and Trust Dashboard are
  exactly as before. `backend/tests/test_appearance.py` proves this with the
  no-op stubs in `appearance/stubs.py`.
- `appearance` is not on the Trust Dashboard yet. Add it to
  `verification_fusion.PUBLIC_SIGNAL_NAMES` when it gets a real weight.

### Hand-off

1. **Each check is one new file in `backend/appearance/checks/`.** Nothing
   else needs editing. Copy a stub from `appearance/stubs.py`, give it a
   unique `name`, decorate the class with `@register`, and add a test under
   `backend/tests/`.
2. **Priority:**
   1. hairline (baseline)
   2. face–neck boundary consistency (no baseline)
   3. shoulder-to-face ratio (baseline, optional)
3. **On hold, don't build:** moles and birthmarks, neck length, and
   head-movement style.
4. **Return `None` when occluded** or otherwise unsure. A wrong number does
   more harm than no number.
5. **Expect a low weight.** These are supporting signals, starting around
   0.05–0.10 of the fused score once measured, never a gate. Keep `score()`
   fast: it runs every 2 s per participant, off the event loop.
6. Each check owns the shape of its `vector_or_data`. When you change that
   shape, bump `version` and return `None` for entries with the old one, so
   those users re-enroll rather than get misjudged.

```python
# backend/appearance/checks/hairline.py
from appearance import AppearanceCheck, register

@register
class HairlineCheck(AppearanceCheck):
    name = "hairline"
    needs_baseline = True

    def extract(self, frames):
        ...  # {"vector_or_data": [...], "quality": 0.0-1.0} or None

    def score(self, live_frames, baseline_entry):
        ...  # 0.0-1.0, or None when the hairline isn't visible
```
