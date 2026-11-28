# Diagnosis — two-laptop call, 2026-11-29

Branch `updatebranch`. Participants "dim" and "sim". Read-only investigation;
each section lists root cause, evidence (file:line) and the planned fix.

Baseline before any change: backend 485 passed / 1 skipped, frontend 14/14
passed (lint: 3 pre-existing errors in `NavBar.jsx`, `AboutPage.jsx`,
`HowItWorks.jsx`).

Environment note: `backend/.venv` was missing the pinned `livekit==1.1.7`
(rtc SDK) from `backend/requirements.txt`, so 27 test modules failed at
import. It was installed (adds only `livekit` + `aiofiles`, no upgrades) to
run the suite. `timm==0.6.5` from the same requirements file is also missing;
it was **not** installed (see Problem 4).

---

## Problem 1 — "Behavioral deviation" UNAVAILABLE for both participants

Monitoring is **server-side**: the bot subscribes to each camera track and
analyses frames itself (`backend/livekit_monitoring.py:596-807`). The browser
does not capture or score frames for monitoring, so hypothesis (e) about
client `setInterval`/rAF throttling does not apply to monitoring (it only
affects explicit challenge capture, `CallRoomPage.jsx:235`).

### (a) Every precondition before a deviation number exists

In order, all must hold or `behavioral_deviation` is `null`:

1. A user record is found for the LiveKit identity
   (`livekit_monitoring.py:942-958`, `find_one({"member_id": identity})`).
2. That user has a `behavioral_profile` whose status **and** nested baseline
   status are `established` (`behavioralBaselineLoader.py:110-125`). A
   provisional profile returns `reason_codes=["provisional_profile"]`.
3. At least one feature in the baseline passes summary + consistency
   validation (`behavioralBaselineLoader.py:140-174`).
4. `_baseline_for_risk()` returns a baseline; otherwise
   `assess_live_behaviour` is **never called** and `latest_risk` stays `None`
   — no reason is recorded anywhere (`livekit_monitoring.py:445-451`,
   `:781-782`, `:533-538`). This is the silent UNAVAILABLE.
5. The frame is a valid single-face frame (lighting `cv_engine.py:187-199`,
   exactly one face `livekit_monitoring.py:400-414`, landmark geometry
   `behavioralFeatures.py:78-158`).
6. Observation duration ≥ 1000 ms (`behavioralRisk.py:281-285`).
7. ≥ 5 valid frames (`behavioralRisk.py:286-287`).
8. invalid/total ≤ 0.25, duplicate/total ≤ 0.25, valid/total ≥ 0.5
   (`behavioralRisk.py:288-298`). **These counters are cumulative since the
   track started** (`liveBehavioralAccumulator.py:77-80`, `:373-379`), so a
   bad first minute (user not yet in front of the camera) can block the
   gate for the rest of the call.
9. Feature coverage ≥ 0.60 of a fixed denominator of 8
   (`behavioralRisk.py:441-455`), and ≥ 2 usable features (`:456-463`).

Additionally the rolling window is wiped by any single invalid frame
(`liveBehavioralAccumulator.py:268-285`) or any gap > 1500 ms (`:238-262`),
so 6–7 must be re-earned after every face-detection dropout.

### (b) PROVISIONAL → established

Only enrollment builds a baseline (`behavioralProfile.py:815-879`, called from
`api/main.py:2009`). It becomes `established` only when
`len(eligible) >= BEHAVIORAL_MIN_BASELINE_SESSIONS` (default **3** full,
quality-eligible enrollment sessions) **and every** per-feature cross-session
consistency check passes (`behavioralProfile.py:694-696`). One inconsistent
feature (e.g. blink frequency CV > 0.50, very likely given (f) below) keeps
the whole baseline provisional forever, even though inconsistent features are
already excluded from `baseline_features`. Nothing in a call can promote it;
there is no time window or frame count on the call side.

For sim: the profile is provisional, so precondition 2 fails. Whether sim has
fewer than 3 eligible sessions or an inconsistent feature can be read from
the user document: `behavioral_profile.baseline.eligible_session_count` and
`behavioral_profile.baseline.establishment_reasons` (no DB access from here).

### (c) Baseline creation and dim's "incomplete"

A baseline is created only by a fully successful enrollment commit; it is not
tied to join-time identity verification. dim's `identity_verification_status`
is `incomplete` because dim used the development-only partial enrollment
path: `APP_ENV=development` lets a user join after one passed prompt
(`api/main.py:1171-1185`, `:1812-1920`), which stores
`identity_verification.status = "incomplete"` and by design **does not create
a behavioral profile** (README "For local testing only…"). So dim has no
profile → baseline `missing` → panel "Baseline unavailable". This is the
intended dev behavior, not a bug; the bug is that the UI does not say why.

### (d) ID keying

Consistent. The LiveKit identity is the call session `member_id`
(`api/main.py:2719`), which is the user's persisted `member_id`
(`api/main.py:2203`, `:996-1010`). The bot looks the baseline up by the same
value (`livekit_monitoring.py:942-945`); pipelines, events and the frontend
cards are all keyed by `member_id` (`CallRoomPage.jsx:305-320`,
`ParticipantMonitoringPanel.jsx:175-181`). No mismatch in this call. A
mismatch would surface only as "missing" (user lookup returns `None`), which
is indistinguishable from "no profile" today.

### (e) Capture rate and staleness

- Server samples at most every `ANALYSIS_INTERVAL_SECONDS = 0.2` s (5 fps)
  from a capacity-1 `rtc.VideoStream` (`livekit_monitoring.py:36`, `:597-630`).
  Timestamps are server `time.monotonic()` at processing, so network bursts
  are flattened (newest frame wins), not replayed.
- Server staleness: no frame for 5 s → `no_frames`
  (`TRACK_FRAME_TIMEOUT_SECONDS`, `:37`, `:610-620`); gap > 1.5 s resets the
  window (`liveBehavioralAccumulator.py:31-33`).
- **"Last processed frame: STALE" root cause is client-side.**
  `ParticipantMonitoringPanel.jsx:73-77` compares the *server's* UTC
  `last_processed_frame_at` with the *viewer laptop's* `Date.now()`, and
  requires `ageMs >= 0`. On any laptop whose clock is even a few ms behind
  the server, age is negative → permanently STALE; on a laptop > 5 s ahead it
  is also STALE. Because `monitoringState()` returns "Waiting for video" for a
  subscribed-but-not-fresh track (`:20-21`), dim showed live EAR/MAR *and*
  "Waiting for video" at the same time. (Python's microsecond ISO format
  parses correctly in V8 — verified.)
- "A few seconds later every metric flipped to UNAVAILABLE / Insufficient
  data": any one rejected frame (no face, two faces, lighting, duplicate)
  sets `latest_measurements = None` and `signal_quality = insufficient_data`
  (`livekit_monitoring.py:783-800`). The specific rejection reason is put in
  `signal_quality.reasons` but the panel never displays it, so the cause
  cannot be read from the UI.
- Suspected contributor (not verified, no face test data available): a
  single tracking-mode FaceMesh (`static_image_mode=False`,
  `max_num_faces=2`) is shared by every participant's stream
  (`cv_engine.py:34-41`). Alternating dim/sim frames through one tracker can
  carry one person's ROI into the other's frame, plausibly causing
  intermittent `multiple_faces`/`face_not_found` rejections and landmark
  jitter. Left as-is; the reason codes added below will show whether it is
  happening.

### (f) Blink detection at 5 fps

It cannot work reliably. A blink lasts 100–300 ms and the fully-closed
portion that drops EAR below the closed threshold (0.12,
`behavioralFeatures.py:38-40`) is roughly 50–100 ms. Sampled every 200 ms, the
closed frame is caught only a fraction of the time, and the detector needs
open → closed → open (`landmarkUtils.py:295-322`). It is made worse by an
aspect-ratio inflation (next point) that keeps even nearly-closed eyes above
0.12. Result: zero completed blinks → frequency `0 / window = 0.0/min`
(`behavioralFeatures.py:263-266`) for both participants.

Worse than "unavailable": the 0.0 values still form ≥ 2 frequency windows, so
`blink.frequency_per_minute` counts as a *usable* feature and would produce
deviation 1.0 against any real baseline (`behavioralRisk.py:405-434`).

**Aspect-ratio mismatch (affects EAR, MAR, roll).** Landmarks are normalized
separately by frame width and height, and EAR/MAR/roll mix x and y distances
(`landmarkUtils.py:49-91`, `:140-158`), so measured EAR = true EAR × (W/H).
Enrollment captures 640×480, 4:3 (`VerificationPage.jsx:282`,
`enrollmentCapture.js` keeps aspect); LiveKit publishes the camera at the
livekit-client default `h720` = 1280×720, 16:9 (`livekit-client` 2.25.0,
`videoDefaults.resolution = VideoPresets.h720`), downscaled to 640×360 by
the bot (`livekit_monitoring.py:357-365`). Live EAR/MAR are therefore
systematically **×1.33** relative to the baseline. This matches the observed
EAR 0.38–0.48 (typical true open EAR ≈ 0.25–0.33 × 16/9). Against an
established baseline this alone would push the EAR and MAR deviations to 1.0.

### (g) Head pose

No solvePnP anywhere (`grep solvePnP` → none). Yaw and pitch are **unitless
geometric proxies** — nose-tip offset divided by face width/height
(`landmarkUtils.py:94-137`, documented at `behavioralFeatures.py:162-167`).
For a frontal face yaw ≈ 0.0x and pitch ≈ 0.1. The panel prints them with
`toFixed(1)` and a "°" suffix (`ParticipantMonitoringPanel.jsx:9-15`), hence
"yaw 0.0°, pitch ~0.1°". Roll *is* in degrees but is stored under key
`roll_degrees` (`behavioralFeatures.py:248-252`); the monitoring sanitizer
only copies `yaw`/`pitch`/`roll` (`livekit_monitoring.py:208-211`), so roll is
always dropped and never shown.

### Planned fix

1. Explicit deviation reason codes as the first entry of the existing
   `behavioral_risk.reason_codes` list (no new wire field): `ID_MISMATCH`
   (no user record for the identity), `NO_BASELINE`, `BASELINE_PROVISIONAL`,
   `STALE_FRAMES` (no valid observation recently), `INSUFFICIENT_WINDOW`
   (followed by the underlying codes). Logged on every change per participant.
2. Exclude all three blink features from **live** deviation (and from the
   coverage denominator) instead of raising the capture rate — see Phase 2
   notes in the final summary for why; report blink frequency as `null`.
3. Rescale live landmark x-coordinates to the 4:3 enrollment geometry before
   feature extraction (live path only; enrollment untouched).
4. Compute the invalid/duplicate/valid ratio gates over the rolling window,
   not since track start.
5. Head pose: map `roll_degrees` → `roll`; show yaw/pitch as unitless
   proxies (no "°"), roll in degrees.
6. Panel freshness measured on the viewer's own clock (time since
   `last_processed_frame_at` last changed), and show `signal_quality.reasons`.

---

## Problem 2 — every raw signal shown to the end user

`CallRoomPage.jsx:562-568` always renders `ParticipantMonitoringPanel`, which
prints ~20 raw fields per member including the local user
(`ParticipantMonitoringPanel.jsx:94-160`). There is no fused result anywhere
in the backend; `/call/me` hard-codes `"score": null`
(`api/main.py:2575`).

**Planned fix:** server-side fusion (identity gate → weighted score over
available signals, renormalized, CHECKING until the window and minimum
weight are met), weights/thresholds in one backend config module, one
status per remote participant in the UI, full panel only with `?debug=1`.
Fusion must be server-side because GenConViT logits may not leave the server
(`docs/ws-protocol.md` §4 `monitoring_update`). That adds a field to
`monitoring_update`, which is a protocol change, so **ask before
implementing**.

---

## Problem 3 — "DeepShield monitoring" tile in the video grid

- The bot token is minted in `livekit_monitoring.py:1175-1195` with identity
  `deepshield-monitor-<room_id>` (`:39`, `:814`), name "DeepShield
  monitoring", `can_publish=False`, but **no `hidden=True`**, so every client
  sees it as a participant.
- The grid iterates `useParticipants()` (all LiveKit participants) in
  `LiveKitCallMedia.jsx:19`, `:73-102`; the bot has no camera track so it
  renders the "Camera off" placeholder. (It does not use
  `useTracks(..., { withPlaceholder: true })`.)
- The Participants sidebar is built from the server room roster
  (`CallRoomPage.jsx:544-558`), which never contains the bot — that is why
  it "filters" it.
- Installed `livekit-api` 1.1.1 `VideoGrants` has a `hidden` field
  (verified).

**Planned fix:** `hidden=True` on the bot token (keep `can_publish=False`),
and filter identities starting with `deepshield-monitor-` from the grid.

---

## Problem 4 — "NOT IMPLEMENTED" banner, GenConViT "Model unavailable"

- The banner is static JSX: `CallRoomPage.jsx:525-528`.
- The model **is wired in**: `DeepfakeInferenceWorker`
  (`deepfake/worker.py`) is created by the monitoring service
  (`livekit_monitoring.py:1159-1162`), sampled every 3 s per participant from
  quality-approved single-face frames (`:634-649`, `:743-764`), cropped and
  inferred on its own single thread. So the cause is not "never wired in".
- Why it is unavailable — every one of these blocks it, in the order the
  code hits them:
  1. **Feature flag.** `DEEPSHIELD_GENCONVIT_ENABLED` defaults to `false`
     (`worker.py:98`, `.env.example`) → `_global_status = UNAVAILABLE`
     (`worker.py:206-210`) → "Model unavailable". When disabled **nothing is
     logged**, so the startup log shows no reason.
  2. **Source is not a git checkout.** `D:\DeepShield\GenConViT-main` is an
     extracted zip (`C:\Users\nehal\Downloads\GenConViT-main.zip`); the
     loader requires `git rev-parse HEAD` ==
     `2c1d0bd7eecea94926595781a744e3f4b8b55290` (`genconvit_ed.py:118-141`),
     which fails ("fatal: ambiguous argument 'HEAD'").
  3. **Weights file missing.** Expected `genconvit_ed_inference.pth`,
     SHA-256 `86f0c2e875016435def7d031b357bda5dc0061367290d73de121186df3f03f8c`
     (`deepfake/config.py:8-11`), at
     `DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH` or by default
     `<source>\weight\genconvit_ed_inference.pth`
     (`genconvit_ed.py:202-206`). `D:\DeepShield\GenConViT-main\weight\`
     contains only `.gitkeep`; the zip contains only `.gitkeep` there too; no
     such file exists on `D:\` or under `C:\Users\nehal` (searched).
  4. **`timm` not installed** in `backend/.venv` although pinned
     (`requirements.txt`: `timm==0.6.5`) → `genconvit_ed.py:151-156`.
  5. **CPU opt-in.** Torch is `2.3.0+cpu`, CUDA unavailable; with
     `DEVICE=auto` and `ALLOW_CPU=false` the worker refuses
     (`worker.py:533-536`). Needs `DEEPSHIELD_GENCONVIT_DEVICE=cpu` or
     `DEEPSHIELD_GENCONVIT_ALLOW_CPU=true`.
  6. Init failures are logged only by exception type
     (`worker.py:547-550`), hiding which of the above happened.

**Planned fix:** remove the banner. The weights file is missing, so per
instructions no download and no model work: report the exact expected file
and location, and only improve the startup/initialization log lines so the
reason is visible. CPU seconds/inference cannot be measured without the
weights and `timm`.

---

## Outcome (Phase 2)

| Fix | Commit | Notes |
|---|---|---|
| Problem 3 — bot tile | `5c43b56` | Bot token `hidden=True`, `can_publish=False`; grid filters `deepshield-monitor-*`. |
| Problem 1 — deviation | `fa3b4ae` | Reason codes in `behavioral_risk.reason_codes[0]` + server log on change; blink features excluded from live deviation; 16:9 → 4:3 landmark rescale; windowed quality gates; roll key + head-pose units; viewer-clock freshness. |
| Problem 2 — fused result | `58ece73` | `monitoring_update.verification_result` (protocol change approved); config in `backend/verification_fusion.py`; one badge per remote tile; panel behind `?debug=1`. |
| Problem 4 — banner / model | `bdc23b4` | Banner removed; startup/initialization logs now state the reason. Model still unavailable (weights missing — not downloaded). |

Blink decision: excluded rather than raising the capture rate. Reliable blink
sampling needs ≥ 20 fps per participant through one process-wide FaceMesh
lock on a CPU-only host that also serves enrollment, challenges and
GenConViT, for up to 8 participants; and the baseline blink statistics come
from ~7 fps enrollment frames, so a faster live rate would still not be
comparable with them.

Still open:
- Baselines only become `established` after 3 full enrollments with every
  feature consistent (`behavioralProfile.py:694`). Relaxing that touches
  enrollment and was not changed.
- dim uses the development partial-enrollment path and will show
  **Unverified** until fully enrolled — intended.
- Shared tracking-mode FaceMesh across participants (`cv_engine.py:34`) is
  a suspected cause of intermittent face rejections; check the new reason
  codes in `?debug=1` during the next call before changing it.
- GenConViT needs: the pinned git checkout, `genconvit_ed_inference.pth`
  (SHA-256 above), `timm==0.6.5`, `DEEPSHIELD_GENCONVIT_ENABLED=true` and
  `DEEPSHIELD_GENCONVIT_DEVICE=cpu`. CPU latency not measured.
