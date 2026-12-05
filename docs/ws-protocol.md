# DeepShield `/call/monitor` protocol

Contract for the browser call client. The in-call behavioral analysis source is the server-side LiveKit subscriber, not browser frame uploads.

---

## 1. Tokens

| Token | Issued by | Sent as | Lifetime |
|---|---|---|---|
| JWT | `POST /auth/verify-otp` | `Authorization: Bearer <jwt>` | `ACCESS_TOKEN_EXPIRE_MINUTES` (default 60 min) |
| call token | `POST /call/join-verify` | `Authorization: Bearer <call_token>`, or `?token=` on the WebSocket | `CALL_TOKEN_TTL_SECONDS` = 3600 s, or until revoked |

JWT claims: `phone` (string), `name` (string or null), `iat` (int, unix s), `exp` (int, unix s). Algorithm `JWT_ALGORITHM` (default `HS256`).

A call token is bound to one authenticated room member. Visual deepfake detection is currently unavailable and does not produce a GREEN/YELLOW/RED result. A liveness check gets two attempts; when both fail, the participant's badge is red until a later check passes. A failed check never revokes the call token or ends the call.
WebSocket payloads are subject to `MAX_WS_MESSAGE_BYTES`, per-token message
limits, and per-token frame limits. Only explicit liveness-challenge images are
accepted from the browser; ordinary browser monitoring frames are rejected.
Image payloads must be valid JPEG or PNG,
within `MAX_ENCODED_FRAME_BYTES`, `MAX_FRAME_WIDTH`, `MAX_FRAME_HEIGHT`, and
`MAX_FRAME_PIXELS`. HTTP request bodies are capped by `MAX_HTTP_BODY_BYTES`.
Frame processing has a bounded concurrency limit
(`MAX_CONCURRENT_FRAME_WORK`); overload is rejected instead of queued without
limit.

---

## 2. Connect

```
ws://<host>/call/monitor?token=<call_token>
wss://<host>/call/monitor?token=<call_token>      # when the page is https
```

`token` is a required query parameter. There is no `Authorization` header on the WebSocket handshake.

On accept, the server sends, in order:

1. `room_snapshot` — if the call token is currently in a room.
2. `monitoring_snapshot` — if the call token is currently in a room.
3. `status` — always. Detector state starts and remains `unknown` until validated detector evidence exists.
4. `challenge` or `occlusion_challenge` — if one was outstanding when the socket dropped.

An attempt whose `timeout_seconds` elapsed while disconnected counts as a timed-out attempt: after a first attempt, the second attempt (item 4) is issued on connect; after the last one, the `status` carries `liveness_status: "failed"` with `liveness_reason: "challenge_timeout"` (an occlusion attempt reports through a separate `occlusion_result`). Nothing revokes the call token.

### Close codes

| Code | Meaning | Client action |
|---|---|---|
| 4401 | Call token unknown, expired (past TTL), or missing | Re-run `POST /call/join-verify`. Message: "Session expired, re-verify" |
| 4403 | Call token revoked (no liveness outcome revokes a token; the code remains for tokens revoked by the server) | Re-run `POST /call/join-verify`. Message: "Verification failed — you must re-verify to rejoin" |
| 1000 | Normal closure (client-initiated) | None |
| other / abnormal | Transport failure | Reconnect with the same token, backoff 1 s, 2 s, 4 s, max 3 attempts, then treat as 4401 |

4401 and 4403 are sent **before** the handshake is accepted when the token is bad at connect time.

---

## 3. Client → server messages

All messages are JSON objects with a `type` field.

### `frame`

This legacy client message is rejected and is not decoded or analyzed.

```json
{
  "type": "frame",
  "frame": "data:image/jpeg;base64,..."
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `type` | string | yes | `"frame"` |
| `frame` | string | no | Legacy field. The server does not decode or analyze it. |

Every `frame` message receives `{"type":"error","detail":"client_frames_not_authoritative"}`. Do not send browser frames for monitoring.

### `challenge_response`

```json
{
  "type": "challenge_response",
  "frames": ["data:image/jpeg;base64,...", "..."],
  "passed": true
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `type` | string | yes | `"challenge_response"` |
| `frames` | array of string | no | Frames covering the prompt action. Evaluated server-side by the CV engine against the active prompt. **This is what decides the result.** |
| `passed` | boolean | no | Client assertion honored only in explicit development debug mode. In other configurations it is ignored. |

Outside the debug gate the result is server-decided: `frames` are run through the CV engine against the active prompt, and a response whose `frames` are absent, empty, or contain no detectable face resolves as **failed** regardless of `passed`.

Join gaze sessions must contain at least `GAZE_JOIN_DOT_COUNT` dots (currently
3), reveal and verify each dot in order, and pass every dot using server-side
gaze analysis. The join gate consumes a valid session once. A client-supplied
`passed` field is not part of the gaze verification request and is rejected.

A facial challenge response is accepted only while a server-issued challenge is pending. Success updates liveness status only and does not set detector state to GREEN. A failed first attempt is answered with the second attempt's `challenge` (a different prompt, same `check_id`); a pass, or a failed last attempt, is answered with exactly one `status` reply. The socket stays open either way.

### `occlusion_frame`

```json
{
  "type": "occlusion_frame",
  "challenge_id": "server-issued-id",
  "frame": "data:image/jpeg;base64,...",
  "frame_id": "unique-client-frame-id",
  "frame_sequence": 42,
  "monotonic_timestamp_ms": 12345.6
}
```

An `occlusion_frame` is accepted only for the currently pending server-issued challenge. Frame IDs and decoded image content must be unique; sequence numbers and monotonic timestamps must increase. Wall-clock time is not accepted as freshness evidence. Each accepted frame is independently analyzed by the server's Face Mesh and MediaPipe Hands pipelines. The client cannot assert a pass.

### `occlusion_finish`

```json
{"type": "occlusion_finish", "challenge_id": "server-issued-id"}
```

`occlusion_finish` closes the active capture window for that challenge. A missing, stale, already completed, or mismatched challenge ID is rejected. No occlusion outcome revokes a call token.

| Field | Type | Required | Notes |
|---|---|---|---|
| `challenge_id` | string | yes | The ID from the active `occlusion_challenge`; unique per challenge. |
| `frame` | string | yes for `occlusion_frame` | JPEG data URL or bare base64. |
| `frame_id` | string | yes for `occlusion_frame` | Unique ID per captured frame. |
| `frame_sequence` | integer | yes for `occlusion_frame` | Must strictly increase within the challenge. |
| `monotonic_timestamp_ms` | number | yes for `occlusion_frame` | Finite and strictly increasing; wall-clock time is not used. |

### Unknown types

Any other `type` produces `{"type": "error", "detail": "unknown_message_type"}`. Non-JSON payloads close the socket.

---

## 4. Server → client messages

### `status`

```json
{
  "type": "status",
  "state": "unknown",
  "score": null,
  "signals": null,
  "liveness_status": "passed",
  "visual_deepfake_detection_status": "not_implemented"
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"status"` |
| `state` | string | no | `"unknown"` until a validated detector is implemented. |
| `score` | number | yes | Always `null` until a validated visual detector exists. |
| `signals` | object | yes | Always `null` until genuine detector signals exist. |
| `liveness_status` | string | no | `"passed"` \| `"pending"` \| `"failed"` \| `"insufficient"`. Separate from visual detection. |
| `liveness_reason` | string | — | Present only with a final `"failed"`: `"challenge_failed"` or `"challenge_timeout"`. |
| `visual_deepfake_detection_status` | string | no | `"not_implemented"`. |

Sent on connect and after a check's final facial attempt. A failed check does not change `state` and does not close the socket.

### `challenge`

```json
{
  "type": "challenge",
  "check_id": "server-issued-id",
  "attempt": 1,
  "max_attempts": 2,
  "prompt": "blink_smile",
  "timeout_seconds": 20.0,
  "duration_seconds": 4.0,
  "remaining_seconds": 20.0
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"challenge"` |
| `check_id` | string | no | Server-issued ID of this check. The same for both attempts and unchanged on a reconnect re-issue. Only the checked participant ever receives it. |
| `attempt` | integer | no | 1, or 2 for the second attempt after a failed, timed-out or unjudgeable first one. |
| `max_attempts` | integer | no | Attempts per check (2). |
| `prompt` | string | no | Prompt key, one of §7. |
| `timeout_seconds` | number | no | `CHALLENGE_TIMEOUT_SECONDS` (default 20.0). The full window: the server stops waiting this long after the challenge was **first issued**. Constant across re-issues. |
| `duration_seconds` | number | no | Seconds of video the client should record for this prompt. From the CV engine's `THRESHOLDS[prompt]["duration"]` where defined, else `CHALLENGE_CAPTURE_SECONDS` (default 4.0). |
| `remaining_seconds` | number | no | **What to count down from.** Equals `timeout_seconds` on a first issue; on a reconnect re-issue it is `max(0, timeout_seconds - elapsed since the challenge was first issued)`. Never negative. |

Issued to an authenticated member of a call room when `CHALLENGE_INTERVAL_SECONDS` (default 120 seconds, jittered by ±25%) have elapsed since room join or the previous challenge resolution. Scheduling is independent of detector state and behavioral risk. No second challenge is issued while either challenge type is pending.

Re-issued on reconnect while outstanding, with `prompt`, `timeout_seconds` and `duration_seconds` unchanged and `remaining_seconds` reduced by the time the socket was away. A client must count down from `remaining_seconds`, not `timeout_seconds`: the deadline runs from the original issue, so a resumed challenge has less time than the full window. `remaining_seconds: 0` means the deadline has already passed and the challenge is about to resolve as failed.

### `occlusion_challenge`

```json
{
  "type": "occlusion_challenge",
  "check_id": "server-issued-check-id",
  "attempt": 1,
  "max_attempts": 2,
  "challenge_id": "server-issued-id",
  "prompt": "cover_left_eye",
  "instruction": "Cover your LEFT eye with your hand.",
  "timeout_seconds": 20.0,
  "duration_seconds": 8.0,
  "next_frame_sequence": 1,
  "remaining_seconds": 20.0
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"occlusion_challenge"` |
| `check_id` | string | no | The check's ID, the same for both attempts. Only the checked participant ever receives it. |
| `attempt` | integer | no | 1, or 2 for the second attempt. |
| `max_attempts` | integer | no | Attempts per check (2). |
| `challenge_id` | string | no | Unique server-issued ID of this attempt, reused only when re-issuing it after reconnect. Frames and `occlusion_finish` carry this ID. |
| `prompt` | string | no | One of the six occlusion action keys. |
| `instruction` | string | no | Human-readable instruction for the selected action. |
| `timeout_seconds` | number | no | Server deadline from initial issue. |
| `duration_seconds` | number | no | Client capture duration, capped by the server timeout. |
| `next_frame_sequence` | integer | no | Minimum next sequence, allowing a full page reconnect to resume safely. |
| `remaining_seconds` | number | no | Remaining server deadline, reduced across reconnects. |

The server randomly selects from six hand/face occlusion actions, prevents immediate repetition of the same occlusion type when alternatives exist, and forces at least one occlusion action in every three issued live challenge opportunities. Challenge scheduling and the active evaluator live in the per-call-token record and resume on reconnect. No second challenge is issued while either challenge type is pending.

### `occlusion_progress`

During frame capture the server sends `occlusion_progress` with status `waiting_for_action`, `hand_detected`, `occlusion_verified`, or `insufficient_camera_quality`.

```json
{
  "type": "occlusion_progress",
  "challenge_id": "server-issued-id",
  "status": "hand_detected",
  "reason_code": "target_region_occluded"
}
```

### `occlusion_result`

The attempt's status is `occlusion_verified`, `failed`, or `insufficient_camera_quality`, with a non-sensitive `reason_code`, the `attempt` number, whether it is `final`, and the current call `state`. When `final` is `false`, the second attempt's `occlusion_challenge` (a different action, with different wording) follows at once.

```json
{
  "type": "occlusion_result",
  "challenge_id": "server-issued-id",
  "status": "occlusion_verified",
  "reason_code": "challenge_passed",
  "attempt": 1,
  "final": true,
  "state": "unknown"
}
```

Neither message contains face or hand landmarks, raw frames, biometric baselines, or internal thresholds.

Passing a hand/face challenge requires server-side spatial landmark overlap and the requested temporal sequence. Static-region actions require an initial clear view, consecutive target-region occlusion frames, and a release; movement actions require a directional hand path across the face. Poor-quality or insufficient frames are not treated as suspicious, and no occlusion outcome disconnects the participant.

### Checks in progress

While a participant's check runs (from issue until it ends or its deadline
passes, whichever is first):

- **Nothing reveals the check to the other members.** No message announces
  it, `room_snapshot` carries no check fields, and their `monitoring_update`
  / `trust_dashboard` entries carry no check flag: the others see only the
  held video frame, like a brief network stall. The check state lives on the
  server (the room member record) for the monitor's use.
- The server-side LiveKit monitor **skips their frames**: no behavioural
  analysis, no GenConViT sample, no face re-check. Their outgoing video may be
  a held frame during the check, so nothing new can be judged from it. The
  prompted action is verified only from the frames the participant sends on
  this socket (`challenge_response`, `occlusion_frame`).
- Their `verification_result` and `trust_dashboard` are **held** at the last
  result from before the check, unchanged. The badge
  neither decays nor escalates because of the check. The 15 s verification
  window is not reset, and the check's duration is not counted against the
  freshness of their last behavioural assessment.
- The hold is capped at `deadline_at`. If the deadline passes and the check has
  not ended (for example, this socket dropped), the hold stops and the check
  counts as a failed liveness attempt (`liveness_challenge_failed`, badge
  `red`) until the server resolves it.
- A check has up to two attempts. A failed, timed-out or unjudgeable first
  attempt is followed at once by a second with a prompt from a different
  action family and different wording; the hold continues across both. Only
  the final outcome counts: a pass records a passed liveness outcome, a
  failed or timed-out last attempt a failed one (badge `red` until a later
  check passes), an unjudgeable last attempt nothing. No outcome revokes the
  call token.
- The checked participant's client holds its **published** camera video on
  the last frame from before the check (the LiveKit track's source is
  replaced in place, so the publication and the monitor's window are kept)
  and restores the live camera when the check ends, on its deadline, on any
  error, on disconnect, and when the tab is hidden. It answers the check
  from frames of its own raw camera, sent on this socket: the deliberate
  exception to analysing the received track.
- When it ends, the participant's result is recomputed and published at
  once. Starts and ends are logged server-side (`CHECK_STARTED` /
  `CHECK_ENDED` with the outcome: `"passed"`, `"failed"`, `"insufficient"`,
  `"timed_out"` or `"cancelled"`), never sent to clients. A check's kind is
  `"liveness"` (a `challenge`) or `"occlusion"` (an `occlusion_challenge`).

### `error`

```json
{"type": "error", "detail": "unknown_message_type"}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"error"` |
| `detail` | string | no | Includes `"unknown_message_type"`, `"client_frames_not_authoritative"`, and challenge validation errors. Non-fatal. |

### `monitoring_snapshot`

The snapshot contains one sanitized summary for each authenticated room member.
It includes a `room_id` and `participants` array.

### `monitoring_update`

An update is produced by the server-side LiveKit subscriber after receiving the
participant's published camera track. `participant_identity` must match a
current `room_snapshot.members[].member_id`, and `room_id` must match this
socket's room. The dashboard discards mismatched identities and rooms.

Summaries may contain track status, identity/gaze verification status,
baseline availability, supported behavioral measurements (EAR, blink
frequency, MAR, head pose and gaze), signal quality, behavioral deviation and
risk, and server timestamps. Missing values are `null` or an explicit
unavailable/insufficient status. `visual_deepfake_detection` is a separate,
server-side GenConViT ED-only signal. Its status is `UNAVAILABLE`,
`INSUFFICIENT_DATA`, `PROCESSING`, or `PRELIMINARY_SIGNAL`; the latter means
only that the configured minimum number of valid model observations exists.
It is explicitly uncalibrated and is not an authenticity verdict. The nested
object includes model availability, bounded observation counts, the last
observation time and freshness limit, and queue saturation/drop counters.
Events never include raw logits, probabilities, verdicts, model paths, video,
face encodings, landmarks, or biometric vectors. The worker is disabled unless
explicitly configured and samples quality-approved single-face crops from
server-subscribed LiveKit camera tracks; it does not accept browser-submitted
images or predictions.

`behavioral_risk.reason_codes` starts with an explicit code whenever
`behavioral_deviation` is `null`, checked in this order: `ID_MISMATCH` (no
user record for the identity), `NO_BASELINE`, `BASELINE_PROVISIONAL`,
`STALE_FRAMES` (no valid observation in the last 3 s), `INSUFFICIENT_WINDOW`
(followed by the underlying quality/coverage codes). Live blink features are
not measured (`blink_frequency_per_minute` is `null`): the 5 fps analysis rate
cannot sample blinks. `head_pose.yaw`/`pitch` are unitless face-geometry
proxies; `head_pose.roll` is in degrees.

While the participant's liveness check runs, `verification_result` and
`trust_dashboard` are held unchanged (see "Checks in progress"); no field
says so.

`verification_result` is the single fused per-participant result shown to
users:

| Field | Type | Values |
|---|---|---|
| `status` | string | `"checking"`, `"verified"`, `"unverified"` |
| `reason` | string | `"identity_not_verified"`, `"face_mismatch"`, `"liveness_challenge_failed"`, `"liveness_check_inconclusive"`, `"verification_window_open"`, `"insufficient_signals"`, `"ID_MISMATCH"`, `"NO_BASELINE"`, `"BASELINE_PROVISIONAL"`, `"fused_score_passed"`, `"fused_score_below_threshold"` |

Identity verification is a gate (not verified → `unverified`, no score is
computed). So are two hard overrides: a join face mismatch (`face_mismatch`)
and a latest liveness challenge that failed or timed out
(`liveness_challenge_failed`). A last check that ended without enough camera
evidence to judge (final attempt `insufficient`) records no failure but
makes the result `unverified` with `liveness_check_inconclusive` and a
`yellow` badge until a later check passes. Otherwise the server takes a weighted mean over
the four signals that are available (face match 0.30, behavioral 0.35,
GenConViT 0.15, liveness 0.20), renormalizing the weights over what is present
and never substituting a value for a missing signal. At least 0.55 of weight
must be available, so neither one signal nor face match + liveness alone
decides. `checking` covers only the verification window
(15 s of the current camera track) and, after it, a temporary shortfall of
valid data while a behavioral baseline exists (`insufficient_signals`). Once
the window has elapsed, a participant without a usable baseline is
`unverified` with the reason `ID_MISMATCH`, `NO_BASELINE` or
`BASELINE_PROVISIONAL`. Weights and thresholds are in `backend/verification_fusion.py`;
all are configurable defaults, not calibrated values.

#### `trust_dashboard`

Every `monitoring_update` (and every entry of `monitoring_snapshot`) carries
the participant's Trust Dashboard entry. Updates go to **every member of the
room**, so each participant sees every participant's scores. It is recomputed
at most every 2 seconds per participant and the monitor pushes a participant's
update at most every 2 seconds; an update identical to the last one is not
re-broadcast. Displayed scores (`overall` and each signal's `score`) are an
exponential moving average (alpha 0.3) over updates; the badge comes from the
fused result, with hysteresis on the green boundary (green from the green
minimum, kept down to 0.03 below it).

```json
{
  "trust_dashboard": {
    "overall": 0.87,
    "badge": "green",
    "label": "Verified",
    "reason": "fused_score_passed",
    "signals": {
      "face_match": {"score": 0.8, "available": true, "weight": 0.3},
      "behavioral": {"score": 0.9, "available": true, "weight": 0.35},
      "deepfake": {"score": null, "available": false, "weight": 0.15},
      "liveness": {"score": 1.0, "available": true, "weight": 0.2}
    },
    "updated_at": "2026-11-29T12:00:00+00:00"
  }
}
```

| Field | Type | Notes |
|---|---|---|
| `overall` | number \| null | Weighted mean of the available signals, 2 decimals. `null` while `grey` or under a hard override. |
| `badge` | string | `"green"` (≥ 0.65), `"yellow"` (≥ 0.50), also when `unverified` because the last liveness check was inconclusive, `"red"` (below, or identity / join face / latest liveness challenge failed, or no usable baseline), `"grey"` (window open or too few signals). |
| `label` | string | `"Verified"`, `"Uncertain"`, `"High risk"`, `"Checking"`. |
| `reason` | string | The same code as `verification_result.reason`. |
| `signals.<name>.score` | number \| null | Consistency in [0, 1], 2 decimals; `null` when unavailable. |
| `signals.<name>.available` | boolean | `false` exactly when `score` is `null`. |
| `signals.<name>.weight` | number | Configured weight (before renormalization). |
| `updated_at` | string \| null | When the content last changed (server clock). |

Signals: `face_match` = 1 − face distance / `JOIN_FACE_MATCH_THRESHOLD`
(clamped; the join distance, refreshed every `DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS`
from the server-subscribed track); `behavioral` = 1 − behavioral deviation;
`deepfake` = the GenConViT advisory consistency (`null` while the worker is
disabled or has too few observations); `liveness` = mean of the last 3
challenge outcomes (join gaze pass and in-call passes 1, failed or timed-out
challenges 0).

`verification_result.status` and the badge always agree: `verified` → green
or yellow, `unverified` → red, `checking` → grey. The dashboard never carries
raw face distances, encodings, landmarks, frames, logits, phone numbers or
baseline statistics; per-signal contributions stay in `verification_debug`.

Debug only: when the server sets `DEEPSHIELD_VERIFICATION_DEBUG=true` (unset
means on only with `APP_ENV=development`), each `monitoring_update` also
carries `verification_debug`, shown solely in the `?debug=1` monitoring panel;
the user-facing badge reads `trust_dashboard` only. Leave it
off for any run with real users.

```json
{
  "verification_debug": {
    "score": 0.86,
    "available_weight": 1.0,
    "min_available_weight": 0.55,
    "verified_min_score": 0.5,
    "signals": {
      "face_match": {"value": 0.8, "weight": 0.3, "contribution": 0.24},
      "behavioral": {"value": 0.9, "weight": 0.35, "contribution": 0.315},
      "genconvit": {"value": 0.5, "weight": 0.15, "contribution": 0.075},
      "liveness": {"value": 1.0, "weight": 0.2, "contribution": 0.2}
    },
    "baseline_detail": ["too_few_sessions"]
  }
}
```

`score` and every `contribution` are `null` until a score is computed;
`contribution` is weight-renormalized over the available signals, so the
contributions sum to `score`. `baseline_detail` is the stored profile's
baseline establishment reasons (at most 8).

```json
{
  "verification_result": {"status": "checking", "reason": "verification_window_open"},
  "visual_deepfake_detection_status": "insufficient_data",
  "visual_deepfake_detection": {
    "status": "INSUFFICIENT_DATA",
    "model_available": true,
    "valid_observations": 1,
    "minimum_observations": 3,
    "last_observation_at": "2025-01-01T00:00:00+00:00",
    "maximum_age_seconds": 30.0,
    "queue_saturated": false,
    "dropped_observations": 0,
    "invalid_observations": 0,
    "interpretation": "uncalibrated"
  }
}
```

### `room_snapshot`

```json
{
  "type": "room_snapshot",
  "room_id": "K7M2QX",
  "self_member_id": "9f2c1ab40e77",
  "members": [
    {
      "member_id": "9f2c1ab40e77",
      "name": "Alice",
      "phone_masked": "******3210",
      "identity_verification_status": "verified",
      "gaze_verification_status": "passed",
      "state": "unknown",
      "last_seen": 1789714570.59
    }
  ]
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"room_snapshot"` |
| `room_id` | string | no | 6 chars from `ABCDEFGHJKLMNPQRSTUVWXYZ23456789`. |
| `self_member_id` | string | no | The connecting user's `member_id`. Always present in `members`. |
| `members` | array of object | no | Full membership, including self. |
| `members[].member_id` | string | no | 12 lowercase hex chars. Stable per account. **The member identity — key lists by this.** |
| `members[].name` | string | yes | Display name, fixed at first login. |
| `members[].phone_masked` | string | no | `"******"` + last 4 digits. Display only; **not unique** — two accounts can share it. |
| `members[].identity_verification_status` | string | no | Join-time identity status from the authenticated call member. |
| `members[].gaze_verification_status` | string | no | Join-time gaze/liveness status. |
| `members[].state` | string | no | `"unknown"` \| `"offline"` \| `"stale"`; never a visual authenticity result. |
| `members[].last_seen` | number | no | Unix seconds, float. |

Sent once on connect, only if the call token is in a room. `stale` is computed at read time: `now - last_seen > MEMBER_STALE_SECONDS` (default 30) overrides the stored state.

`member_id` is the only participant identity key. `phone_masked` and `name`
are display-only and must never be used to merge, reconcile, or authorize
participants.

### `member_update`

```json
{
  "type": "member_update",
  "member_id": "9f2c1ab40e77",
  "name": "Alice",
  "phone_masked": "******3210",
  "identity_verification_status": "verified",
  "gaze_verification_status": "passed",
  "state": "unknown"
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"member_update"` |
| `member_id` | string | no | 12 lowercase hex chars. Match against `room_snapshot.members[].member_id`. |
| `name` | string | yes | Display name. |
| `phone_masked` | string | no | Display only. |
| `identity_verification_status` | string | no | Join-time identity status. |
| `gaze_verification_status` | string | no | Join-time gaze/liveness status. |
| `state` | string | no | `"unknown"` \| `"offline"`; never a visual authenticity result. |

Sent to **other** members of the room, never to the member it describes. Emitted on: another member's socket connecting or disconnecting (`offline`). Never carries `"stale"` — staleness is derived by the reader from `last_seen`.

A `member_update` for an unknown `member_id` means a member joined after your snapshot; append it.

---

## 5. Separate monitoring signals

Visual deepfake detection is not implemented. `state` remains `unknown`,
`score` and `signals` remain `null`, and unavailable detector output must not
be converted to GREEN. Behavioral consistency is a quality-aware behavioral
risk indicator, not a deepfake probability or visual-authenticity result.
The only combined result is `monitoring_update.verification_result` with its
`trust_dashboard` (§4): an unavailable signal is excluded from it, never
counted as passing.

Facial liveness challenges are scheduled independently of detector state and
behavioral measurements. No check outcome revokes a call token. Each check's
final outcome feeds the dashboard's liveness score (a failed or timed-out
one also makes the badge red until a later check passes); a final occlusion
result of `insufficient_camera_quality` counts as no evidence.

| Constant | Value | Source |
|---|---|---|
| `HIGH_THRESHOLD` | 0.85 | `escalation.py` |
| `LOW_THRESHOLD` | 0.60 | `escalation.py` |
| `CHALLENGE_INTERVAL_SECONDS` | 120.0 | env, default in `api/main.py` |
| `CHALLENGE_TIMEOUT_SECONDS` | 20.0 | env, default in `api/main.py` |
| `CHALLENGE_CAPTURE_SECONDS` | 4.0 | env, default in `api/main.py` |
| `CHECK_MAX_ATTEMPTS` | 2 | `api/main.py` |
| `CALL_TOKEN_TTL_SECONDS` | 3600 | `api/main.py` |
| `MEMBER_STALE_SECONDS` | 30.0 | env, default in `rooms.py` |
| `ROOM_TTL_SECONDS` | 7200.0 | env, default in `rooms.py` |

The thresholds are retained for the isolated escalation policy but are not
used by the live application until a validated detector returns an explicitly
available score.

---

## 6. Visual detection schema

```json
{"visual_deepfake_detection_status": "not_implemented", "score": null, "signals": null}
```

`ml_signals.score_frame()` returns `status: "not_implemented"` with a null
score and null signals for the legacy call-status detector interface. LiveKit
monitoring separately runs the optional server-side GenConViT ED worker on
sampled, quality-approved crops. It exposes only availability, processing
state, bounded observation counts and queue health; it does not expose a
confidence value, raw logits, calibrated probability, or fake/real verdict.
Behavioral risk remains a separate signal.

---

## 7. Prompt keys

`duration_seconds` per prompt: the value below. `move_closer` and
`continuous_blink_5sec` are never issued in calls (they cannot be done inside
the capture window); they remain enrollment prompts.

| Prompt key | `duration_seconds` |
|---|---|
| `smile_hold_2sec` | 2.0 |
| `blink_hold_3sec` | 3.0 |
| `move_closer` | 5.0 |
| `continuous_blink_5sec` | 5.0 |
| `slow_smile` | 4.0 |
| `blink_smile`, `blink_turn_left`, `blink_turn_right`, `blink_nod` | 4.0 |
| `smile_turn_left`, `smile_turn_right`, `smile_nod` | 4.0 |
| `nod_turn_left`, `nod_turn_right` | 4.0 |
| `raise_eyebrows_left`, `raise_eyebrows_right` | 4.0 |
| `raise_eyebrows_smile`, `raise_eyebrows_nod`, `raise_eyebrows_blink` | 4.0 |
| `open_mouth_blink`, `open_mouth_smile` | 4.0 |
| `open_mouth_turn_left`, `open_mouth_turn_right`, `open_mouth_nod` | 4.0 |
| `nod_smile_together`, `blink_smile_together` | 4.0 |
| `raise_eyebrows_smile_together`, `nod_open_mouth_together` | 4.0 |
| `blink_open_mouth_together`, `raise_eyebrows_open_mouth_together` | 4.0 |
| `blink_raise_eyebrows_together` | 4.0 |

Clients must not hardcode this table: use `duration_seconds` from the `challenge` message.

---

## 8. `/call/signal` (WebRTC signalling relay)

```
ws://<host>/call/signal?token=<call_token>
wss://<host>/call/signal?token=<call_token>
```

Peers are grouped by the call session's **`room_id`**, not by call token. The people in a call hold different call tokens, so the room is what puts them in the same group. Join a room (`POST /call/rooms` or `POST /call/rooms/{room_id}/join`) before connecting.

### Close codes

| Code | Meaning |
|---|---|
| 4401 | Call token unknown, expired, or missing |
| 4403 | Call token revoked (same meaning as on `/call/monitor`) |
| 4409 | Call token is valid but is not in a room — join one first |

All three are sent before the handshake is accepted.

### Relaying

Every JSON message received is forwarded to **every other peer in the same room**, with one field added:

| Field | Type | Set by | Notes |
|---|---|---|---|
| `from` | string | **server** | The sender's `member_id`. Always overwrites any `from` the client supplied. |

Address one peer by including `to`:

| Field | Type | Set by | Notes |
|---|---|---|---|
| `to` | string | client | A `member_id` in the same room. Only that peer receives the message. Omitted or empty → all other peers receive it. Forwarded to the recipient unchanged. |

Example — Alice (`mid-a`) sends:

```json
{"kind": "offer", "sdp": "v=0...", "to": "mid-b"}
```

Bob (`mid-b`) receives, and nobody else does:

```json
{"kind": "offer", "sdp": "v=0...", "to": "mid-b", "from": "mid-a"}
```

The server reads only `to`, sets only `from`, and neither parses nor validates anything else: offer/answer/ICE shapes are entirely between the peers.

### Group lifetime

| Event | Behaviour |
|---|---|
| Last peer disconnects | The group is **kept**. A reconnecting peer lands back in the same group. |
| Room is evicted (`ROOM_TTL_SECONDS`) or deleted | The orphaned group is pruned on the next `/call/signal` connection |
| Non-JSON message | The sender's socket closes; other peers are unaffected |
| Send to a peer fails | That peer is dropped from the group |

A message sent while no other peer is connected is **not** buffered — it is dropped.

## 9. REST routes

Auth column: **JWT** = `Authorization: Bearer <jwt>`; **CALL** = `Authorization: Bearer <call_token>`; **none** = unauthenticated.
Enrollment monitor and prompt responses echo `X-Request-ID`; the backend logs that ID with the method, path, status, and duration. Clients should generate a fresh ID for each request so transport errors can be matched to backend records.

| Method | Path | Auth | Request body | 200 response |
|---|---|---|---|---|
| GET | `/config` | none | — | `{"liveness_test_mode": bool, "action_skip_allowed": bool}` — the frontend shows a fixed TEST MODE banner while `liveness_test_mode` is true, and offers Skip on action prompts only while `action_skip_allowed` (APP_ENV=development) is true |
| POST | `/auth/send-otp` | none | `{"phone": str, "name": str}` | `{"ok": true, "dev_otp": str}` (`dev_otp` only when `APP_ENV=development`) |
| POST | `/auth/verify-otp` | none | `{"phone": str, "otp": str}` | `{"ok": true, "token": str}` |
| GET | `/enroll/challenge` | JWT | — | `{"session_id": str, "prompt_count": int, "countdown_seconds": int, "response_window_ms": float, "network_grace_ms": float, "max_attempts": int, "skip_allowed": bool, "evidence_retention_seconds": int}` — requires an existing authenticated user profile; no action is disclosed until its reveal |
| POST | `/enroll/consent` | JWT | `{"session_id": str, "consent": true}` | `{"ok": true, "consented_at": datetime}` — timestamp and consent version are server-controlled; only the session owner can consent |
| POST | `/enroll/monitor` | JWT | `{"session_id": str, "frame": str}` | `{"ok": true, "face_present": bool, "continuity_ok": bool, "identity_consistent": bool}` — one bounded frame per heartbeat; continuity timestamps are server-generated (on arrival); every 5 s a single-face frame is queued for a background dlib identity sample, so the response never waits for dlib |
| GET | `/enroll/provisional-evidence` | JWT | optional `limit` (1..100) | `{"records": [...]}` — returns only the authenticated participant's sanitized, unexpired attempt metadata |
| GET | `/enroll/reveal?session_id&index` | JWT | — | `{"prompt": str, "instruction": str, "type": str, "param": "left"\|"right"\|null, "revealed_at": float, "attempt": int, "max_attempts": int, "response_window_ms": float, "network_grace_ms": float, "next_attempt_number": int}` or `{"error": str, "dead_reason": str?}` — late reveal of the step's action (each reveal is one attempt; a retry gets a new action); `revealed_at` is server unix **milliseconds**; `error` is `invalid_session` \| `session_expired` \| `invalid_index` \| `step_already_passed` \| `enrollment_already_completed` \| `attempts_exhausted` \| `session_dead` |
| POST | `/enroll/skip-prompt` | JWT | `{"session_id": str, "prompt_index": int}` | `{"ok": false, "detail": "skipped", "commit_blocked": true}` — **404 unless APP_ENV=development**; the step counts as failed and the session can never complete an enrollment (full or partial) |
| POST | `/enroll/verify-prompt` | JWT | `{"session_id": str, "prompt_index": int, "frames": [str], "timestamps": [float], "monotonic_timestamps": [float], "reveal_received_monotonic_ms": float, "attempt_number": int, "monitor_frames": [str], "monitor_timestamps": [float], "reveal_shown_at": float\|null}` | `{"ok": bool, "detail": str, "liveness_ok": bool, "face_match": bool, "distance": float?, "session": {...}?, "attempt": int, "max_attempts": int, "attempts_remaining": int, "session_dead": bool, "dead_reason": str\|null}` — one verify per reveal; `distance` only when the record already had a `face_encoding`; `session` only when the session id resolved; monitor fields remain for older clients |
| GET | `/enroll/gaze-challenge?dot_count&enrollment_session_id?` | JWT | — | `{"session_id": str, "dot_count": int}` — when linked to enrollment, requires recorded owner consent. New gaze sessions are limited per user: `GAZE_JOIN_MAX_NEW_SESSIONS` (3) at join and `GAZE_ENROLL_MAX_NEW_SESSIONS` (6) at enrollment per `GAZE_NEW_SESSION_WINDOW_SECONDS` (600); beyond that **429** `{"detail": "too_many_gaze_attempts"}` with `Retry-After` seconds |
| GET | `/enroll/gaze-calibration` | JWT | — | `{"session_id": str, "dot_count": 32, "calibration": true}` — **development only** (`APP_ENV=development` and `GAZE_VERTICAL_MODE=shadow`, else 404 `calibration_unavailable`). A calibration run: 32 dots, 8 each straight up, down, left and right, shuffled, revealed and verified with the two routes below. Each dot is shown once, passed or not (a second reveal of it returns `error: "calibration_dot_done"`), with no attempt limit and no face check; its `GAZE_*` log lines say `calibration=true`. Never accepted by `/call/join-verify` |
| GET | `/enroll/gaze-reveal?session_id&index` | JWT | — | `{"x": float\|null, "y": float\|null, "revealed_at": float\|null, "sequence": int?, "max_sequences": int?, "sequences_remaining": int?, "error": str?, "reason": str?, "next_index": int?, "dead_reason": str?}` — `x`/`y` each in -1..1 in raw unmirrored frame space, `revealed_at` unix **milliseconds**; retries are per sequence (join 2, enrollment 3): a reveal left unanswered for more than 5 s fails the sequence and returns `error: "gaze_sequence_failed"`, `reason: "reveal_abandoned"`, `next_index: 0`; the last dot of a sequence is never judged in the same direction as all the earlier ones; `error` is `invalid_session` \| `session_expired` \| `invalid_index` \| `challenge_order_required` \| `gaze_sequence_failed` \| `gaze_session_dead` \| `calibration_dot_done` |
| POST | `/enroll/gaze-verify` | JWT | `{"session_id": str, "index": int, "frames": [str], "timestamps": [float], "target_shown_at": float}` — `timestamps` (one per frame, client `Date.now()` ms, strictly increasing) and `target_shown_at` (same clock, within them) are **required**: `target_shown_at` is when the target dot appeared after the centre fixation dot, and frames before it are the gaze baseline | `{"ok": bool, "detail": str, "sequence": int, "max_sequences": int?, "sequences_remaining": int?, "sequence_failed": bool, "next_index": int?, "session_dead": bool, "dead_reason": str\|null, "identity_pending": true?}` — one verify per reveal; a counted miss sets `sequence_failed` and `next_index: 0` (a fresh sequence with new targets, or `session_dead` with `attempts_exhausted` after the last one); `face_the_camera` (not counted) keeps the sequence and `next_index` on the same dot; `sequences_remaining` includes the sequence the client continues with; `identity_pending` means this step's face check is still running in the background (its outcome shows up as `dead_reason` on the next reveal/verify, and `/call/join-verify` waits for it) |
| POST | `/call/join-verify` | JWT | `{"gaze_session_id": str, "frames": [str]}` | `{"ok": true, "call_token": str}` |
| GET | `/call/me` | CALL | — | `{"name": str\|null, "phone_masked": str, "member_id": str, "room_id": str\|null, "state": "unknown", "score": null, "challenge_pending": bool, "liveness_status": str, "visual_deepfake_detection_status": "not_implemented", "revoked": bool}` |
| POST | `/call/rooms` | CALL | — | `{"room_id": str}` |
| POST | `/call/rooms/{room_id}/join` | CALL | — | `{"room_id": str, "members": [member]}` |
| POST | `/call/rooms/{room_id}/livekit-token` | CALL | — | `{"server_url": str, "token": str, "expires_in": 300}` |
| POST | `/call/rooms/{room_id}/leave` | CALL | — | `{"ok": true}` |
| GET | `/call/rooms/{room_id}` | CALL | — | `{"room_id": str, "members": [member]}` |

`member` objects are shaped exactly as `room_snapshot.members[]` (§4).

### Error responses

| Status | `detail` | Routes |
|---|---|---|
| 400 | `phone and name are required` / `phone and otp are required` | `/auth/*` |
| 401 | `missing_token` | any JWT or CALL route with no/malformed header |
| 401 | `invalid_token` / `token_expired` | JWT routes |
| 401 | `invalid_call_token` | CALL routes; includes revoked tokens **except** `/call/me` |
| 403 | `session_not_owned` | `/enroll/*`, `/call/join-verify` — session belongs to another phone |
| 403 | `enrollment_consent_required` | Enrollment gaze/action verification without an owner-consented session |
| 403 | `not_room_member` | `GET /call/rooms/{room_id}`, `POST /call/rooms/{room_id}/livekit-token` |
| 404 | `not_enrolled` | `/call/join-verify` — no record, or a record with no `face_encoding` |
| 404 | `room_not_found` | room routes including `/call/rooms/{room_id}/livekit-token` |
| 503 | `livekit_not_configured` | `POST /call/rooms/{room_id}/livekit-token` when LiveKit is not configured |
| 429 | `otp_cooldown` | `/auth/send-otp` within 30 s of the previous send |

Non-error failures that return **200** with `ok: false`:

| Route | `detail` | Meaning |
|---|---|---|
| `/call/join-verify` | `gaze_check_failed` | `gaze_session_id` missing, unknown, expired, incomplete, or containing a failed dot |
| `/call/join-verify` | `face_mismatch` / `face_inconsistent_across_steps` / `gaze_identity_unverified` | The gaze session was ended by its background face check for this reason |
| `/call/join-verify` | `no_face_detected` / `multiple_faces_detected` | Same rule as a gaze step: under 80% of the join frames show exactly one face, or any join frame shows several faces (MediaPipe, every join frame) |
| `/call/join-verify` | `No face landmarks detected` | A frame was supplied and no face was found in it |
| `/call/join-verify` | `gaze_identity_unverified` / `gaze_steps_different_faces` / `join_face_differs_from_gaze_steps` / `face_mismatch` | In every mode: a gaze step has no face evidence, two steps are different faces, the join frames differ from the steps, or a step or join frame is not the enrolled face |
| `/enroll/gaze-verify` | `invalid_session` / `invalid_index` / `not_revealed` / `No frames received` | — |
| `/enroll/gaze-verify` | `face_mismatch` / `face_inconsistent_across_steps` / `gaze_identity_unverified` (as `dead_reason`) | Join gaze session only, found by the background face check: a sampled frame is not the enrolled face, a step is a different face from another step, or a passed step's samples could not be encoded. Kills the session |
| `/enroll/gaze-verify` | `no_face_detected` / `multiple_faces_detected` / `not_enrolled` | Join gaze session only: under 80% of frames show exactly one face, a sampled frame has no face for dlib, any frame shows several faces, or the account has no enrolled face. Costs the attempt |
| `/enroll/gaze-verify` | `gaze_session_dead` | The session used all its sequences (`dead_reason: attempts_exhausted`) or failed a face check; request a new `/enroll/gaze-challenge` |
| `/enroll/gaze-verify` | `invalid_timing` | The capture's timing is missing or implausible: no `target_shown_at`, timestamps missing, not increasing or not around `target_shown_at`, the target shown before the server revealed it, a timestamp in the future, an upload long after its capture (`GAZE_MAX_UPLOAD_DELAY_MS`), or a capture longer than `GAZE_MAX_CAPTURE_MS`. Each client/server clock comparison allows `GAZE_CLOCK_SKEW_MS` (3000). Costs the attempt; the exact reason is logged server-side (`GAZE_TIMING`) |
| `/enroll/gaze-verify` | `face_the_camera` | The head was turned too far (median \|yaw\| over `GAZE_MAX_ABS_YAW`) to judge the eyes. **Not counted** as an attempt; reveal again |

### Route-specific notes

- Face encodings everywhere (enrollment steps and templates, the enrollment heartbeat, gaze steps, join) use one path: MediaPipe on every frame for face count and box, then dlib at that box (`known_face_locations`, no dlib detector, `num_jitters=1`, face scaled to 150 px) on a single background worker. An enrollment step samples 3 evenly spaced single-face frames plus both frames around any face-box jump; any frame with several faces fails the step; for re-enrollment every sample must match the stored face, for a first enrollment the samples must match each other.
- Enrollment action prompts: the client shows a 3 s "Get ready" countdown that reveals nothing, then calls `/enroll/reveal`, starts capturing immediately, and submits `/enroll/verify-prompt` for that reveal. The server records its own reveal time and refuses (as a failed attempt) a verify received more than the response window (`ACTION_RESPONSE_WINDOW_MS`, default 4000; time-based prompts that need longer get their required duration + 1 s) plus `ACTION_NETWORK_GRACE_MS` (default 1500) after it (`response_window_expired`), one without capture timing (`capture_timing_required`), or one whose frame `monotonic_timestamps` fall outside `[reveal_received_monotonic_ms, +window]` (250 ms tolerance) or claim more time than the server saw pass (`frames_outside_response_window`). A verify with no outstanding reveal answers `not_revealed`. Each step allows 2 attempts; failing the second kills the session (`dead_reason: "attempts_exhausted"`) and the client starts over with a new `/enroll/challenge`. Every reveal, attempt and skip is logged (`ACTION_REVEAL` / `ACTION_ATTEMPT` / `ACTION_SKIP`, logger `deepshield.liveness_action`).

- `POST /call/rooms/{room_id}/leave` is idempotent: 200 `{"ok": true}` for an unknown room, and for a caller who was never a member.
- `GET /call/me` returns 200 with `revoked: true` for a revoked call token. Every other CALL route returns 401 for one.
- Gaze check known limits: (1) head pose is not compensated beyond rejecting a face turned past `GAZE_MAX_ABS_YAW`; the measure is the iris position within the eye, so a head turned partly toward the dot reduces the measured movement. (2) Vertical gaze is not judged by default (`GAZE_VERTICAL_MODE=off`): every target is judged on horizontal movement and straight up/down targets are not shown, because live vertical readings were not consistent. `shadow` (development only) shows all 8 directions, judges x only and passes straight up/down unjudged; `on` judges both axes. The vertical measure (iris offset from the eye-corner line) is logged in every mode; `backend/scripts/analyze_gaze_vertical.py` reports from those logs whether it can be turned on. (3) Eye movement starting less than `GAZE_MIN_REACTION_MS` (120) or more than `GAZE_MAX_REACTION_MS` (1000) after the target appeared fails the attempt; timed captures only.
- `POST /call/join-verify` requires a gaze session that has passed **every** dot, created via `/enroll/gaze-challenge` and verified via `/enroll/gaze-reveal` + `/enroll/gaze-verify` within `SESSION_TIMEOUT_SECONDS` (600 s).
- Gaze attempts: each dot index allows 2 attempts (one reveal, then at most one verify). After that, or after a face check fails on a join gaze session, the session is dead and the client must request a new challenge with new random targets. Every reveal and verify is logged as a `GAZE_REVEAL` / `GAZE_ATTEMPT` line on the `deepshield.gaze` logger.
- Join gaze sessions (not linked to an enrollment session) bind every step to the enrolled face, in every mode: `LIVENESS_TEST_MODE` relaxes only action-prompt thresholds. Per step, MediaPipe counts faces on every frame: any frame with several faces fails the attempt, and at least 80% of frames must show exactly one face (frames with no face are tolerated below that). dlib then encodes 3 evenly spaced single-face frames, plus both frames around every face-box jump between consecutive single-face frames (centre shift over 25% of the earlier box width, or area change over 40%), at MediaPipe's face box (no dlib detector, `num_jitters=1`, image downscaled so the face is 150 px wide). This runs in a background worker while the next dot is shown; any sample beyond `JOIN_FACE_MATCH_THRESHOLD` of the enrolled encoding, or a step mean beyond the threshold of another step, kills the session. `/call/join-verify` waits for every pending check before claiming the session, re-checks the steps, applies the gaze step's face rules to the join frames (no frame with several faces, at least 80% with exactly one face), and encodes 3 evenly spaced join frames (plus jump neighbours) that must each match the enrolled face, with their mean matching every step.
- Enrollment camera processing starts only after `POST /enroll/consent`; the server also checks consent before processing linked gaze and action frames. Failed or incomplete action attempts are isolated in `provisional_verification_evidence`, expire via the MongoDB TTL index, and contain no frames, encodings, landmarks, or feature vectors.
- `GET /enroll/provisional-evidence` derives the participant from the JWT and only returns that participant's unexpired sanitized metadata. The shared dashboard does not receive these records.
- Join verification requires at least two dots; a successfully used gaze session cannot be reused.
- Joining a room you are already in replaces your entry in place and resets your state to `offline` until your monitor socket connects.
- `POST /call/rooms/{room_id}/livekit-token` requires the caller's call token to be bound to that room and a current room member. The token uses the server-issued `member_id`, expires after 300 seconds, and grants room-scoped camera/microphone publishing and subscription only. It does not grant data publishing or room administration; the API secret is never returned.
- `name` is write-once, set from the first OTP that creates the user record. Later logins with a different name do not change it, and the JWT carries the stored name.

## Shared participant analysis contract (schema only)

Phase 0 defines a versioned Pydantic contract in
`backend/api/security_event.py`; it does not add an event WebSocket or
dashboard fan-out. Client submissions omit `participant_id`, `source`, and
`server_received_at`. The backend constructs those values from authenticated
room context and sets `source` to `participant_reported`.

```json
{
  "schema_version": "1.0",
  "meeting_id": "meeting-opaque-id",
  "participant_id": "server-member-id",
  "assessment_sequence": 7,
  "server_received_at": "2026-11-25T18:00:00Z",
  "claimed_observation_time": "2026-11-25T17:59:58Z",
  "source": "participant_reported",
  "model_version": "local-worker-1",
  "processing_status": "ready",
  "evidence_sufficiency": "sufficient",
  "risk_summary": {
    "status": "low_risk",
    "score": 0.18
  },
  "reason_codes": ["quality_ok"]
}
```

Only the sanitized status/score summary and reason codes are in this contract.
Raw face encodings, personal behavioral baselines, landmarks, biometric
feature arrays, and video frames are forbidden fields. The provenance label
does not attest that a client model actually ran; the summary remains
participant-reported.
