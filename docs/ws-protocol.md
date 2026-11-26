# DeepShield `/call/monitor` protocol

Contract for clients (browser app, browser extension). Version: matches backend commit adding `/call/me`.

---

## 1. Tokens

| Token | Issued by | Sent as | Lifetime |
|---|---|---|---|
| JWT | `POST /auth/verify-otp` | `Authorization: Bearer <jwt>` | `ACCESS_TOKEN_EXPIRE_MINUTES` (default 60 min) |
| call token | `POST /call/join-verify` | `Authorization: Bearer <call_token>`, or `?token=` on the WebSocket | `CALL_TOKEN_TTL_SECONDS` = 3600 s, or until revoked |

JWT claims: `phone` (string), `name` (string or null), `iat` (int, unix s), `exp` (int, unix s). Algorithm `JWT_ALGORITHM` (default `HS256`).

A call token is bound to one user and holds the live escalation state. It is revoked permanently when the escalation state reaches `red`. Recovery is a new `POST /call/join-verify`.
WebSocket payloads are subject to `MAX_WS_MESSAGE_BYTES`, per-token message
limits, and per-token frame limits. Image payloads must be valid JPEG or PNG,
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

1. `room_snapshot` — only if the call token is currently in a room.
2. `status` — always. State is `green` on a first connect, or the resumed state on a reconnect.
3. `challenge` or `occlusion_challenge` — if one was outstanding when the socket dropped.

A legacy challenge whose `timeout_seconds` elapsed while the socket was disconnected is resolved as failed *before* step 2, so the first `status` may be `red` (and is then immediately followed by a 4403 close). An occlusion challenge times out to a separate `occlusion_result`; it does not independently revoke the call token.

### Close codes

| Code | Meaning | Client action |
|---|---|---|
| 4401 | Call token unknown, expired (past TTL), or missing | Re-run `POST /call/join-verify`. Message: "Session expired, re-verify" |
| 4403 | Call token revoked by a `red` escalation | Re-run `POST /call/join-verify`. Message: "Verification failed — you must re-verify to rejoin" |
| 1000 | Normal closure (client-initiated) | None |
| other / abnormal | Transport failure | Reconnect with the same token, backoff 1 s, 2 s, 4 s, max 3 attempts, then treat as 4401 |

4401 and 4403 are sent **before** the handshake is accepted when the token is bad at connect time; 4403 is sent **after** accept when a live session escalates to red.

---

## 3. Client → server messages

All messages are JSON objects with a `type` field.

### `frame`

```json
{
  "type": "frame",
  "frame": "data:image/jpeg;base64,...",
  "debug_score": 0.7
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `type` | string | yes | `"frame"` |
| `frame` | string | yes | JPEG data URL or bare base64 PNG/JPEG. Invalid or oversized images receive `error: invalid_frame` and are not scored. |
| `debug_score` | number | no | 0..1. Overrides the computed score. Honoured only when `APP_ENV=development` and `DEBUG_METRICS=1`, or when `APP_ENV=development` and `DEBUG_METRICS` is unset. Ignored otherwise. |

Every `frame` produces exactly one `status` reply, and may be followed by a `challenge`.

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
| `passed` | boolean | no | Client-asserted result. Honoured only when `APP_ENV=development` and `DEBUG_METRICS=1`, or when `APP_ENV=development` and `DEBUG_METRICS` is unset — the same gate as `debug_score` on `frame`. Ignored entirely otherwise. When it is honoured the server logs a `WARNING` (`challenge_response.passed honoured (debug)`) and `frames` is not evaluated. |

Outside the debug gate the result is server-decided: `frames` are run through the CV engine against the active prompt, and a response whose `frames` are absent, empty, or contain no detectable face resolves as **failed** regardless of `passed`.

Join gaze sessions must contain at least `GAZE_JOIN_DOT_COUNT` dots (currently
2), reveal and verify each dot in order, and pass every dot using server-side
gaze analysis. The join gate consumes a valid session once. A client-supplied
`passed` field is not part of the gaze verification request and is rejected.

A failed response from `yellow` sends the state to `red`, which revokes the call token and closes the socket 4403.

Produces exactly one `status` reply.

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

`occlusion_finish` closes the active capture window for that challenge. A missing, stale, already completed, or mismatched challenge ID is rejected. Occlusion outcomes are informational and do not alone revoke a call token.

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
  "state": "green",
  "score": 0.95,
  "signals": {"face_match": 0.96, "genconvit": 0.94, "geometry": 0.93}
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"status"` |
| `state` | string | no | `"green"` \| `"yellow"` \| `"red"` |
| `score` | number | yes | 0..1. `null` for statuses not produced by a frame (opening status, challenge resolutions, timeouts). |
| `signals` | object | yes | See §6. `null` whenever `score` is `null`. |

Sent: once on connect, once per `frame`, once per `challenge_response`, once per challenge timeout. A `status` with `state: "red"` is always the last message on the socket, followed by close 4403.

### `challenge`

```json
{
  "type": "challenge",
  "prompt": "blink_smile",
  "timeout_seconds": 20.0,
  "duration_seconds": 5.0,
  "remaining_seconds": 20.0
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"challenge"` |
| `prompt` | string | no | Prompt key, one of §7. |
| `timeout_seconds` | number | no | `CHALLENGE_TIMEOUT_SECONDS` (default 20.0). The full window: the server stops waiting this long after the challenge was **first issued**. Constant across re-issues. |
| `duration_seconds` | number | no | Seconds of video the client should record for this prompt. From the CV engine's `THRESHOLDS[prompt]["duration"]` where defined, else 5.0. |
| `remaining_seconds` | number | no | **What to count down from.** Equals `timeout_seconds` on a first issue; on a reconnect re-issue it is `max(0, timeout_seconds - elapsed since the challenge was first issued)`. Never negative. |

Issued when: the state transitions into `yellow`, or the state is `green` and `CHALLENGE_INTERVAL_SECONDS` (default 120) have passed since the last challenge.

Re-issued on reconnect while outstanding, with `prompt`, `timeout_seconds` and `duration_seconds` unchanged and `remaining_seconds` reduced by the time the socket was away. A client must count down from `remaining_seconds`, not `timeout_seconds`: the deadline runs from the original issue, so a resumed challenge has less time than the full window. `remaining_seconds: 0` means the deadline has already passed and the challenge is about to resolve as failed.

### `occlusion_challenge`

```json
{
  "type": "occlusion_challenge",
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
| `challenge_id` | string | no | Unique server-issued ID, reused only when re-issuing this pending challenge after reconnect. |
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

The final status is `occlusion_verified`, `failed`, or `insufficient_camera_quality`, with a non-sensitive `reason_code` and the current call `state`.

```json
{
  "type": "occlusion_result",
  "challenge_id": "server-issued-id",
  "status": "occlusion_verified",
  "reason_code": "challenge_passed",
  "state": "green"
}
```

Neither message contains face or hand landmarks, raw frames, biometric baselines, or internal thresholds.

Passing a hand/face challenge requires server-side spatial landmark overlap and the requested temporal sequence. Static-region actions require an initial clear view, consecutive target-region occlusion frames, and a release; movement actions require a directional hand path across the face. Poor-quality or insufficient frames are not treated as suspicious and one failed occlusion challenge does not disconnect the participant.

### `error`

```json
{"type": "error", "detail": "unknown_message_type"}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"error"` |
| `detail` | string | no | Currently only `"unknown_message_type"`. Non-fatal; the socket stays open. |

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
      "state": "green",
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
| `members[].state` | string | no | `"green"` \| `"yellow"` \| `"red"` \| `"offline"` \| `"stale"` |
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
  "state": "yellow"
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"member_update"` |
| `member_id` | string | no | 12 lowercase hex chars. Match against `room_snapshot.members[].member_id`. |
| `name` | string | yes | Display name. |
| `phone_masked` | string | no | Display only. |
| `state` | string | no | `"green"` \| `"yellow"` \| `"red"` \| `"offline"` |

Sent to **other** members of the room, never to the member it describes. Emitted on: another member's socket connecting, their state changing, their socket disconnecting (`offline`), and their token being revoked (`red`). Never carries `"stale"` — staleness is derived by the reader from `last_seen`.

A `member_update` for an unknown `member_id` means a member joined after your snapshot; append it.

---

## 5. Escalation state machine

Per call token. Survives socket reconnects; reset only by a new call token.

```
score >= 0.85                 -> green
0.60 <= score < 0.85          -> yellow   (challenge issued)
score < 0.60                  -> red      (terminal)

challenge_response passed,   from yellow -> green
challenge_response failed,   from yellow -> red
challenge timeout,           from yellow -> red
```

| Constant | Value | Source |
|---|---|---|
| `HIGH_THRESHOLD` | 0.85 | `escalation.py` |
| `LOW_THRESHOLD` | 0.60 | `escalation.py` |
| `CHALLENGE_INTERVAL_SECONDS` | 120.0 | env, default in `api/main.py` |
| `CHALLENGE_TIMEOUT_SECONDS` | 20.0 | env, default in `api/main.py` |
| `CALL_TOKEN_TTL_SECONDS` | 3600 | `api/main.py` |
| `MEMBER_STALE_SECONDS` | 30.0 | env, default in `rooms.py` |
| `ROOM_TTL_SECONDS` | 7200.0 | env, default in `rooms.py` |

`red` is terminal: the token is revoked, the room is told, the socket closes 4403, and the record is kept only so a reconnect can be answered 4403 instead of 4401.

---

## 6. `signals` schema

```json
{"face_match": 0.96, "genconvit": 0.94, "geometry": 0.93}
```

| Key | Type | Range | Meaning |
|---|---|---|---|
| `face_match` | number | 0..1 | Similarity to the enrolled face encoding. Higher is more likely the enrolled person. |
| `genconvit` | number | 0..1 | GenConViT deepfake-detection confidence. Higher is more likely genuine. |
| `geometry` | number | 0..1 | Facial-geometry plausibility. Higher is more likely a real 3D face. |

**PLACEHOLDER.** `ml_signals.score_frame()` is a stub: it ignores the frame and returns constant `score: 0.95` with constant signals `{face_match: 0.96, genconvit: 0.94, geometry: 0.93}`. Keys and ranges above are the contract and will not change; the values are not real until `ml_signals` is implemented. Until then, `debug_score` is the only way to drive the state machine.

---

## 7. Prompt keys

`duration_seconds` per prompt: the value below.

| Prompt key | `duration_seconds` |
|---|---|
| `smile_hold_2sec` | 2.0 |
| `blink_hold_3sec` | 3.0 |
| `move_closer` | 5.0 |
| `continuous_blink_5sec` | 5.0 |
| `slow_smile` | 4.0 |
| `blink_smile`, `blink_turn_left`, `blink_turn_right`, `blink_nod` | 5.0 |
| `smile_turn_left`, `smile_turn_right`, `smile_nod` | 5.0 |
| `nod_turn_left`, `nod_turn_right` | 5.0 |
| `raise_eyebrows_left`, `raise_eyebrows_right` | 5.0 |
| `raise_eyebrows_smile`, `raise_eyebrows_nod`, `raise_eyebrows_blink` | 5.0 |
| `open_mouth_blink`, `open_mouth_smile` | 5.0 |
| `open_mouth_turn_left`, `open_mouth_turn_right`, `open_mouth_nod` | 5.0 |
| `nod_smile_together`, `blink_smile_together` | 5.0 |
| `raise_eyebrows_smile_together`, `nod_open_mouth_together` | 5.0 |
| `blink_open_mouth_together`, `raise_eyebrows_open_mouth_together` | 5.0 |
| `blink_raise_eyebrows_together` | 5.0 |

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
| 4403 | Call token revoked by a `red` escalation (same meaning as on `/call/monitor`) |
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
| POST | `/auth/send-otp` | none | `{"phone": str, "name": str}` | `{"ok": true, "dev_otp": str}` (`dev_otp` only when `APP_ENV=development`) |
| POST | `/auth/verify-otp` | none | `{"phone": str, "otp": str}` | `{"ok": true, "token": str}` |
| GET | `/enroll/challenge` | JWT | — | `{"session_id": str, "prompts": [{"id": int, "type": str, "instruction": str, "max_duration_ms": int}], "evidence_retention_seconds": int}` — requires an existing authenticated user profile |
| POST | `/enroll/consent` | JWT | `{"session_id": str, "consent": true}` | `{"ok": true, "consented_at": datetime}` — timestamp and consent version are server-controlled; only the session owner can consent |
| POST | `/enroll/monitor` | JWT | `{"session_id": str, "frame": str}` | `{"ok": true, "face_present": bool, "continuity_ok": bool, "identity_consistent": bool}` — one bounded frame per heartbeat; continuity timestamps are server-generated |
| GET | `/enroll/provisional-evidence` | JWT | optional `limit` (1..100) | `{"records": [...]}` — returns only the authenticated participant's sanitized, unexpired attempt metadata |
| GET | `/enroll/reveal?session_id&index` | JWT | — | `{"param": "left"\|"right"\|null, "revealed_at": float\|null, "next_attempt_number": int?, "error": str?}` — attempt number is server-derived; `revealed_at` is unix **milliseconds** |
| POST | `/enroll/verify-prompt` | JWT | `{"session_id": str, "prompt_index": int, "frames": [str], "timestamps": [float], "monitor_frames": [str], "monitor_timestamps": [float], "reveal_shown_at": float\|null}` | `{"ok": bool, "detail": str, "liveness_ok": bool, "face_match": bool, "distance": float?, "session": {"continuity_ok": bool, "identity_consistent": bool, ...}?}` — `distance` only when the record already had a `face_encoding`; `session` only when the session id resolved; monitor fields remain for older clients |
| GET | `/enroll/gaze-challenge?dot_count&enrollment_session_id?` | JWT | — | `{"session_id": str, "dot_count": int}` — when linked to enrollment, requires recorded owner consent |
| GET | `/enroll/gaze-reveal?session_id&index` | JWT | — | `{"x": float\|null, "y": float\|null, "revealed_at": float\|null, "error": str?}` — `x`/`y` each in -1..1 in raw unmirrored frame space, `revealed_at` unix **milliseconds**; `error` is `invalid_session` \| `session_expired` \| `invalid_index` |
| POST | `/enroll/gaze-verify` | JWT | `{"session_id": str, "index": int, "frames": [str], "timestamps": [float]}` | `{"ok": bool, "detail": str}` |
| POST | `/call/join-verify` | JWT | `{"gaze_session_id": str, "frames": [str]}` | `{"ok": true, "call_token": str}` |
| GET | `/call/me` | CALL | — | `{"name": str\|null, "phone_masked": str, "member_id": str, "room_id": str\|null, "state": str, "score": float\|null, "challenge_pending": bool, "revoked": bool}` |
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
| `/call/join-verify` | `No face landmarks detected` | A frame was supplied and no face was found in it |
| `/enroll/gaze-verify` | `invalid_session` / `invalid_index` / `not_revealed` / `No frames received` | — |

### Route-specific notes

- `POST /call/rooms/{room_id}/leave` is idempotent: 200 `{"ok": true}` for an unknown room, and for a caller who was never a member.
- `GET /call/me` returns 200 with `revoked: true` for a revoked call token. Every other CALL route returns 401 for one.
- `POST /call/join-verify` requires a gaze session that has passed **every** dot, created via `/enroll/gaze-challenge` and verified via `/enroll/gaze-reveal` + `/enroll/gaze-verify` within `SESSION_TIMEOUT_SECONDS` (600 s).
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
