# DeepShield `/call/monitor` protocol

Contract for clients (browser app, browser extension). Version: matches the backend commit that made `score_frame` a real face match (smoothed escalation, join-time face match, no periodic challenge).

---

## 1. Tokens

| Token | Issued by | Sent as | Lifetime |
|---|---|---|---|
| JWT | `POST /auth/verify-otp` | `Authorization: Bearer <jwt>` | `ACCESS_TOKEN_EXPIRE_MINUTES` (default 60 min) |
| call token | `POST /call/join-occlusion` (or `POST /call/join-verify` when occlusion prompts are off), §10 | `Authorization: Bearer <call_token>`, or `?token=` on the WebSocket | `CALL_TOKEN_TTL_SECONDS` = 3600 s, or until revoked |

JWT claims: `phone` (string), `name` (string or null), `iat` (int, unix s), `exp` (int, unix s). Algorithm `JWT_ALGORITHM` (default `HS256`).

A call token is bound to one user and holds the live escalation state. It is revoked permanently when the escalation state reaches `red`. Recovery is a new join (§10). A token from a join whose occlusion prompt failed under `OCCLUSION_FAILURE_ACTION = "yellow_flag"` starts `yellow` with `flag: "recheck_failed"` and no challenge outstanding.

---

## 2. Connect

```
ws://<host>/call/monitor?token=<call_token>
wss://<host>/call/monitor?token=<call_token>      # when the page is https
```

`token` is a required query parameter. There is no `Authorization` header on the WebSocket handshake.

On accept, the server sends, in order:

1. `room_snapshot` — only if the call token is currently in a room.
2. `status` — always. State is `green` on a first connect (`yellow` for a token from a flagged join, §10), or the resumed state on a reconnect.
3. `challenge` — only if a challenge was outstanding when the socket dropped.

A challenge whose `timeout_seconds` elapsed while the socket was disconnected is resolved as failed *before* step 2, so the first `status` may be `red` (and is then immediately followed by a 4403 close).

### Close codes

| Code | Reason | Meaning | Client action |
|---|---|---|---|
| 4401 | `session_expired` | Call token unknown, expired (past TTL), or missing | Re-run `POST /call/join-verify`. Message: "Session expired, re-verify" |
| 4403 | `verification_failed` | Call token revoked by a `red` escalation | Re-run `POST /call/join-verify`. Message: "Verification failed — you must re-verify to rejoin" |
| 1000 | | Normal closure (client-initiated) | None |
| 1008 | `rate_limit_exceeded` / `frame_rate_limit_exceeded` | Over the per-participant message or frame budget | Treat as transport failure |
| 1009 | `message_too_large` | A message over `MAX_WS_MESSAGE_BYTES` | Treat as transport failure |
| other / abnormal | | Transport failure | Reconnect with the same token, backoff 1 s, 2 s, 4 s, max 3 attempts, then treat as 4401 |

The server always **accepts the socket first** and then closes with the code and the reason string above, both when the token is bad at connect time and when a live session escalates to `red`. A close sent before the handshake would reach a browser as a failed upgrade (`CloseEvent.code` 1006, empty `reason`), indistinguishable from a network failure. Browser clients read `CloseEvent.code` and `CloseEvent.reason`; either one identifies the case.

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
| `frame` | string | yes | JPEG data URL or bare base64. An undecodable value is treated like a frame with no face (`signals.reason: "bad_frame"`). |
| `frame_id` | string | no | Behavioural indicator only (with `frame_sequence` and `monotonic_timestamp_ms`; all three or none). Unique per frame, at most 128 chars. |
| `frame_sequence` | integer | no | Behavioural indicator only. Non-negative, increasing. |
| `monotonic_timestamp_ms` | number | no | Behavioural indicator only. Client monotonic clock (`performance.now()`), ms. |
| `debug_score` | number | no | 0..1. Replaces the computed score (the frame is not scored; `signals.reason: "debug"`). It still goes through the smoothing window. Honoured **only** when `DEBUG_METRICS=1` is set explicitly; unset, `0` or any other value means off, in every `APP_ENV`. Ignored otherwise. |

**Frame watchdog.** A call token whose monitor socket receives no `frame` for `FRAME_WATCHDOG_SECONDS` (4.0) while `green` is treated exactly like no face: it goes `yellow` (status `signals.reason: "frame_timeout"`) and gets the usual challenge, or `red` past the yellow-episode cap (§5). The server checks this on its own timer, not only when a message arrives, and other message types do not count. A `challenge_response` counts as frames, and the window restarts when a challenge resolves. The clock belongs to the call token and starts at its first monitor connection, so reconnecting does not reset it. A client therefore cannot keep a `green` badge by going silent, or by reconnecting repeatedly.

Frames are scored one at a time, off the server's event loop. A `frame` that arrives while another is being scored waits in a single slot; a newer `frame` replaces it and the replaced one is **dropped without a reply**. So every *scored* frame produces exactly one `status` (possibly followed by a `challenge`), and a client sending faster than the server scores gets fewer replies than frames. Nothing is queued beyond one waiting frame.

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
| `frames` | array of string | no | Frames of the user performing the prompt. Evaluated server-side for the action **and** the face. **This is what decides the result.** At most 150 are read. |
| `passed` | boolean | no | Client-asserted result. Honoured **only** when `DEBUG_METRICS=1` is set explicitly; unset, `0` or any other value means off, in every `APP_ENV`. This is the same gate as `debug_score` on `frame`. Ignored entirely otherwise. When it is honoured the server logs a `WARNING` (`challenge_response.passed honoured (debug)`) and `frames` is not evaluated. |

Outside the debug gate the result is server-decided, and the challenge passes only if **both** hold:

1. **Action**: the CV engine finds the active prompt performed across `frames`.
2. **Face**: up to `JOIN_MAX_FRAMES` frames, sampled evenly across `frames`, pass the same face check as `/call/join-verify`: at least `JOIN_MIN_MATCHING_FRAMES` score `>= HIGH_THRESHOLD`, none scores below `LOW_THRESHOLD`, none shows two faces.

So a live person performing the action is not enough: it must be the enrolled person. A response whose `frames` are absent or empty fails regardless of `passed`. The reason is reported in the resulting status's `detail` (§4).

For an **occlusion** challenge (`kind: "occlusion"`, §4) the same two conditions apply, adapted to a hand over the face:

1. **Action**: the frames, in order, show the requested region covered by a hand for at least 3 consecutive frames after it was first seen clear, then released for at least 2 (or, for `move_hand_*`, a hand sweeping across the face in the stated direction). MediaPipe face mesh + hands, per frame, with a lighting check.
2. **Face**: only frames where the face is **fully visible** (face landmarks found and no hand detected) are face-checked, with the same rule as above. A face partly under a hand is never compared.

A failed response to a **regular** challenge from `yellow` sends the state to `red`, which revokes the call token and closes the socket 4403. A failed (or timed-out) **occlusion** challenge follows `OCCLUSION_FAILURE_ACTION` (§5): by default the state stays `yellow` and the room sees `flag: "recheck_failed"`. A response sent when no challenge is outstanding changes nothing.

The frames are evaluated off the event loop. Produces exactly one `status` reply.

### Unknown types

Any other `type` produces `{"type": "error", "detail": "unknown_message_type"}`. Non-JSON payloads close the socket.

---

## 4. Server → client messages

### `status`

```json
{
  "type": "status",
  "state": "green",
  "score": 0.97,
  "signals": {"face_match": 0.97, "face_distance": 0.388, "face_count": 1, "reason": "match"}
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"status"` |
| `state` | string | no | `"green"` \| `"yellow"` \| `"red"` |
| `score` | number | yes | 0..1. `null` for statuses not produced by a frame (opening status, challenge resolutions, timeouts), and for frame statuses with no comparable face (`signals.reason` other than `match` or `debug`). |
| `signals` | object | yes | See §6. Present on every status produced by a frame, even when `score` is `null`; `null` on the others. |
| `detail` | string | absent | Present **only** on a status that resolves a challenge (response or timeout). Why it resolved that way; see the table below. |

| `detail` | Meaning | Resulting state |
|---|---|---|
| `passed` | Action performed and face matched | `green` |
| `action_failed` | Face matched, prompt not performed | `red` (occlusion: see below) |
| `face_mismatch` | A sampled frame was a definite mismatch, or too few were confident matches | `red` (occlusion: see below) |
| `no_face` | No sampled frame held a comparable face | `red` (occlusion: see below) |
| `multiple_faces` | A sampled frame showed two or more faces | `red` (occlusion: see below) |
| `no_frames` | `frames` absent or empty | `red` (occlusion: see below) |
| `no_challenge` | No challenge was outstanding (no state change) | unchanged |
| `timeout` | No response within the deadline | `red` (occlusion: see below) |

For an occlusion challenge every failure above resolves per `OCCLUSION_FAILURE_ACTION`: `"yellow_flag"` (default) leaves the state `yellow` and sets the member's `flag` to `"recheck_failed"`; `"red"` sends it to `red` like a regular failure.
| `debug_passed` / `debug_failed` | `passed` honoured under the debug gate | `green` / `red` |

Sent: once on connect, once per scored `frame` (see §3 on dropped frames), once per `challenge_response`, once per challenge timeout, once when the frame watchdog fires. A `status` with `state: "red"` is always the last message on the socket, followed by close 4403.

### `challenge`

```json
{
  "type": "challenge",
  "prompt": "cover_left_eye",
  "kind": "occlusion",
  "instruction": "Cover your LEFT eye with your hand.",
  "reason": "yellow",
  "timeout_seconds": 20.0,
  "duration_seconds": 5.0,
  "remaining_seconds": 20.0
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"challenge"` |
| `prompt` | string | no | Prompt key, one of §7. |
| `kind` | string | no | `"occlusion"` for an occlusion prompt (§7), else `"regular"`. |
| `instruction` | string | no | Text to show the user. |
| `reason` | string | no | `"yellow"` (the member's own state entered `yellow`) or `"recheck"` (another member pressed re-check, §9). Shown to this member only. (`"join"` appears only in the `challenge` object of the `/call/join-verify` response, §10.) |
| `timeout_seconds` | number | no | `CHALLENGE_TIMEOUT_SECONDS` (default 20.0). The full window: the server stops waiting this long after the challenge was **first issued**. Constant across re-issues. |
| `duration_seconds` | number | no | Seconds of video the client should record for this prompt. `OCCLUSION_CAPTURE_SECONDS` (8.0) for occlusion prompts; otherwise the CV engine's `THRESHOLDS[prompt]["duration"]` where defined, else 5.0. |
| `remaining_seconds` | number | no | **What to count down from.** Equals `timeout_seconds` on a first issue; on a reconnect re-issue it is `max(0, timeout_seconds - elapsed since the challenge was first issued)`. Never negative. |

Issued only when the state enters `yellow`. The one other trigger is a peer's re-check (§9), which first moves the member into `yellow`. There is no periodic challenge: a call that stays `green` and is never re-checked is never challenged.

Which prompt: an **occlusion** prompt whenever one is available (occlusion challenges enabled, `OCCLUSION_CHALLENGES` not `0`), on entering `yellow` and for a re-check alike, including the re-check of a member flagged `recheck_failed`. It is never the same occlusion prompt as the member's previous one (the join's included). With occlusion prompts disabled, a random regular prompt. The challenge is sent to the challenged member only.

The deadline runs from when the challenge is **issued**, not from when the client starts recording. A client may show the prompt and wait for the user to start (the web client has a Start button), but time spent waiting counts against `remaining_seconds`; a client that never sends a `challenge_response` gets `detail: "timeout"`.

Re-issued on reconnect while outstanding, with `prompt`, `timeout_seconds` and `duration_seconds` unchanged and `remaining_seconds` reduced by the time the socket was away. A client must count down from `remaining_seconds`, not `timeout_seconds`: the deadline runs from the original issue, so a resumed challenge has less time than the full window. `remaining_seconds: 0` means the deadline has already passed and the challenge is about to resolve as failed.

### `behavioral_risk`

```json
{"type": "behavioral_risk", "status": "insufficient", "risk": null, "coverage": 0.0,
 "missing_features": [], "reason_codes": ["baseline_unavailable"]}
```

**Advisory only.** Compares blink, mouth and head-movement measurements from this call with the member's enrollment profile. It never changes `state`, never raises a challenge and is never sent to other members. Sent only on sockets whose `frame`s carry the behavioural fields (§3), at most once every `BEHAVIORAL_RISK_ASSESSMENT_INTERVAL_SECONDS` (5).

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `status` | string | no | `"low_risk"` \| `"elevated_risk"` \| `"insufficient"`. `insufficient` until the member has an *established* profile (built from several fully passed enrollments / re-verifications) and enough good live frames. |
| `risk` | number | yes | 0..1; `null` when `insufficient`. Not a deepfake probability. |
| `coverage` | number | no | Fraction of profile features that could be compared. |
| `missing_features` | array of string | no | Features without enough live data. |
| `reason_codes` | array of string | no | Why, in short codes (e.g. `baseline_unavailable`). |

### `error`

```json
{"type": "error", "detail": "unknown_message_type"}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"error"` |
| `detail` | string | no | `"unknown_message_type"`, `"invalid_json"`, `"json_object_required"`, `"text_json_required"`, `"invalid_frame"` / `"invalid_frames"` (not a string / not a list), `"too_many_frames"`. Non-fatal; the socket stays open. Over the per-participant message or frame budget the server sends `"rate_limit_exceeded"` / `"frame_rate_limit_exceeded"` and closes 1008; a message over `MAX_WS_MESSAGE_BYTES` closes 1009. |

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
      "flag": null,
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
| `members[].flag` | string | yes | `"recheck_failed"` after an occlusion challenge failed under `OCCLUSION_FAILURE_ACTION = "yellow_flag"`; cleared by the member's next passed challenge. Otherwise `null`. |
| `members[].last_seen` | number | no | Unix seconds, float. |

Sent once on connect, only if the call token is in a room. `stale` is computed at read time: `now - last_seen > MEMBER_STALE_SECONDS` (default 30) overrides the stored state.

### `member_update`

```json
{
  "type": "member_update",
  "member_id": "9f2c1ab40e77",
  "name": "Alice",
  "phone_masked": "******3210",
  "state": "yellow",
  "flag": null
}
```

| Field | Type | Nullable | Notes |
|---|---|---|---|
| `type` | string | no | `"member_update"` |
| `member_id` | string | no | 12 lowercase hex chars. Match against `room_snapshot.members[].member_id`. |
| `name` | string | yes | Display name. |
| `phone_masked` | string | no | Display only. |
| `state` | string | no | `"green"` \| `"yellow"` \| `"red"` \| `"offline"` |
| `flag` | string | yes | As `room_snapshot.members[].flag`. |

Sent to **other** members of the room, never to the member it describes. Emitted on: another member's socket connecting, their state or `flag` changing, their socket disconnecting (`offline`), and their token being revoked (`red`). Never carries `"stale"` — staleness is derived by the reader from `last_seen`.

A `member_update` for an unknown `member_id` means a member joined after your snapshot; append it.

---

## 5. Escalation state machine

Per call token. Survives socket reconnects; reset only by a new call token. All thresholds live in `escalation.py`.

Each scored frame is classified:

| Class | When |
|---|---|
| GOOD | `score >= HIGH_THRESHOLD` (face distance <= `MATCH_DISTANCE`) |
| DOUBT | `LOW_THRESHOLD <= score < HIGH_THRESHOLD`, or `reason: "multiple_faces"` |
| BAD | `score < LOW_THRESHOLD` (face distance > `MISMATCH_DISTANCE`), or `reason: "no_baseline"` |
| ABSENT | `reason: "no_face"` or `"bad_frame"`: not added to the window; timed instead |

GOOD/DOUBT/BAD frames go into a sliding window of the last `WINDOW_SIZE` frames. No single frame changes the state.

```
green  -> red      >= TRIGGER_COUNT of the window are BAD
green  -> yellow   >= TRIGGER_COUNT of the window are DOUBT or BAD,
                   or no face for NO_FACE_YELLOW_SECONDS,
                   or no frame received for FRAME_WATCHDOG_SECONDS (challenge issued)
yellow -> red      >= TRIGGER_COUNT of the window are BAD
yellow -> green    challenge_response passed   (window cleared)
yellow -> red      regular challenge failed, or timed out
yellow -> yellow   occlusion challenge failed or timed out, when
                   OCCLUSION_FAILURE_ACTION = "yellow_flag" (flag set; else red)
green  -> yellow   a peer's re-check (section 9); not counted as a yellow episode
(join) -> yellow   the join's occlusion prompt failed under "yellow_flag" (§10):
                   the token starts yellow, flag "recheck_failed", no challenge
                   outstanding; counted as a yellow episode
green  -> red      instead of yellow, on the (MAX_YELLOW_EPISODES + 1)th
                   yellow entry within YELLOW_EPISODE_WINDOW_SECONDS
red                terminal
```

`yellow` does not return to `green` on good scores alone: it is resolved by its challenge, which needs the action **and** a face match (§3). Repeated doubt is capped: a third entry into `yellow` within five minutes goes to `red` instead, for any cause including no face and the frame watchdog. No face, however long, never goes straight to `red`; it goes `yellow`, and an unanswered challenge then goes `red` after `CHALLENGE_TIMEOUT_SECONDS`.

| Constant | Value | Source |
|---|---|---|
| `HIGH_THRESHOLD` | 0.85 | `escalation.py` |
| `LOW_THRESHOLD` | 0.60 | `escalation.py` |
| `MATCH_DISTANCE` | 0.50 | `escalation.py` |
| `MISMATCH_DISTANCE` | 0.60 | `escalation.py` |
| `WINDOW_SIZE` | 5 | `escalation.py` |
| `TRIGGER_COUNT` | 3 | `escalation.py` |
| `NO_FACE_YELLOW_SECONDS` | 3.0 | `escalation.py` |
| `FRAME_WATCHDOG_SECONDS` | 4.0 | `escalation.py` |
| `JOIN_MAX_FRAMES` | 5 | `escalation.py` |
| `JOIN_MIN_MATCHING_FRAMES` | 2 | `escalation.py` |
| `JOIN_MAX_ATTEMPTS` | 3 | `escalation.py` |
| `JOIN_ATTEMPT_WINDOW_SECONDS` | 600.0 | `escalation.py` |
| `JOIN_COOLDOWN_SECONDS` | 600.0 | `escalation.py` |
| `MAX_YELLOW_EPISODES` | 2 | `escalation.py` |
| `YELLOW_EPISODE_WINDOW_SECONDS` | 300.0 | `escalation.py` |
| `OCCLUSION_FAILURE_ACTION` | yellow_flag | `escalation.py` |
| `OCCLUSION_CAPTURE_SECONDS` | 8.0 | env, default in `api/main.py` |
| `CHALLENGE_TIMEOUT_SECONDS` | 20.0 | env, default in `api/main.py` |
| `CALL_TOKEN_TTL_SECONDS` | 3600 | `api/main.py` |
| `MEMBER_STALE_SECONDS` | 30.0 | env, default in `rooms.py` |
| `ROOM_TTL_SECONDS` | 7200.0 | env, default in `rooms.py` |

The distance values are not yet calibrated against real cameras.

`red` is terminal: the token is revoked, the room is told, the socket closes 4403, and the record is kept only so a reconnect can be answered 4403 instead of 4401.

---

## 6. `signals` schema

```json
{"face_match": 0.97, "face_distance": 0.388, "face_count": 1, "reason": "match"}
```

| Key | Type | Range | Meaning |
|---|---|---|---|
| `face_match` | number | 0..1 | Similarity to the enrolled face encoding (equals `score`). `null` when no face was compared. |
| `face_distance` | number | 0.. | dlib 128-d Euclidean distance to the enrolled encoding. `null` when no face was compared. |
| `face_count` | number | 0.. | Faces detected in the frame. `null` for `no_baseline` and `debug`. |
| `reason` | string | n/a | Which case applied; see below. |

`score` is the face distance mapped linearly through (`MATCH_DISTANCE`, `HIGH_THRESHOLD`) and (`MISMATCH_DISTANCE`, `LOW_THRESHOLD`), clipped to 0..1.

| `reason` | Meaning | `score` |
|---|---|---|
| `match` | Exactly one face, compared to the baseline. Says a comparison happened, not that it matched. | number |
| `no_face` | No face detected. | `null` |
| `multiple_faces` | More than one face detected. | `null` |
| `bad_frame` | The frame could not be decoded as an image. | `null` |
| `no_baseline` | The call has no enrolled encoding to compare against (fails closed). | `null` |
| `debug` | `debug_score` replaced the score (debug gate on only). | number |
| `frame_timeout` | Not a scored frame: the frame watchdog fired (no `frame` for `FRAME_WATCHDOG_SECONDS`, §3). `face_count` is `null`. | `null` |

Face match is the only signal. There is no deepfake detector: a face swap that reproduces the enrolled face's embedding scores as a match.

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

Occlusion prompts (`kind: "occlusion"`, `duration_seconds` 8.0; `instruction` carries the text):

| Prompt key | Instruction |
|---|---|
| `cover_left_eye` | Cover your LEFT eye with your hand. |
| `cover_right_eye` | Cover your RIGHT eye with your hand. |
| `cover_mouth` | Cover your mouth with your hand. |
| `cover_nose_mouth` | Cover your nose and mouth with your hand. |
| `move_hand_left_to_right` | Move your hand slowly across your face from left to right. |
| `move_hand_right_to_left` | Move your hand slowly across your face from right to left. |

Clients must not hardcode this table: use `duration_seconds` from the `challenge` message.

---

## 8. `/call/signal` (WebRTC signalling relay)

```
ws://<host>/call/signal?token=<call_token>
wss://<host>/call/signal?token=<call_token>
```

Peers are grouped by the call session's **`room_id`**, not by call token. The people in a call hold different call tokens, so the room is what puts them in the same group. Join a room (`POST /call/rooms` or `POST /call/rooms/{room_id}/join`) before connecting.

### Close codes

| Code | Reason | Meaning |
|---|---|---|
| 4401 | `session_expired` | Call token unknown, expired, or missing |
| 4403 | `verification_failed` | Call token revoked by a `red` escalation (same meaning as on `/call/monitor`) |
| 4409 | `not_in_room` | Call token is valid but is not in a room — join one first |

All three are sent right after the handshake is accepted, as on `/call/monitor`.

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

| Method | Path | Auth | Request body | 200 response |
|---|---|---|---|---|
| POST | `/auth/send-otp` | none | `{"phone": str, "name": str}` | `{"ok": true, "dev_otp": str}` (`dev_otp` only when `APP_ENV=development`) |
| POST | `/auth/verify-otp` | none | `{"phone": str, "otp": str}` | `{"ok": true, "token": str}` |
| GET | `/enroll/challenge` | JWT | — | `{"session_id": str, "prompts": [{"id": int, "type": str, "instruction": str, "max_duration_ms": int}]}` |
| POST | `/enroll/consent` | JWT | `{"session_id": str, "consent": true}` | `{"ok": true, "consented_at": str}` — required once per enrollment session before `/enroll/verify-prompt` processes any frame; stored with the baseline |
| GET | `/enroll/reveal?session_id&index` | JWT | — | `{"param": "left"\|"right"\|null, "revealed_at": float\|null, "error": str?}` — `revealed_at` is unix **milliseconds**; `error` is `invalid_session` \| `session_expired` \| `invalid_index` |
| POST | `/enroll/verify-prompt` | JWT | `{"session_id": str, "prompt_index": int, "frames": [str], "timestamps": [float], "monitor_frames": [str], "monitor_timestamps": [float], "reveal_shown_at": float\|null}` | `{"ok": bool, "detail": str, "liveness_ok": bool, "face_match": bool, "distance": float?, "session": {"continuity_ok": bool, "identity_consistent": bool, ...}?}` — `distance` only when the record already had a `face_encoding`; `session` only when the session id resolved |
| GET | `/enroll/gaze-challenge?dot_count` | JWT | — | `{"session_id": str, "dot_count": int}` |
| GET | `/enroll/gaze-reveal?session_id&index` | JWT | — | `{"x": float\|null, "y": float\|null, "revealed_at": float\|null, "error": str?}` — `x`/`y` each in -1..1 in raw unmirrored frame space, `revealed_at` unix **milliseconds**; `error` is `invalid_session` \| `session_expired` \| `invalid_index` |
| POST | `/enroll/gaze-verify` | JWT | `{"session_id": str, "index": int, "frames": [str], "timestamps": [float]}` | `{"ok": bool, "detail": str}` |
| POST | `/call/join-verify` | JWT | `{"gaze_session_id": str, "frames": [str]}`; `frames` are a few webcam frames of the caller taken right after the gaze check, of which at most `JOIN_MAX_FRAMES` are examined | `{"ok": true, "step": "occlusion", "join_id": str, "challenge": {challenge}}`; with `OCCLUSION_CHALLENGES=0`, `{"ok": true, "call_token": str}`. Refused: the neutral `{"ok": false, "detail": "verification_failed", "message": "Couldn't verify, try again"}`. See §10 |
| POST | `/call/join-occlusion` | JWT | `{"join_id": str, "frames": [str]}`; ~10 fps for `challenge.duration_seconds`, at most `MAX_FRAMES_PER_REQUEST` | `{"ok": true, "call_token": str}`, or the neutral refusal. See §10 |
| GET | `/call/me` | CALL | — | `{"name": str\|null, "phone_masked": str, "member_id": str, "room_id": str\|null, "state": str, "score": float\|null, "challenge_pending": bool, "flag": str\|null, "revoked": bool}` |
| POST | `/call/rooms` | CALL | — | `{"room_id": str}` |
| POST | `/call/rooms/{room_id}/join` | CALL | — | `{"room_id": str, "members": [member]}` |
| POST | `/call/rooms/{room_id}/leave` | CALL | — | `{"ok": true}` |
| GET | `/call/rooms/{room_id}` | CALL | — | `{"room_id": str, "members": [member]}` |
| POST | `/call/rooms/{room_id}/livekit-token` | CALL | — | `{"server_url": str, "token": str, "expires_in": 300}` — LiveKit access token for this room; identity = your `member_id` (so a video tile maps to `member_update`); camera + microphone publish, subscribe; no data, no admin |
| POST | `/call/rooms/{room_id}/members/{member_id}/recheck` | CALL | — | `{"ok": true}` — asks the server to challenge `member_id` now (see below) |

`member` objects are shaped exactly as `room_snapshot.members[]` (§4).

### Error responses

| Status | `detail` | Routes |
|---|---|---|
| 400 | `phone and name are required` / `phone and otp are required` | `/auth/*` |
| 401 | `missing_token` | any JWT or CALL route with no/malformed header |
| 401 | `invalid_token` / `token_expired` | JWT routes |
| 401 | `invalid_call_token` | CALL routes; includes revoked tokens **except** `/call/me` |
| 403 | `session_not_owned` | `/enroll/*`, `/call/join-verify`, `/call/join-occlusion` — session or `join_id` belongs to another phone (not consumed, not counted as a join attempt) |
| 429 | `join_cooldown` | `/call/join-verify` — `JOIN_MAX_ATTEMPTS` join attempts within `JOIN_ATTEMPT_WINDOW_SECONDS`; refused for `JOIN_COOLDOWN_SECONDS` after the last one. `Retry-After` gives the seconds left |
| 403 | `not_room_member` | `GET /call/rooms/{room_id}`, `.../recheck` (presser not in the room) |
| 400 | `cannot_recheck_self` | `.../recheck` on your own `member_id` |
| 404 | `member_not_found` | `.../recheck` — `member_id` is not in the room |
| 409 | `member_not_connected` | `.../recheck` — the target has no live call token or monitor socket |
| 409 | `recheck_not_available` | `.../recheck` — the target is `red`, or a challenge is already outstanding or requested |
| 429 | `recheck_cooldown` | `.../recheck` — the same presser re-checked the same member within `RECHECK_COOLDOWN_SECONDS` (30) |
| 400 | `enrollment_consent_required` | `/enroll/consent` with `consent` not `true` |
| 404 | `invalid_session` | `/enroll/consent` — unknown or expired session |
| 409 | `enrollment_already_completed` | `/enroll/consent` after the session's baseline was committed |
| 413 / 422 | `too_many_frames` / validation error | image routes — more frames than `MAX_FRAMES_PER_REQUEST` (120; 8 for `/call/join-verify`), or a frame string over the encoded-size cap |
| 429 | `frame_rate_limit_exceeded` | image routes — more than `MAX_FRAMES_PER_TOKEN_PER_MINUTE` frames per user per minute |
| 503 | `frame_processing_busy` | image routes — every CV worker slot (`MAX_CONCURRENT_FRAME_WORK`) is busy; retry after 1 s |
| 404 | `not_enrolled` | `/call/join-verify` — no record, or a record with no `face_encoding` |
| 404 | `room_not_found` | `POST /call/rooms/{room_id}/join`, `GET /call/rooms/{room_id}`, `.../recheck` |
| 503 | `livekit_not_configured` | `/call/rooms/{room_id}/livekit-token` — `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` not set |
| 429 | `otp_cooldown` | `/auth/send-otp` within 30 s of the previous send |

Non-error failures that return **200** with `ok: false`:

| Route | `detail` | Meaning |
|---|---|---|
| `/call/join-verify`, `/call/join-occlusion` | `verification_failed` | Any join check failed. Always with `"message": "Couldn't verify, try again"`. The client is never told which check; the reason is in the server log (§10) |
| `/enroll/gaze-verify` | `invalid_session` / `invalid_index` / `not_revealed` / `No frames received` | — |
| `/enroll/verify-prompt` | `enrollment_consent_required` | The session has no consent yet (`POST /enroll/consent`) |

### Route-specific notes

- `POST /call/rooms/{room_id}/leave` is idempotent: 200 `{"ok": true}` for an unknown room, and for a caller who was never a member.
- `GET /call/me` returns 200 with `revoked: true` for a revoked call token. Every other CALL route returns 401 for one.
- `POST /call/join-verify` checks, in order: the attempt limit (429), the gaze session, enrollment (404), then the face match, and then issues the occlusion prompt (§10). It requires a gaze session that has passed **every** dot, created via `/enroll/gaze-challenge` and verified via `/enroll/gaze-reveal` + `/enroll/gaze-verify` within `SESSION_TIMEOUT_SECONDS` (600 s). A passed gaze session admits **exactly one** join-verify: the first request that names it claims it atomically, whatever that request's outcome, and every later use is refused with `gaze_check_failed`. Run a new gaze test for each attempt.
- `POST /call/rooms/{room_id}/members/{member_id}/recheck` (the tile's Re-check button): the target's monitor socket picks the request up within `MONITOR_POLL_SECONDS` (1 s). A `green` target goes `yellow` (not counted as a yellow episode); a `yellow` target with nothing outstanding (after a `yellow_flag` occlusion failure) keeps `yellow`. Either way the server then issues a `challenge` with `reason: "recheck"` **to the target only**, chosen as in §4: an occlusion prompt whenever occlusion prompts are enabled, a different one from the target's previous occlusion prompt, also after a failed one. The presser gets only `{"ok": true}` and then the target's `member_update`s: never the prompt, the frames or the `detail`.
- LiveKit carries media only. Verification never depends on it: `/call/monitor` scoring, escalation and challenges run the same with or without a media connection. When a call token goes `red` the server also removes that `member_id` from the LiveKit room, if `LIVEKIT_API_URL` (server-to-server, e.g. `http://127.0.0.1:7880`) is set; this is best-effort and never delays the verdict.
- Joining a room you are already in replaces your entry in place and resets your state to `offline` until your monitor socket connects.
- `name` is write-once, set from the first OTP that creates the user record. Later logins with a different name do not change it, and the JWT carries the stored name.

---

## 10. Joining a call

```
gaze test (/enroll/gaze-*) -> POST /call/join-verify -> occlusion prompt -> POST /call/join-occlusion -> call token
```

1. **Gaze.** A gaze session that passed every dot, used once (§9).
2. **Face match.** `frames` against the enrolled face: at least `JOIN_MIN_MATCHING_FRAMES` of the first `JOIN_MAX_FRAMES` score `>= HIGH_THRESHOLD`, none below `LOW_THRESHOLD`, none with two faces.
3. **Occlusion prompt.** One random occlusion prompt (§7), returned as `challenge` with `kind: "occlusion"`, `reason: "join"`, `timeout_seconds` (`CHALLENGE_TIMEOUT_SECONDS`, 20 s) and `duration_seconds` (8 s). The client shows it with a Start button, records `duration_seconds` of ~10 fps frames after Start, and posts them with `join_id` to `/call/join-occlusion`. The deadline runs from when join-verify answered; an answer that arrives later is a `timeout`. `join_id` is single-use. It is evaluated exactly like an in-call occlusion challenge (§3): the evaluator must see the region covered and released (or the hand sweep), and the face match uses only frames with **no hand detected**.

| Occlusion result | `OCCLUSION_FAILURE_ACTION` | Response |
|---|---|---|
| passed | any | `{"ok": true, "call_token"}`; badge starts `green` |
| failed or timed out | `"yellow_flag"` (default) | `{"ok": true, "call_token"}` too; the badge starts `yellow` and other members see `flag: "recheck_failed"` ("re-check failed") as soon as the member's monitor socket connects. No challenge is outstanding; a peer's Re-check issues the next one (an occlusion prompt, a different one) |
| failed or timed out | `"red"` | the neutral refusal |

With `OCCLUSION_CHALLENGES=0` step 3 is skipped and join-verify returns the call token directly.

**Never which check.** Every refusal from either route is the same body: `{"ok": false, "detail": "verification_failed", "message": "Couldn't verify, try again"}`. A passed and a `yellow_flag`-failed occlusion prompt get the same response. The server logs the actual reason (`deepshield` logger, WARNING, so it shows in the backend console: `Join refused for member <member_id>: <reason>`):

| Reason | Meaning |
|---|---|
| `gaze_check_failed` | `gaze_session_id` missing, unknown, expired, incomplete, containing a failed dot, or already used |
| `no_frames` | `frames` missing or empty |
| `no_face` | No examined frame contained exactly one comparable face |
| `multiple_faces` | An examined frame showed more than one face |
| `face_mismatch` | A frame scored below `LOW_THRESHOLD`, or fewer than `JOIN_MIN_MATCHING_FRAMES` scored `>= HIGH_THRESHOLD` |
| `occlusion:<detail>` | The occlusion prompt failed under `"red"`; `<detail>` as in §4 (`action_failed`, `face_mismatch`, `no_face`, `timeout`, ...) |
| `unknown_join_check` | `join_id` unknown, already used, or long expired |

The occlusion prompt's outcome is also one calibration row (`source` `join`, `docs/calibration-log.md`).

**Attempt limit.** Each `/call/join-verify` that names a gaze session the caller owns counts as one attempt, whatever its outcome. At most `JOIN_MAX_ATTEMPTS` (3) within `JOIN_ATTEMPT_WINDOW_SECONDS` (600 s): the third still runs, and after it join-verify answers `429 join_cooldown` (with `Retry-After`) for `JOIN_COOLDOWN_SECONDS` (600 s). A join that passes every check, the occlusion prompt included, clears the count. The cooldown does not say which check failed either.
