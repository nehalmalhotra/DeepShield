# Calibration log

Evaluation data for the face-match thresholds (`MATCH_DISTANCE`, `MISMATCH_DISTANCE` in `backend/escalation.py`). One CSV row per frame passed to `ml_signals.score_frame()`.

## Turning it on

| Variable | Value | Effect |
|---|---|---|
| `CALIBRATION_LOG` | `1` | Rows are appended. Any other value, or unset, means off. Independent of `DEBUG_METRICS`. |
| `CALIBRATION_LOG_PATH` | a file path | Optional. Default `backend/calibration/calibration_log.csv`. |

`backend/calibration/` is gitignored. The header row is written when the file is new or empty; later runs append to the same file. Delete the file to start a fresh data set.

No images and no phone numbers are written.

## Columns

Stable contract: columns are only ever **appended at the end**, never renamed, removed or reordered.

| # | Column | Type | Meaning |
|---|---|---|---|
| 1 | `timestamp` | string | When the row was written. ISO 8601 UTC with milliseconds, e.g. `2026-11-16T09:30:12.345Z`. |
| 2 | `user_id` | string | The account's `member_id` (12 lowercase hex chars). Empty if unknown. |
| 3 | `source` | string | `join` (a `/call/join-verify` frame), `monitor` (a `/call/monitor` frame), or `challenge` (a sampled `challenge_response` frame). |
| 4 | `face_distance` | number | dlib 128-d Euclidean distance to the enrolled encoding, 4 decimal places. Empty when no face was compared. |
| 5 | `face_count` | integer | Faces detected. Empty when detection did not run (`no_baseline`). |
| 6 | `reason` | string | `score_frame` reason: `match`, `no_face`, `multiple_faces`, `bad_frame`, `no_baseline`. |
| 7 | `scoring_ms` | number | Wall time inside `score_frame()`, 1 decimal place. Excludes frame decoding and queueing. |

## Which frames produce rows

| Source | Rows |
|---|---|
| `join` | Each examined join frame: at most `JOIN_MAX_FRAMES` (5) per attempt. |
| `monitor` | Each **scored** monitor frame. Frames dropped while another was being scored produce no row. Frames whose score was replaced by `debug_score` produce no row. |
| `challenge` | The frames sampled for the face check: at most `JOIN_MAX_FRAMES` per response, evenly spread across it. |

A row is a face *comparison* (or a failed attempt at one), not a verdict: the state the call was in, and whether a challenge passed, are not recorded here.

## Using it

Genuine-user distances come from sessions where you know who was on camera. For a threshold choice you need both:

- **genuine pairs**: rows from the enrolled person (`reason = match`);
- **impostor pairs**: rows taken while someone else sat in front of an enrolled account.

Label the sessions yourself (for example by `user_id` and time range); the log does not know who was actually on camera.
