# Calibration log

Evaluation data for the face-match thresholds (`MATCH_DISTANCE`, `MISMATCH_DISTANCE` in `backend/escalation.py`) and for the challenges. The log is a CSV with one row per frame passed to `ml_signals.score_frame()`, plus one row per resolved challenge. `backend/scripts/evaluate.py` turns it into `docs/results/` (see [Evaluating it](#evaluating-it)).

## Turning it on

| Variable | Value | Effect |
|---|---|---|
| `CALIBRATION_LOG` | `1` | Rows are appended. Any other value, or unset, means off. Independent of `DEBUG_METRICS`. |
| `CALIBRATION_LOG_PATH` | a file path | Optional. Default `backend/calibration/calibration_log.csv`. |
| `CALIBRATION_TRIAL` | free text | Optional. Written into the `trial` column of every row while set, e.g. `genuine`, `impostor:ananya`, `occlusion`. Empty when unset. Read at write time, but `backend/.env` is only loaded at startup, so restart the backend after changing it there. |

`backend/calibration/` is gitignored. The header row is written when the file is new or empty; later runs append to the same file. Delete the file to start a fresh data set.

If the existing file's header is not the current column list (a file written before columns were appended), it is renamed to `calibration_log.<UTC time>.old.csv` beside it and a new file is started, so new rows never sit under the wrong header. Old files stay readable by `evaluate.py`; their missing columns read as empty.

No images and no phone numbers are written.

## Columns

Stable contract: columns are only ever **appended at the end**, never renamed, removed or reordered. Columns 1–7 are unchanged since the first version, and 8–10 were appended.

| # | Column | Type | Meaning |
|---|---|---|---|
| 1 | `timestamp` | string | When the row was written. ISO 8601 UTC with milliseconds, e.g. `2026-11-16T09:30:12.345Z`. |
| 2 | `user_id` | string | The account's `member_id` (12 lowercase hex chars). Empty if unknown. |
| 3 | `source` | string | Frame rows: `join` (a join frame), `monitor` (a `/call/monitor` frame), `challenge` (a sampled in-call `challenge_response` frame). Result rows: `challenge_result` (an in-call challenge resolved), `join` (a join-check challenge resolved). |
| 4 | `face_distance` | number | dlib 128-d Euclidean distance to the enrolled encoding, 4 decimal places. Empty when no face was compared, and on result rows. |
| 5 | `face_count` | integer | Faces detected. Empty when detection did not run (`no_baseline`), and on result rows. |
| 6 | `reason` | string | `score_frame` reason: `match`, `no_face`, `multiple_faces`, `bad_frame`, `no_baseline`. Empty on result rows. |
| 7 | `scoring_ms` | number | Wall time inside `score_frame()`, 1 decimal place. Excludes frame decoding and queueing. Empty on result rows. |
| 8 | `prompt` | string | The challenge prompt id (e.g. `cover_left_eye`, `blink_smile`) on frames scored for a challenge and on result rows. Empty on monitor frames and on the join face-match frames. |
| 9 | `result` | string | Result rows only: how the challenge resolved. `passed`, `action_failed`, `face_mismatch`, `no_face`, `multiple_faces`, `no_frames`, `timeout`, or `debug_passed` / `debug_failed` (debug gate on). Empty on frame rows. |
| 10 | `trial` | string | `CALIBRATION_TRIAL` when the row was written. Empty if unset. |

A row is a **frame row** when `result` is empty, and a **result row** otherwise. Because `source` is `join` for both join frames and join-check results, use `result` to tell them apart.

## Which events produce rows

| Source | Kind | Rows |
|---|---|---|
| `join` | frame | Each examined join frame: at most `JOIN_MAX_FRAMES` (5) per face check. `prompt` is set when the frames answer a join-check challenge. |
| `join` | result | One per resolved join-check challenge. |
| `monitor` | frame | Each **scored** monitor frame. Frames dropped while another was being scored produce no row. Frames whose score was replaced by `debug_score` produce no row. |
| `challenge` | frame | The frames sampled for an in-call challenge's face check: at most `JOIN_MAX_FRAMES` per response, evenly spread across it (for occlusion prompts, across the frames with no hand in view). |
| `challenge_result` | result | One per resolved in-call challenge: answered, timed out, or answered under the debug gate. |

Frame rows record face *comparisons*, not verdicts. Result rows record each challenge's outcome, but not the call's state.

## Labelling trials

`evaluate.py` reads the `trial` column:

| `trial` | Treated as |
|---|---|
| `genuine` | The enrolled person was on camera: genuine pairs |
| `impostor` or `impostor:<name>` | Someone else was on camera for an enrolled account: impostor pairs (`<name>` is who) |
| anything else (e.g. `occlusion`, `lighting:dim`) | Reported in the challenge tables under its own label; not used for FAR/FRR |
| empty | Unlabelled: counted, but not used for FAR/FRR |

Set it per session, for example:

```powershell
# backend\.env
CALIBRATION_LOG=1
CALIBRATION_TRIAL=impostor:ananya
```

Restart the backend, run the session, then change the label and restart before the next one. The log does not know who was actually on camera: the label is your statement of it.

## Evaluating it

```powershell
cd backend
.venv\Scripts\python.exe scripts\evaluate.py                      # default CSV -> ..\docs\results\
.venv\Scripts\python.exe scripts\evaluate.py path\to\log.csv --out some\dir
```

The script writes `results.md` (every number, each with the count of rows it came from) and two PNG charts. It only reports what is in the CSV: a metric with no rows behind it is reported as "no data", never estimated.
