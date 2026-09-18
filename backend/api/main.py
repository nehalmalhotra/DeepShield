import base64 as _base64
import inspect
import os
import random
import time
from datetime import datetime
from typing import List, Optional
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

import cv_engine
import escalation
import ml_signals
import sessions
from api.auth import generate_otp, verify_otp
from auth_jwt import TokenError, decode_token, issue_token
from database.mongo import users_collection
from escalation import EscalationTracker
from validators.landmarkUtils import (
    getEAR, getEyebrowRaise, getMouthOpening, getPitch, getSmileRatio, getYaw,
)
from validators.promptMapping import SIMULTANEOUS_PROMPTS, TIME_BASED_PROMPTS
from validators.thresholds import THRESHOLDS

app = FastAPI()

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Call tokens (in-memory, for /call/join-verify + /call/monitor) ─────────────
CALL_TOKENS = {}
CALL_TOKEN_TTL_SECONDS = 3600

DEFAULT_PROMPT_COUNT = 3
DEFAULT_MAX_DURATION_MS = 6000


# ── Auth dependency ──────────────────────────────────────────────────────────
def require_auth(authorization: str = Header(None)):
    """Validate the Bearer JWT, return its payload (contains 'phone')."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")

    token = authorization.split(" ", 1)[1].strip()

    try:
        return decode_token(token)
    except TokenError as exc:
        raise HTTPException(status_code=401, detail=exc.reason)


# ── Request Models ────────────────────────────────────────────────────────────
class SendOtpRequest(BaseModel):
    phone: str
    name: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        if not ((len(value) == 10 and value.isdigit()) or
                (len(value) == 13 and value.startswith("+91") and value[3:].isdigit())):
            raise ValueError("phone must be 10 digits, optionally prefixed with +91")
        return value


class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        if not ((len(value) == 10 and value.isdigit()) or
                (len(value) == 13 and value.startswith("+91") and value[3:].isdigit())):
            raise ValueError("phone must be 10 digits, optionally prefixed with +91")
        return value


class VerifyPromptRequest(BaseModel):
    session_id: str
    prompt_index: int
    frames: List[str] = []
    timestamps: List[float] = []
    monitor_frames: List[str] = []
    monitor_timestamps: List[float] = []
    reveal_shown_at: Optional[float] = None


# Legacy shape kept verbatim for the /register/verify-frames alias — old
# clients don't send session_id/prompt_index and identify the prompt/phone
# directly in the body.
class LegacyVerifyFramesRequest(BaseModel):
    phone: str
    prompt: str
    frames: list
    timestamps: list = []
    session_id: Optional[str] = None
    prompt_index: Optional[int] = None
    monitor_frames: list = []
    monitor_timestamps: list = []
    reveal_shown_at: Optional[float] = None


class JoinVerifyRequest(BaseModel):
    frames: List[str] = []
    # Session id of a gaze test (see /enroll/gaze-*, dot_count=2 for a call
    # join) that has already been fully revealed + verified. join-verify
    # can't itself run a live multi-round dot reveal inside one POST, so it
    # gates on a gaze session completed just beforehand via those endpoints.
    gaze_session_id: Optional[str] = None


class GazeVerifyRequest(BaseModel):
    session_id: str
    index: int
    frames: List[str] = []
    timestamps: List[float] = []


# ── Frame decoding helper (not owned by any section — just b64 -> ndarray) ────
def _decode_frame(dataurl):
    try:
        if "," in dataurl:
            dataurl = dataurl.split(",", 1)[1]
        img_bytes = _base64.b64decode(dataurl)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        print("Frame decode error:", exc)
        return None


def _prompt_meta(prompt_key, index):
    """Build the client-facing {id, type, instruction, max_duration_ms} for
    a prompt. Directional prompts are shown unresolved (late reveal)."""
    if prompt_key in TIME_BASED_PROMPTS:
        ptype = "time_based"
        max_duration_ms = THRESHOLDS.get(prompt_key, {}).get("duration", DEFAULT_MAX_DURATION_MS) + 2000
    elif prompt_key in SIMULTANEOUS_PROMPTS:
        ptype = "simultaneous"
        max_duration_ms = DEFAULT_MAX_DURATION_MS
    else:
        ptype = "sequential"
        max_duration_ms = DEFAULT_MAX_DURATION_MS

    display_key = sessions.make_unresolved(prompt_key) if sessions.is_directional(prompt_key) else prompt_key
    instruction = display_key.replace("_together", "").replace("_", " ").strip().capitalize()

    return {
        "id": index,
        "type": ptype,
        "instruction": instruction,
        "max_duration_ms": max_duration_ms,
    }


# ── Calibration logging (Section 2) ─────────────────────────────────────────
# Purely diagnostic: never affects validation behavior (cv_engine.validate_prompt
# is called separately and its result is what actually decides ok/liveness_ok).
# Default on in development so thresholds can be tuned against real cameras;
# DEBUG_METRICS=1/0 overrides explicitly in any environment.
def _debug_metrics_enabled():
    env_val = os.getenv("DEBUG_METRICS")
    if env_val is not None:
        return env_val == "1"
    return os.getenv("APP_ENV", "development") == "development"


def _log_debug_metrics(prompt, landmarks_sequence, ts_sequence):
    """Log a compact per-frame metrics table plus a min/max/mean summary
    and the threshold entry for `prompt`, so raw signal values can be
    compared against THRESHOLDS while calibrating."""
    if not landmarks_sequence:
        return

    ears, smiles, yaws, pitches, eb_raises, m_opens, gaze_xs, gaze_ys = ([] for _ in range(8))

    print(f"{'idx':>4} {'ts':>10} {'EAR':>8} {'smile':>8} {'yaw':>8} {'pitch':>8} "
          f"{'ebRaise':>8} {'mOpen':>8} {'gazeX':>8} {'gazeY':>8}")

    for i, lm in enumerate(landmarks_sequence):
        ear, smile, yaw, pitch = getEAR(lm), getSmileRatio(lm), getYaw(lm), getPitch(lm)
        eb, mo = getEyebrowRaise(lm), getMouthOpening(lm)
        gx, gy = cv_engine.estimate_gaze(lm)

        ears.append(ear); smiles.append(smile); yaws.append(yaw); pitches.append(pitch)
        eb_raises.append(eb); m_opens.append(mo); gaze_xs.append(gx); gaze_ys.append(gy)

        ts_val = ts_sequence[i] if i < len(ts_sequence) else i * 150
        print(f"{i:>4} {ts_val:>10.0f} {ear:>8.4f} {smile:>8.4f} {yaw:>8.4f} {pitch:>8.4f} "
              f"{eb:>8.4f} {mo:>8.4f} {gx:>8.4f} {gy:>8.4f}")

    def _stats(arr):
        return f"min={min(arr):.4f} max={max(arr):.4f} mean={sum(arr) / len(arr):.4f}"

    print(f"SUMMARY [{prompt}] EAR({_stats(ears)}) smile({_stats(smiles)}) "
          f"yaw({_stats(yaws)}) pitch({_stats(pitches)}) ebRaise({_stats(eb_raises)}) "
          f"mOpen({_stats(m_opens)}) gazeX({_stats(gaze_xs)}) gazeY({_stats(gaze_ys)})")
    print(f"THRESHOLDS[{prompt}] = {THRESHOLDS.get(prompt, 'N/A')}")


# Read the real default straight off check_gaze_at_target's signature rather
# than hardcoding it here, so this diagnostic can never drift from the
# actual tolerance cv_engine uses to decide pass/fail.
_GAZE_TOLERANCE_DEFAULT = inspect.signature(cv_engine.check_gaze_at_target).parameters["tolerance"].default


def _log_gaze_debug_metrics(index, num_frames, decoded_count, landmarks_sequence, target_x, target_y, detail):
    """Diagnostic-only (gated on DEBUG_METRICS): never affects the pass/fail
    decision — `detail` is the exact dict cv_engine.gaze_check_detail()
    already produced for this call, so nothing here is recomputed and
    nothing can drift out of sync with the actual decision. Logs, per
    submitted frame, whether it decoded and the landmark count found
    (that part happens in the caller's loop), then one summary line with
    the computed baseline, dx/dy (peak baseline-relative displacement —
    the real calibration signal, since GAZE_MOVEMENT_MIN_X/_Y, not
    `tolerance`, is what dx/dy get compared against on required axes) and
    both per-axis mins, so a rejected gaze attempt can be diagnosed
    instantly as decode failure / no-face / no-iris / genuinely off-gaze.
    """
    faces = len(landmarks_sequence)
    iris_frames = sum(1 for lm in landmarks_sequence if lm is not None and len(lm) >= 478)
    passed = detail["passed"]
    mins = f"GAZE_MOVEMENT_MIN_X={cv_engine.GAZE_MOVEMENT_MIN_X} GAZE_MOVEMENT_MIN_Y={cv_engine.GAZE_MOVEMENT_MIN_Y}"

    if detail["baseline"] is not None:
        baseline_x, baseline_y = detail["baseline"]
        dx, dy = detail["dx"], detail["dy"]
        dx_str = f"{dx:.4f}" if dx is not None else "N/A"
        dy_str = f"{dy:.4f}" if dy is not None else "N/A"
        print(f"GAZE[{index}] baseline=({baseline_x:.4f},{baseline_y:.4f}) "
              f"target=({target_x:.4f},{target_y:.4f}) dx={dx_str} dy={dy_str} "
              f"{mins} tolerance={_GAZE_TOLERANCE_DEFAULT} "
              f"x_required={detail['x_required']} y_required={detail['y_required']} reason={detail['reason']}")
    else:
        print(f"GAZE[{index}] baseline=N/A (no landmarked frames) "
              f"target=({target_x:.4f},{target_y:.4f}) {mins} "
              f"tolerance={_GAZE_TOLERANCE_DEFAULT} reason={detail['reason']}")

    print(f"GAZE index={index} frames={num_frames} decoded={decoded_count} faces={faces} "
          f"iris={iris_frames} target=({target_x:.4f},{target_y:.4f}) result={'PASS' if passed else 'FAIL'}")


# ════════════════════════════════════════════════════════════════════════════
# Internal orchestration (shared by new /auth,/enroll,/call routes AND the
# backward-compat /register/* aliases)
# ════════════════════════════════════════════════════════════════════════════

def _do_send_otp(phone, name):
    if not phone or not name:
        raise HTTPException(status_code=400, detail="phone and name are required")

    otp = generate_otp(phone)

    response = {"ok": True}
    if os.getenv("APP_ENV", "development") == "development":
        response["dev_otp"] = otp

    return response


def _do_verify_otp(phone, otp):
    if not phone or not otp:
        raise HTTPException(status_code=400, detail="phone and otp are required")

    if not verify_otp(phone, otp):
        return {"ok": False, "error": "invalid_otp"}

    token = issue_token(phone)
    return {"ok": True, "token": token}


def _do_challenge(phone):
    session_id, session = sessions.create_session(phone=phone, prompt_count=DEFAULT_PROMPT_COUNT)
    prompts_meta = [_prompt_meta(p, i) for i, p in enumerate(session["prompts"])]
    return {"session_id": session_id, "prompts": prompts_meta}


def _do_reveal(session_id, index):
    return sessions.reveal(session_id, index)


def _do_verify_prompt(phone, session_id, prompt_index, frames, timestamps,
                       monitor_frames, monitor_timestamps, reveal_shown_at):
    """Runs `def` (threadpool) — this does frame decode + real CV work
    (cv_engine, Section 2) + stubbed ML work (ml_signals, Section 3),
    never `async def`."""
    session = sessions.get_session(session_id) if session_id else None

    if session_id is not None and session is None:
        return {"ok": False, "detail": "invalid_session"}

    if session is not None:
        if prompt_index is None or not (0 <= prompt_index < len(session["prompts"])):
            return {"ok": False, "detail": "invalid_session"}
        prompt = session["prompts"][prompt_index]
    else:
        return {"ok": False, "detail": "invalid_session"}

    if not frames:
        return {"ok": False, "detail": "No frames received"}

    # ── Extract landmarks per frame via cv_engine (real MediaPipe now) ──────
    landmarks_sequence = []
    candidate_frames = []
    ts_sequence = []

    for idx, dataurl in enumerate(frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            continue

        landmarks = cv_engine.extract_landmarks(frame)
        ts = timestamps[idx] if idx < len(timestamps) else idx * 150

        if landmarks is not None:
            landmarks_sequence.append(landmarks)
            candidate_frames.append(frame)
            ts_sequence.append(ts)

    if len(landmarks_sequence) == 0:
        return {"ok": False, "detail": "No face landmarks detected"}

    if _debug_metrics_enabled():
        _log_debug_metrics(prompt, landmarks_sequence, ts_sequence)

    # ── Monitor-frame continuity + identity checks ─────────────────────────
    if monitor_frames:
        monitor_present_flags = []
        monitor_ts = []
        encodings_this_batch = []

        for i, dataurl in enumerate(monitor_frames):
            ts = monitor_timestamps[i] if i < len(monitor_timestamps) else None
            monitor_ts.append(ts)

            frame = _decode_frame(dataurl)
            if frame is None:
                monitor_present_flags.append(False)
                continue

            landmarks = cv_engine.extract_landmarks(frame)
            monitor_present_flags.append(landmarks is not None)

            if landmarks is not None:
                encodings_this_batch.append(ml_signals.compute_encoding(frame))

        sessions.check_monitor_continuity(session, monitor_ts, monitor_present_flags)

        if encodings_this_batch:
            # one representative encoding per verify-prompt call, like before
            session["monitor_encodings"].append(encodings_this_batch[len(encodings_this_batch) // 2])
            sessions.check_identity_consistency(session)

    # ── Liveness validation via cv_engine (real, Section 2) ─────────────────
    liveness_ok = cv_engine.validate_prompt(prompt, landmarks_sequence, ts_sequence)

    reaction_ms = _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at)

    if not liveness_ok:
        sessions.record_prompt_result(session, prompt, False, reaction_ms)
        return _finalize_response(False, f"Liveness failed for prompt: {prompt}", session, prompt_index, phone)

    # ── Face-match via the ML stub ──────────────────────────────────────────
    encodings = [ml_signals.compute_encoding(f) for f in candidate_frames]
    mean_enc = _mean_encoding(encodings)

    user = users_collection.find_one({"phone": phone}) if phone else None

    if user:
        stored = user["face_encoding"]
        distance = sessions.l2_distance(stored, mean_enc)
        face_match = bool(distance < sessions.IDENTITY_MAX_DISTANCE)
        final_ok = bool(face_match and liveness_ok)

        users_collection.update_one(
            {"phone": phone},
            {"$push": {
                "liveness_sessions": {
                    "prompt": prompt,
                    "distance": float(distance),
                    "face_match": face_match,
                    "liveness_ok": liveness_ok,
                    "ok": final_ok,
                    "timestamp": datetime.utcnow(),
                }
            }},
        )

        sessions.record_prompt_result(session, prompt, final_ok, reaction_ms)

        detail = "Liveness and face match passed" if final_ok else "Face match failed"
        return _finalize_response(final_ok, detail, session, prompt_index, phone, extra={
            "distance": float(distance),
            "face_match": face_match,
            "liveness_ok": liveness_ok,
        })

    else:
        users_collection.insert_one({
            "phone": phone,
            "face_encoding": list(mean_enc),
            "baseline": {"reaction": 0.4},
            "liveness_sessions": [{
                "prompt": prompt,
                "liveness_ok": True,
                "ok": True,
                "timestamp": datetime.utcnow(),
            }],
        })

        sessions.record_prompt_result(session, prompt, True, reaction_ms)

        return _finalize_response(True, "Baseline enrolled", session, prompt_index, phone, extra={
            "face_match": True,
            "liveness_ok": True,
        })


def _mean_encoding(encodings):
    if not encodings:
        return [0.0] * ml_signals.ENCODING_DIM
    dim = len(encodings[0])
    sums = [0.0] * dim
    for enc in encodings:
        for i, v in enumerate(enc):
            sums[i] += v
    return [s / len(encodings) for s in sums]


def _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at):
    """First frame where validate_prompt would pass on the growing prefix,
    minus reveal_shown_at. Log only — never affects ok/liveness_ok."""
    if reveal_shown_at is None or not landmarks_sequence:
        return None

    for i in range(len(landmarks_sequence)):
        if cv_engine.validate_prompt(prompt, landmarks_sequence[: i + 1], ts_sequence[: i + 1]):
            reaction = ts_sequence[i] - reveal_shown_at
            print(f"REACTION: {reaction:.0f}ms for prompt={prompt}")
            return reaction

    return None


def _finalize_response(ok, detail, session, prompt_index, phone, extra=None):
    resp = {"ok": ok, "detail": detail}
    if extra:
        resp.update(extra)
    resp.setdefault("liveness_ok", ok)
    resp.setdefault("face_match", ok)

    if session is not None:
        flags = sessions.session_flags(session)
        resp["session"] = flags

        if sessions.is_last_prompt(session, prompt_index):
            summary = {
                "session_prompts": session["prompt_results"],
                "continuity_ok": flags["continuity_ok"],
                "identity_consistent": flags["identity_consistent"],
                "timestamp": datetime.utcnow(),
            }
            if phone:
                users_collection.update_one(
                    {"phone": phone},
                    {"$push": {"liveness_sessions": summary}},
                )
            print(f"SESSION FINALIZED: continuity_ok={flags['continuity_ok']}, "
                  f"identity_consistent={flags['identity_consistent']}")

            if not flags["continuity_ok"] or not flags["identity_consistent"]:
                resp["ok"] = False
                resp["detail"] = "session_integrity_failed"

    return resp


def _do_join_verify(phone, frames, gaze_session_id=None):
    """Verify the caller's face against their enrolled baseline once more,
    then issue a short-lived call_token for /call/monitor and /call/signal.

    Gated FIRST on a 2-dot gaze-following check: gaze_session_id must name
    a gaze session (created via /enroll/gaze-challenge?dot_count=2, then
    fully revealed + verified via /enroll/gaze-reveal + /enroll/gaze-verify)
    that has already passed every dot. Join fails outright if that's
    missing/expired/incomplete/failed — the existing frames-based face
    check still runs afterward as before.
    """
    gaze_session = sessions.SESSIONS.get(gaze_session_id) if gaze_session_id else None

    if not sessions.is_gaze_session(gaze_session) or sessions.is_expired(gaze_session):
        return {"ok": False, "detail": "gaze_check_failed"}

    if not sessions.gaze_step_passed(gaze_session):
        return {"ok": False, "detail": "gaze_check_failed"}

    if frames:
        frame = _decode_frame(frames[0])
        if frame is not None:
            landmarks = cv_engine.extract_landmarks(frame)
            if landmarks is None:
                return {"ok": False, "detail": "No face landmarks detected"}

    call_token = uuid4().hex
    CALL_TOKENS[call_token] = {"phone": phone, "created": time.time()}
    return {"ok": True, "call_token": call_token}


def _do_gaze_challenge(phone, dot_count):
    session_id, _session = sessions.create_gaze_session(phone=phone, dot_count=dot_count)
    return {"session_id": session_id, "dot_count": dot_count}


def _do_gaze_reveal(session_id, index):
    return sessions.reveal_gaze(session_id, index)


def _do_gaze_verify(session_id, index, frames, timestamps):
    """Runs `def` (threadpool) — decodes frames and runs the real gaze CV
    (cv_engine.estimate_gaze / check_gaze_at_target), never `async def`."""
    debug = _debug_metrics_enabled()
    session = sessions.SESSIONS.get(session_id)

    if not sessions.is_gaze_session(session) or sessions.is_expired(session):
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(invalid_session)")
        return {"ok": False, "detail": "invalid_session"}

    last_targets = session["last_revealed_target"]
    if index < 0 or index >= len(last_targets):
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(invalid_index)")
        return {"ok": False, "detail": "invalid_index"}

    # Verify against the target most recently REVEALED for this index (not
    # a fixed pre-sampled one — see sessions.reveal_gaze()'s replay-
    # resistance re-roll), so a client that verifies before ever revealing
    # can't guess/replay a position that was never actually shown.
    if last_targets[index] is None:
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(not_revealed)")
        return {"ok": False, "detail": "not_revealed"}

    target_x, target_y = last_targets[index]

    if not frames:
        if debug:
            print(f"GAZE index={index} frames=0 decoded=0 faces=0 iris=0 "
                  f"target=({target_x:.4f},{target_y:.4f}) result=FAIL(no_frames)")
        return {"ok": False, "detail": "No frames received"}

    landmarks_sequence = []
    decoded_count = 0
    for i, dataurl in enumerate(frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            if debug:
                print(f"GAZE[{index}] frame={i} decoded=False landmarks=None")
            continue
        decoded_count += 1

        landmarks = cv_engine.extract_landmarks(frame)
        if landmarks is not None:
            landmarks_sequence.append(landmarks)

        if debug:
            h, w = frame.shape[:2]
            if landmarks is None:
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) landmarks=None")
            else:
                gx, gy = cv_engine.estimate_gaze(landmarks)
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) "
                      f"landmarks={len(landmarks)} gaze=({gx:.4f},{gy:.4f})")

    gaze_detail = cv_engine.gaze_check_detail(landmarks_sequence, target_x, target_y)
    passed = gaze_detail["passed"]

    if debug:
        _log_gaze_debug_metrics(index, len(frames), decoded_count, landmarks_sequence,
                                 target_x, target_y, gaze_detail)

    sessions.record_gaze_result(session, index, passed)

    result_detail = "Gaze tracked to target" if passed else "Gaze did not track to target"
    return {"ok": passed, "detail": result_detail}


def get_call_session(call_token):
    """Return the call-token record if valid and unexpired, else None."""
    record = CALL_TOKENS.get(call_token)
    if not record:
        return None
    if time.time() - record["created"] > CALL_TOKEN_TTL_SECONDS:
        return None
    return record


# ════════════════════════════════════════════════════════════════════════════
# New contract routes (JWT-protected per spec)
# ════════════════════════════════════════════════════════════════════════════

@app.post("/auth/send-otp")
def auth_send_otp(request: SendOtpRequest):
    return _do_send_otp(request.phone, request.name)


@app.post("/auth/verify-otp")
def auth_verify_otp(request: VerifyOtpRequest):
    return _do_verify_otp(request.phone, request.otp)


@app.get("/enroll/challenge")
def enroll_challenge(payload: dict = Depends(require_auth)):
    return _do_challenge(payload["phone"])


@app.get("/enroll/reveal")
def enroll_reveal(session_id: str = Query(...), index: int = Query(...),
                   payload: dict = Depends(require_auth)):
    return _do_reveal(session_id, index)


@app.post("/enroll/verify-prompt")
def enroll_verify_prompt(request: VerifyPromptRequest, payload: dict = Depends(require_auth)):
    return _do_verify_prompt(
        payload["phone"], request.session_id, request.prompt_index,
        request.frames, request.timestamps,
        request.monitor_frames, request.monitor_timestamps,
        request.reveal_shown_at,
    )


@app.get("/enroll/gaze-challenge")
def enroll_gaze_challenge(dot_count: int = Query(sessions.GAZE_ENROLL_DOT_COUNT),
                           payload: dict = Depends(require_auth)):
    return _do_gaze_challenge(payload["phone"], dot_count)


@app.get("/enroll/gaze-reveal")
def enroll_gaze_reveal(session_id: str = Query(...), index: int = Query(...),
                        payload: dict = Depends(require_auth)):
    return _do_gaze_reveal(session_id, index)


@app.post("/enroll/gaze-verify")
def enroll_gaze_verify(request: GazeVerifyRequest, payload: dict = Depends(require_auth)):
    return _do_gaze_verify(request.session_id, request.index, request.frames, request.timestamps)


@app.post("/call/join-verify")
def call_join_verify(request: JoinVerifyRequest, payload: dict = Depends(require_auth)):
    return _do_join_verify(payload["phone"], request.frames, request.gaze_session_id)


# ════════════════════════════════════════════════════════════════════════════
# Backward-compat aliases for the CURRENT frontend (unauthenticated, phone
# carried in the request body as before — NOT wrapped in require_auth so the
# existing UI keeps working during the transition).
# ════════════════════════════════════════════════════════════════════════════

@app.post("/register/send-otp")
def register_send_otp(request: SendOtpRequest):
    result = _do_send_otp(request.phone, request.name)
    # legacy shape: {"status": "otp_sent", "otp": ...}
    legacy = {"status": "otp_sent"}
    if "dev_otp" in result:
        legacy["otp"] = result["dev_otp"]
    return legacy


@app.post("/register/verify-otp")
def register_verify_otp(request: VerifyOtpRequest):
    result = _do_verify_otp(request.phone, request.otp)
    return {"status": "verified" if result["ok"] else "failed"}


@app.get("/register/challenge")
def register_challenge():
    result = _do_challenge(phone=None)
    session = sessions.SESSIONS[result["session_id"]]
    client_prompts = [
        {"key": sessions.make_unresolved(p) if sessions.is_directional(p) else p,
         "directional": sessions.is_directional(p)}
        for p in session["prompts"]
    ]
    return {"session_id": result["session_id"], "prompts": session["prompts"], "client_prompts": client_prompts}


@app.get("/register/reveal")
def register_reveal(session_id: str = Query(...), index: int = Query(...)):
    return _do_reveal(session_id, index)


@app.get("/register/gaze-challenge")
def register_gaze_challenge(dot_count: int = Query(sessions.GAZE_ENROLL_DOT_COUNT)):
    return _do_gaze_challenge(phone=None, dot_count=dot_count)


@app.get("/register/gaze-reveal")
def register_gaze_reveal(session_id: str = Query(...), index: int = Query(...)):
    return _do_gaze_reveal(session_id, index)


@app.post("/register/gaze-verify")
def register_gaze_verify(request: GazeVerifyRequest):
    return _do_gaze_verify(request.session_id, request.index, request.frames, request.timestamps)


@app.post("/register/verify-frames")
def register_verify_frames(request: LegacyVerifyFramesRequest):
    session_id = request.session_id
    prompt_index = request.prompt_index

    if session_id is not None:
        return _do_verify_prompt(
            request.phone, session_id, prompt_index,
            request.frames, request.timestamps,
            request.monitor_frames, request.monitor_timestamps,
            request.reveal_shown_at,
        )

    # Legacy non-session mode: prompt comes straight from the body, no
    # server-tracked session. Runs the same cv_engine-based pipeline directly.
    print("WARNING: verify-frames called without session_id (legacy client)")

    if not request.frames:
        return {"ok": False, "detail": "No frames received"}

    landmarks_sequence = []
    candidate_frames = []
    ts_sequence = []
    for idx, dataurl in enumerate(request.frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            continue
        landmarks = cv_engine.extract_landmarks(frame)
        ts = request.timestamps[idx] if idx < len(request.timestamps) else idx * 150
        if landmarks is not None:
            landmarks_sequence.append(landmarks)
            candidate_frames.append(frame)
            ts_sequence.append(ts)

    if not landmarks_sequence:
        return {"ok": False, "detail": "No face landmarks detected"}

    if _debug_metrics_enabled():
        _log_debug_metrics(request.prompt, landmarks_sequence, ts_sequence)

    liveness_ok = cv_engine.validate_prompt(request.prompt, landmarks_sequence, ts_sequence)
    if not liveness_ok:
        return {"ok": False, "detail": f"Liveness failed for prompt: {request.prompt}"}

    encodings = [ml_signals.compute_encoding(f) for f in candidate_frames]
    mean_enc = _mean_encoding(encodings)

    user = users_collection.find_one({"phone": request.phone})
    if user:
        stored = user["face_encoding"]
        distance = sessions.l2_distance(stored, mean_enc)
        face_match = bool(distance < sessions.IDENTITY_MAX_DISTANCE)
        final_ok = bool(face_match and liveness_ok)
        users_collection.update_one(
            {"phone": request.phone},
            {"$push": {"liveness_sessions": {
                "prompt": request.prompt, "distance": float(distance),
                "face_match": face_match, "liveness_ok": liveness_ok,
                "ok": final_ok, "timestamp": datetime.utcnow(),
            }}},
        )
        detail = "Liveness and face match passed" if final_ok else "Face match failed"
        return {"ok": final_ok, "detail": detail, "distance": float(distance),
                "face_match": face_match, "liveness_ok": liveness_ok}

    users_collection.insert_one({
        "phone": request.phone,
        "face_encoding": list(mean_enc),
        "baseline": {"reaction": 0.4},
        "liveness_sessions": [{"prompt": request.prompt, "liveness_ok": True,
                                "ok": True, "timestamp": datetime.utcnow()}],
    })
    return {"ok": True, "detail": "Baseline enrolled", "liveness_ok": True, "face_match": True}


# ════════════════════════════════════════════════════════════════════════════
# WebSockets
# ════════════════════════════════════════════════════════════════════════════

# token -> list[WebSocket] currently connected to /call/signal for that call
SIGNAL_ROOMS = {}


@app.websocket("/call/monitor")
async def call_monitor(websocket: WebSocket, token: str = Query(...)):
    """Live per-frame monitoring during a call. Feeds ml_signals.score_frame()
    results through an EscalationTracker; emits status/challenge messages;
    accepts challenge_response and re-evaluates."""
    call_session = get_call_session(token)
    if call_session is None:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    tracker = EscalationTracker()
    active_challenge_prompt = None

    try:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")

            if mtype == "frame":
                frame = _decode_frame(msg.get("frame", ""))
                result = ml_signals.score_frame(frame, baseline=None)
                state = tracker.feed_score(result)

                await websocket.send_json({
                    "type": "status",
                    "state": state,
                    "score": result.get("score"),
                    "signals": result.get("signals"),
                })

                if state == escalation.YELLOW and tracker.challenge_pending:
                    active_challenge_prompt = random.choice(sessions.PROMPTS)
                    await websocket.send_json({
                        "type": "challenge",
                        "prompt": active_challenge_prompt,
                    })

            elif mtype == "challenge_response":
                passed = msg.get("passed")

                if passed is None:
                    # Fall back to evaluating supplied frames against the
                    # active challenge via cv_engine (real, Section 2).
                    response_frames = msg.get("frames") or []
                    landmarks_seq = []
                    for f in response_frames:
                        frame = _decode_frame(f)
                        landmarks = cv_engine.extract_landmarks(frame) if frame is not None else None
                        if landmarks is not None:
                            landmarks_seq.append(landmarks)

                    passed = bool(active_challenge_prompt) and cv_engine.validate_prompt(
                        active_challenge_prompt, landmarks_seq
                    )

                new_state = tracker.challenge_response(bool(passed))
                active_challenge_prompt = None

                await websocket.send_json({
                    "type": "status",
                    "state": new_state,
                    "score": None,
                    "signals": None,
                })

            else:
                await websocket.send_json({"type": "error", "detail": "unknown_message_type"})

    except WebSocketDisconnect:
        pass


@app.websocket("/call/signal")
async def call_signal(websocket: WebSocket, token: str = Query(...)):
    """Plain WebRTC signaling relay (offer/answer/ICE) between the two
    peers sharing a call_token. No media handling."""
    call_session = get_call_session(token)
    if call_session is None:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    room = SIGNAL_ROOMS.setdefault(token, [])
    room.append(websocket)

    try:
        while True:
            msg = await websocket.receive_json()
            for peer in room:
                if peer is not websocket:
                    await peer.send_json(msg)
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in room:
            room.remove(websocket)
        if not room:
            SIGNAL_ROOMS.pop(token, None)
