from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import random
import time
from uuid import uuid4
from api.auth import generate_otp, verify_otp
from datetime import datetime
import tempfile
import os
import threading
import base64 as _base64

import cv2
import numpy as np
import mediapipe as mp
import face_recognition

from api.face_utils import get_face_encoding
from database.mongo import users_collection
from validators.livenessEngine import (
    LivenessEngine
)
from validators.landmarkUtils import (
    getEAR,
    getMAR,
    getYaw,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
)
from validators.thresholds import THRESHOLDS as _THRESHOLDS
from validators.actionChecks import checkActionCondition

engine = LivenessEngine()

# ── FaceMesh singleton (not thread-safe, guarded by lock) ─────────────────────
_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
_face_mesh_lock = threading.Lock()

# ── Verification sessions (in-memory, replay-attack defense) ──────────────────
SESSIONS = {}
_SESSION_TIMEOUT = 600  # 10 minutes

# ── Request Models ────────────────────────────────────────────────────────────
class SendOtpRequest(BaseModel):
    aadhaar: str
    name: str

class VerifyOtpRequest(BaseModel):
    aadhaar: str
    otp: str

class VerifyFramesRequest(BaseModel):
    aadhaar: str
    prompt: str
    frames: list
    timestamps: list = []
    session_id: Optional[str] = None
    prompt_index: Optional[int] = None
    monitor_frames: list = []
    monitor_timestamps: list = []
    reveal_shown_at: Optional[float] = None

app = FastAPI()

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── STEP 1 : Send OTP ─────────────────────────────────────────────────────────
@app.post("/register/send-otp")
def send_otp(request: SendOtpRequest):
    aadhaar = request.aadhaar
    name = request.name

    if not aadhaar or not name:
        raise HTTPException(status_code=400, detail="aadhaar and name are required")

    otp = generate_otp(aadhaar)

    response: dict = {"status": "otp_sent"}

    if os.getenv("APP_ENV", "development") == "development":
        response["otp"] = otp

    return response


# ── STEP 2 : Verify OTP ───────────────────────────────────────────────────────
@app.post("/register/verify-otp")
def verify_user(request: VerifyOtpRequest):
    aadhaar = request.aadhaar
    otp = request.otp

    if not aadhaar or not otp:
        raise HTTPException(status_code=400, detail="aadhaar and otp are required")

    if verify_otp(aadhaar, otp):
        return {"status": "verified"}

    return {"status": "failed"}


# ── Helpers for directional prompts ───────────────────────────────────────────
def _is_directional(prompt_key):
    """Check if a prompt contains turn_left or turn_right."""
    return "turn_left" in prompt_key or "turn_right" in prompt_key

def _make_unresolved(prompt_key):
    """Convert e.g. 'blink_turn_left' → 'blink_turn'."""
    return prompt_key.replace("_left", "").replace("_right", "")

def _resolve_direction(unresolved_key, param):
    """Resolve e.g. 'blink_turn' + 'left' → 'blink_turn_left'."""
    if param in ("left", "right"):
        return unresolved_key + "_" + param
    return unresolved_key


# ── STEP 3 : Liveness challenge prompts ───────────────────────────────────────
PROMPTS = [
    # Sequential
    "blink_smile", "blink_turn_left", "blink_turn_right", "blink_nod",
    "smile_turn_left", "smile_turn_right", "smile_nod",
    "nod_turn_left", "nod_turn_right",
    "raise_eyebrows_left", "raise_eyebrows_right",
    "raise_eyebrows_smile", "raise_eyebrows_nod", "raise_eyebrows_blink",
    "open_mouth_blink", "open_mouth_smile",
    "open_mouth_turn_left", "open_mouth_turn_right", "open_mouth_nod",
    # Simultaneous
    "nod_smile_together", "blink_smile_together",
    "raise_eyebrows_smile_together", "nod_open_mouth_together",
    "blink_open_mouth_together", "raise_eyebrows_open_mouth_together",
    "blink_raise_eyebrows_together",
    # Time-based
    "smile_hold_2sec", "blink_hold_3sec", "move_closer",
    "continuous_blink_5sec", "slow_smile",
]

@app.get("/register/challenge")
def get_challenge():
    selected = random.sample(PROMPTS, 3)

    session_id = uuid4().hex
    SESSIONS[session_id] = {
        "aadhaar": None,
        "prompts": selected,
        "created": time.time(),
        "monitor_encodings": [],
        "prompt_results": [],
        "reveal_params": [None, None, None],
        "last_monitor_ts": None,
        "continuity_broken": False,
        "identity_inconsistent": False,
    }

    # Build client-facing prompt list with late-reveal for directional prompts
    client_prompts = []
    for p in selected:
        if _is_directional(p):
            client_prompts.append({"key": _make_unresolved(p), "directional": True})
        else:
            client_prompts.append({"key": p, "directional": False})

    return {"session_id": session_id, "prompts": selected, "client_prompts": client_prompts}


# ── Late-reveal endpoint ──────────────────────────────────────────────────────
@app.get("/register/reveal")
def reveal_direction(session_id: str = Query(...), index: int = Query(...)):
    session = SESSIONS.get(session_id)
    if not session:
        return {"param": None, "revealed_at": None, "error": "invalid_session"}

    if time.time() - session["created"] > _SESSION_TIMEOUT:
        return {"param": None, "revealed_at": None, "error": "session_expired"}

    if index < 0 or index >= len(session["prompts"]):
        return {"param": None, "revealed_at": None, "error": "invalid_index"}

    full_prompt = session["prompts"][index]
    if not _is_directional(full_prompt):
        return {"param": None, "revealed_at": time.time() * 1000}

    # Pick random direction at reveal time (not challenge time)
    direction = random.choice(["left", "right"])
    session["reveal_params"][index] = direction

    # Update the actual prompt stored in session to match the revealed direction
    unresolved = _make_unresolved(full_prompt)
    session["prompts"][index] = _resolve_direction(unresolved, direction)

    return {"param": direction, "revealed_at": time.time() * 1000}


# ── STEP 4 : Verify frames from liveness prompt ───────────────────────────────
@app.post("/register/verify-frames")
def verify_frames(request: VerifyFramesRequest):

    aadhaar = request.aadhaar
    prompt = request.prompt
    frames = request.frames
    timestamps = request.timestamps
    session_id = request.session_id
    prompt_index = request.prompt_index
    monitor_frames_raw = request.monitor_frames
    monitor_timestamps = request.monitor_timestamps
    reveal_shown_at = request.reveal_shown_at

    # ── Session validation ─────────────────────────────────────────────────
    session = None
    is_session_mode = session_id is not None

    if is_session_mode:
        session = SESSIONS.get(session_id)
        if not session:
            return {"ok": False, "detail": "invalid_session"}
        if time.time() - session["created"] > _SESSION_TIMEOUT:
            return {"ok": False, "detail": "invalid_session"}

        # Resolve the actual prompt from session (server-side truth)
        if prompt_index is not None and 0 <= prompt_index < len(session["prompts"]):
            resolved_prompt = session["prompts"][prompt_index]
            prompt = resolved_prompt  # Override client-sent prompt
        else:
            return {"ok": False, "detail": "invalid_session"}

        session["aadhaar"] = aadhaar
    else:
        print("WARNING: verify-frames called without session_id (legacy client)")

    if not frames:
        return {"ok": False, "detail": "No frames received"}

    landmarks_sequence = []
    candidate_frames = []
    ts_sequence = []

    # =====================================================
    # PROCESS FRAMES
    # =====================================================

    for idx, dataurl in enumerate(frames):
        try:
            if "," in dataurl:
                dataurl = dataurl.split(",", 1)[1]

            img_bytes = _base64.b64decode(dataurl)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            with _face_mesh_lock:
                results = _face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                landmarks_sequence.append(landmarks)
                candidate_frames.append(frame)

                if timestamps and idx < len(timestamps):
                    ts_sequence.append(timestamps[idx])
                else:
                    ts_sequence.append(idx * 150)

        except Exception as e:
            print("Frame processing error:", e)
            continue

    # =====================================================
    # NO LANDMARKS
    # =====================================================

    if len(landmarks_sequence) == 0:
        return {"ok": False, "detail": "No face landmarks detected"}

    # =====================================================
    # DEBUG METRICS (for threshold calibration)
    # =====================================================

    if os.getenv("DEBUG_METRICS", "1") == "1" and landmarks_sequence:
        _ears, _mars, _yaws, _pitches, _eb_raises, _m_opens = [], [], [], [], [], []

        print(f"{'idx':>4} {'ts':>10} {'EAR':>8} {'MAR':>8} {'yaw':>8} {'pitch':>8} {'ebRaise':>8} {'mOpen':>8}")
        for _i, _lm in enumerate(landmarks_sequence):
            _e, _m, _y, _p = getEAR(_lm), getMAR(_lm), getYaw(_lm), getPitch(_lm)
            _eb, _mo = getEyebrowRaise(_lm), getMouthOpening(_lm)
            _ears.append(_e); _mars.append(_m); _yaws.append(_y)
            _pitches.append(_p); _eb_raises.append(_eb); _m_opens.append(_mo)
            _ts_val = ts_sequence[_i] if _i < len(ts_sequence) else _i * 150
            print(f"{_i:>4} {_ts_val:>10.0f} {_e:>8.4f} {_m:>8.4f} {_y:>8.4f} {_p:>8.4f} {_eb:>8.4f} {_mo:>8.4f}")

        def _stats(arr):
            return f"min={min(arr):.4f} max={max(arr):.4f} mean={sum(arr)/len(arr):.4f}"

        print(f"SUMMARY [{prompt}] EAR({_stats(_ears)}) MAR({_stats(_mars)}) "
              f"yaw({_stats(_yaws)}) pitch({_stats(_pitches)}) "
              f"ebRaise({_stats(_eb_raises)}) mOpen({_stats(_m_opens)})")
        print(f"THRESHOLDS[{prompt}] = {_THRESHOLDS.get(prompt, 'N/A')}")

    # =====================================================
    # MONITOR-FRAME CONTINUITY + IDENTITY CHECKS
    # =====================================================

    if is_session_mode and monitor_frames_raw:
        _check_monitor_continuity(session, monitor_frames_raw, monitor_timestamps)

    # =====================================================
    # FACE ENCODING (up to 3 evenly-spaced candidate frames)
    # =====================================================

    n = len(candidate_frames)
    if n == 1:
        selected_indices = [0]
    elif n == 2:
        selected_indices = [0, n - 1]
    else:
        selected_indices = [0, n // 2, n - 1]

    encodings = []
    for si in selected_indices:
        sel_frame = candidate_frames[si]
        h, w = sel_frame.shape[:2]
        if w > 480:
            scale = 480 / w
            sel_frame = cv2.resize(sel_frame, (480, int(h * scale)))
        encoding = get_face_encoding(sel_frame)
        if encoding is not None:
            encodings.append(encoding)

    face_found = len(encodings) > 0

    if not face_found:
        return {"ok": False, "detail": "No face detected in frames"}

    # =====================================================
    # IDENTITY CONSISTENCY (session mode)
    # =====================================================

    prompt_mean_enc = np.mean(encodings, axis=0)

    if is_session_mode:
        session["monitor_encodings"].append(prompt_mean_enc)
        _check_identity_consistency(session)

    # =====================================================
    # LIVENESS VALIDATION
    # =====================================================

    liveness_ok = engine.validate_prompt(prompt, landmarks_sequence, ts_sequence)
    print("PROMPT:", prompt)
    print("LANDMARK FRAMES:", len(landmarks_sequence))
    print("LIVENESS:", liveness_ok)

    if not liveness_ok:
        _record_prompt_result(session, prompt, False, reveal_shown_at, ts_sequence, landmarks_sequence)
        return _build_response(False, f"Liveness failed for prompt: {prompt}", session, prompt_index)

    # =====================================================
    # REACTION TIMING (log only)
    # =====================================================

    reaction_ms = _compute_reaction_ms(reveal_shown_at, ts_sequence, landmarks_sequence, prompt)

    # =====================================================
    # USER LOOKUP
    # =====================================================

    user = users_collection.find_one({"aadhaar": aadhaar})

    # ── EXISTING USER ─────────────────────────────────────────────────────
    if user:
        stored = np.array(user["face_encoding"])
        mean_enc = prompt_mean_enc
        distance = face_recognition.face_distance([stored], mean_enc)[0]
        match = bool(distance < 0.6)
        final_ok = bool(match and liveness_ok)

        users_collection.update_one(
            {"aadhaar": aadhaar},
            {"$push": {
                "liveness_sessions": {
                    "prompt": prompt,
                    "distance": float(distance),
                    "face_match": match,
                    "liveness_ok": liveness_ok,
                    "ok": final_ok,
                    "timestamp": datetime.utcnow(),
                }
            }},
        )

        _record_prompt_result(session, prompt, final_ok, reveal_shown_at, ts_sequence, landmarks_sequence, reaction_ms)

        # Check if this is the last prompt — write session summary
        _maybe_finalize_session(session, prompt_index, aadhaar)

        detail = "Liveness and face match passed" if final_ok else "Face match failed"
        return _build_response(final_ok, detail, session, prompt_index, extra={
            "distance": float(distance),
            "face_match": match,
            "liveness_ok": liveness_ok,
        })

    # ── FIRST TIME ENROLLMENT ─────────────────────────────────────────────
    else:
        mean_enc = prompt_mean_enc
        users_collection.insert_one({
            "aadhaar": aadhaar,
            "face_encoding": mean_enc.tolist(),
            "baseline": {"reaction": 0.4},
            "liveness_sessions": [{
                "prompt": prompt,
                "liveness_ok": True,
                "ok": True,
                "timestamp": datetime.utcnow(),
            }],
        })

        _record_prompt_result(session, prompt, True, reveal_shown_at, ts_sequence, landmarks_sequence, reaction_ms)
        _maybe_finalize_session(session, prompt_index, aadhaar)

        return _build_response(True, "Baseline enrolled", session, prompt_index)


# ── Session helper functions ──────────────────────────────────────────────────

def _check_monitor_continuity(session, monitor_frames_raw, monitor_timestamps):
    """Check for temporal gaps and face absence in monitor frames."""
    consecutive_no_face = 0

    for i, dataurl in enumerate(monitor_frames_raw):
        ts = monitor_timestamps[i] if i < len(monitor_timestamps) else None

        # Gap check against previous monitor timestamp
        if ts is not None and session["last_monitor_ts"] is not None:
            gap = ts - session["last_monitor_ts"]
            if gap > 4000:
                session["continuity_broken"] = True
                print(f"CONTINUITY: gap of {gap:.0f}ms detected between monitor frames")

        if ts is not None:
            session["last_monitor_ts"] = ts

        # Face presence check
        try:
            raw = dataurl.split(",", 1)[1] if "," in dataurl else dataurl
            img_bytes = _base64.b64decode(raw)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                consecutive_no_face += 1
            else:
                # Quick face detection (downscaled)
                h, w = frame.shape[:2]
                if w > 320:
                    scale = 320 / w
                    frame = cv2.resize(frame, (320, int(h * scale)))
                locs = face_recognition.face_locations(frame, model="hog")
                if len(locs) == 0:
                    consecutive_no_face += 1
                else:
                    # Also extract encoding for identity check (one per batch)
                    if i == len(monitor_frames_raw) // 2:
                        enc = get_face_encoding(frame)
                        if enc is not None:
                            session["monitor_encodings"].append(enc)
                    consecutive_no_face = 0
        except Exception:
            consecutive_no_face += 1

        if consecutive_no_face >= 3:
            session["continuity_broken"] = True
            print("CONTINUITY: 3+ consecutive monitor frames with no face detected")


def _check_identity_consistency(session):
    """Check max pairwise distance across all stored encodings."""
    encs = session["monitor_encodings"]
    if len(encs) < 2:
        return

    max_dist = 0.0
    for i in range(len(encs)):
        for j in range(i + 1, len(encs)):
            dist = face_recognition.face_distance(
                [np.array(encs[i])], np.array(encs[j])
            )[0]
            if dist > max_dist:
                max_dist = dist

    if max_dist > 0.6:
        session["identity_inconsistent"] = True
        print(f"IDENTITY: max pairwise distance {max_dist:.4f} exceeds threshold")


def _compute_reaction_ms(reveal_shown_at, ts_sequence, landmarks_sequence, prompt):
    """Compute reaction time from reveal to first condition-met frame."""
    if reveal_shown_at is None or not ts_sequence or not landmarks_sequence:
        return None

    # Determine first action from prompt
    from validators.promptMapping import PROMPT_STEPS
    steps = PROMPT_STEPS.get(prompt)
    if not steps:
        return None

    first_action = steps[0]
    for i, lm in enumerate(landmarks_sequence):
        if checkActionCondition(first_action, lm):
            reaction = ts_sequence[i] - reveal_shown_at
            print(f"REACTION: {reaction:.0f}ms for prompt={prompt}")
            return reaction

    return None


def _record_prompt_result(session, prompt, ok, reveal_shown_at, ts_sequence, landmarks_sequence, reaction_ms=None):
    """Store prompt result in session."""
    if session is None:
        return

    if reaction_ms is None:
        reaction_ms = _compute_reaction_ms(reveal_shown_at, ts_sequence, landmarks_sequence, prompt)

    session["prompt_results"].append({
        "prompt": prompt,
        "ok": ok,
        "reaction_ms": reaction_ms,
    })


def _maybe_finalize_session(session, prompt_index, aadhaar):
    """If this is the last prompt, write session summary to user record."""
    if session is None or prompt_index is None:
        return

    if prompt_index >= len(session["prompts"]) - 1:
        # Last prompt — write full session summary
        summary = {
            "session_prompts": session["prompt_results"],
            "continuity_ok": not session["continuity_broken"],
            "identity_consistent": not session["identity_inconsistent"],
            "timestamp": datetime.utcnow(),
        }
        users_collection.update_one(
            {"aadhaar": aadhaar},
            {"$push": {"liveness_sessions": summary}},
        )
        print(f"SESSION FINALIZED: continuity_ok={summary['continuity_ok']}, "
              f"identity_consistent={summary['identity_consistent']}")


def _build_response(ok, detail, session, prompt_index, extra=None):
    """Build the response dict with session integrity info."""
    resp = {"ok": ok, "detail": detail}
    if extra:
        resp.update(extra)

    if session is not None:
        continuity_ok = not session["continuity_broken"]
        identity_consistent = not session["identity_inconsistent"]

        resp["session"] = {
            "continuity_ok": continuity_ok,
            "identity_consistent": identity_consistent,
        }

        # On last prompt, fail overall if session integrity is bad
        if prompt_index is not None and prompt_index >= len(session["prompts"]) - 1:
            if not continuity_ok or not identity_consistent:
                resp["ok"] = False
                resp["detail"] = "session_integrity_failed"

    return resp


# ── Legacy video-upload registration (kept for backward compat) ───────────────
@app.post("/register")
async def register(file: UploadFile = File(...)):
    from api.blink import get_blink_rate

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    blink_list = []
    encodings = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        enc = get_face_encoding(frame)
        if enc is not None:
            encodings.append(enc)
        blink_list.append(get_blink_rate(frame))

    cap.release()
    os.unlink(video_path)

    if not encodings:
        return {"error": "No face detected in video"}

    final_encoding = np.mean(encodings, axis=0)
    blink_rate = sum(blink_list) / len(blink_list)
    baseline = {"blink_rate": float(blink_rate), "reaction": 0.4}

    users_collection.insert_one({
        "aadhaar": "temp_user",
        "face_encoding": final_encoding.tolist(),
        "baseline": baseline,
        "confidence": 0.5,
        "sessions": [],
    })

    return {"message": "User registered", "baseline": baseline}


# ── Frame-level verification (existing /verify endpoint) ──────────────────────
@app.post("/verify")
async def verify(file: UploadFile = File(...)):
    from api.blink import get_blink_rate

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    new_encoding = get_face_encoding(frame)
    if new_encoding is None:
        return {"error": "No face detected"}

    user = users_collection.find_one()
    if not user:
        return {"error": "No user found"}

    stored = np.array(user["face_encoding"])
    distance = face_recognition.face_distance([stored], new_encoding)[0]
    blink = get_blink_rate(frame)

    users_collection.update_one(
        {"_id": user["_id"]},
        {"$push": {
            "sessions": {
                "distance": float(distance),
                "confidence": float(1 - distance),
                "blink_rate": float(blink),
                "timestamp": datetime.utcnow(),
            }
        }},
    )

    return {
        "match": bool(distance < 0.6),
        "confidence_score": float(1 - distance),
        "distance": float(distance),
    }
