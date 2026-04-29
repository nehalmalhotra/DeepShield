import face_recognition
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
from backend.api.auth import generate_otp, verify_otp
import numpy as np
import cv2
from backend.api.blink import get_blink_rate
from datetime import datetime
import tempfile
import base64
import os
import mediapipe as mp
from backend.api.face_utils import get_face_encoding
from backend.database.mongo import users_collection
from backend.validators.livenessEngine import (
    LivenessEngine
)
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
engine = LivenessEngine()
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

    otp = generate_otp(aadhaar)          # generate_otp should return the OTP string

    response: dict = {"status": "otp_sent"}

    # Expose OTP only in development so the frontend can surface it for testing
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
    return {"prompts": selected}


# ── STEP 4 : Verify frames from liveness prompt ───────────────────────────────
# ── STEP 4 : Verify frames from liveness prompt ───────────────────────────────
@app.post("/register/verify-frames")
async def verify_frames(request: VerifyFramesRequest):

    aadhaar = request.aadhaar
    prompt = request.prompt
    frames = request.frames

    if not frames:
        return {
            "ok": False,
            "detail": "No frames received"
        }

    face_found = False

    encodings = []

    landmarks_sequence = []

    # =====================================================
    # PROCESS FRAMES
    # =====================================================

    for dataurl in frames:

        try:

            # Remove:
            # data:image/jpeg;base64,
            if "," in dataurl:
                dataurl = dataurl.split(",", 1)[1]

            img_bytes = base64.b64decode(dataurl)

            np_arr = np.frombuffer(
                img_bytes,
                np.uint8
            )

            frame = cv2.imdecode(
                np_arr,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                continue

            # =========================================
            # FACEMESH LANDMARKS
            # =========================================

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:

                landmarks = (
                    results
                    .multi_face_landmarks[0]
                    .landmark
                )

                landmarks_sequence.append(
                    landmarks
                )

            # =========================================
            # FACE ENCODING
            # =========================================

            encoding = get_face_encoding(frame)

            if encoding is not None:

                face_found = True

                encodings.append(encoding)

        except Exception as e:

            print("Frame processing error:", e)

            continue

    # =====================================================
    # NO FACE
    # =====================================================

    if not face_found:

        return {
            "ok": False,
            "detail": "No face detected in frames"
        }

    # =====================================================
    # NO LANDMARKS
    # =====================================================

    if len(landmarks_sequence) == 0:

        return {
            "ok": False,
            "detail": "No face landmarks detected"
        }

    # =====================================================
    # LIVENESS VALIDATION
    # =====================================================

    liveness_ok = engine.validate_prompt(
        prompt,
        landmarks_sequence
    )
    print("PROMPT:", prompt)
    print("LANDMARK FRAMES:", len(landmarks_sequence))
    print("LIVENESS:", liveness_ok)

    if not liveness_ok:

        return {
            "ok": False,
            "detail": f"Liveness failed for prompt: {prompt}"
        }

    # =====================================================
    # USER LOOKUP
    # =====================================================

    user = users_collection.find_one({
        "aadhaar": aadhaar
    })

    # =====================================================
    # EXISTING USER
    # =====================================================

    if user:

        stored = np.array(
            user["face_encoding"]
        )

        mean_enc = np.mean(
            encodings,
            axis=0
        )

        distance = face_recognition.face_distance(
            [stored],
            mean_enc
        )[0]

        match = bool(distance < 0.6)

        final_ok = bool(
            match and liveness_ok
        )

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

        return {

            "ok": final_ok,

            "distance": float(distance),

            "face_match": match,

            "liveness_ok": liveness_ok,
        }

    # =====================================================
    # FIRST TIME ENROLLMENT
    # =====================================================

    else:

        mean_enc = np.mean(
            encodings,
            axis=0
        )

        users_collection.insert_one({

            "aadhaar": aadhaar,

            "face_encoding":
                mean_enc.tolist(),

            "baseline": {
                "reaction": 0.4
            },

            "liveness_sessions": [{

                "prompt": prompt,

                "liveness_ok": True,

                "ok": True,

                "timestamp":
                    datetime.utcnow(),
            }],
        })

        return {

            "ok": True,

            "detail":
                "Baseline enrolled"
        }
# ── Legacy video-upload registration (kept for backward compat) ───────────────
@app.post("/register")
async def register(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    cap        = cv2.VideoCapture(video_path)
    blink_list = []
    encodings  = []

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
    blink_rate     = sum(blink_list) / len(blink_list)
    baseline       = {"blink_rate": float(blink_rate), "reaction": 0.4}

    users_collection.insert_one({
        "aadhaar":       "temp_user",
        "face_encoding": final_encoding.tolist(),
        "baseline":      baseline,
        "confidence":    0.5,
        "sessions":      [],
    })

    return {"message": "User registered", "baseline": baseline}


# ── Frame-level verification (existing /verify endpoint) ──────────────────────
@app.post("/verify")
async def verify(file: UploadFile = File(...)):
    contents = await file.read()
    npimg    = np.frombuffer(contents, np.uint8)
    frame    = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    new_encoding = get_face_encoding(frame)
    if new_encoding is None:
        return {"error": "No face detected"}

    user = users_collection.find_one()
    if not user:
        return {"error": "No user found"}

    stored   = np.array(user["face_encoding"])
    distance = face_recognition.face_distance([stored], new_encoding)[0]
    blink    = get_blink_rate(frame)

    users_collection.update_one(
        {"_id": user["_id"]},
        {"$push": {
            "sessions": {
                "distance":        float(distance),
                "confidence":      float(1 - distance),
                "blink_rate":      float(blink),
                "timestamp":       datetime.utcnow(),
            }
        }},
    )

    return {
        "match":            bool(distance < 0.6),
        "confidence_score": float(1 - distance),
        "distance":         float(distance),
    }