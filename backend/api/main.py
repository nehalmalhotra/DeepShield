import face_recognition
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import random
from backend.api.auth import generate_otp, verify_otp
import numpy as np
import cv2
from backend.api.blink import get_blink_rate
from datetime import datetime
import tempfile


# also import these properly (example)
from backend.api.face_utils import get_face_encoding
from backend.database.mongo import users_collection
app = FastAPI()

# CORS (frontend ke liye zaroori)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- STEP 1: Send OTP --------
@app.post("/register/send-otp")
def send_otp(data: dict):
    aadhaar = data.get("aadhaar")
    name = data.get("name")

    generate_otp(aadhaar)

    return {"status": "otp_sent"}


# -------- STEP 2: Verify OTP --------
@app.post("/register/verify-otp")
def verify_user(data: dict):
    aadhaar = data.get("aadhaar")
    otp = data.get("otp")

    if verify_otp(aadhaar, otp):
        return {"status": "verified"}

    return {"status": "failed"}

@app.post("/register")
async def register(file: UploadFile = File(...)):

    # 🔥 STEP 1: video ko temp file me save karo
    with tempfile.NamedTemporaryFile(delete=False) as temp:
        temp.write(await file.read())
        video_path = temp.name

    # 🔥 STEP 2: video open karo
    cap = cv2.VideoCapture(video_path)

    blink_list = []
    encodings = []

    # 🔥 STEP 3: frames loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # face encoding
        encoding = get_face_encoding(frame)
        if encoding is not None:
            encodings.append(encoding)

        # blink detection
        blink = get_blink_rate(frame)
        blink_list.append(blink)

    cap.release()

    # ❗ safety check
    if len(encodings) == 0:
        return {"error": "No face detected in video"}
    

    # 🔥 STEP 4: aggregate
    final_encoding = np.mean(encodings, axis=0)
    blink_rate = sum(blink_list) / len(blink_list)

    # 🔥 STEP 5: baseline
    baseline = {
        "blink_rate": float(blink_rate),
        "reaction": 0.4
    }

    # 🔥 STEP 6: store
    user_doc = {
        "aadhaar": "temp_user",
        "face_encoding": final_encoding.tolist(),
        "baseline": baseline,
        "confidence": 0.5,
        "sessions": []
    }

    users_collection.insert_one(user_doc)

    return {
        "message": "User registered",
        "baseline": baseline
    }
@app.post("/verify")
async def verify(file: UploadFile = File(...)):

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # 👉 new encoding
    new_encoding = get_face_encoding(frame)

    if new_encoding is None:
        return {"error": "No face detected"}

    # 👉 DB se user
    user = users_collection.find_one()

    if not user:
        return {"error": "No user found"}

    stored_encoding = np.array(user["face_encoding"])

    # 👉 STEP 3 (yahi)
    distance = face_recognition.face_distance(
        [stored_encoding],
        new_encoding
    )[0]
    blink = get_blink_rate(frame)

    # 🔥 YAHI ADD KARNA HAI
    users_collection.update_one(
        {"_id": user["_id"]},
        {
            "$push": {
                "sessions": {
                    "distance": float(distance),
                    "confidence": float(1 - distance),
                    "blink_rate": float(blink),
                    "timestamp": datetime.utcnow()
                }
            }
        }
    )

    return {
        "match": bool(distance) < 0.6,
        "confidence_score": float(1 - distance),
        "distance": float(distance)
    }


# -------- STEP 3: Liveness Prompts --------
# Combined prompts only - must match exactly the keys in PROMPT_LABELS in App.jsx
PROMPTS = [
    # ─── SEQUENTIAL PROMPTS (19) ───
    # Blink combinations
    "blink_smile",
    "blink_turn_left",
    "blink_turn_right",
    "blink_nod",
    
    # Smile combinations
    "smile_turn_left",
    "smile_turn_right",
    "smile_nod",
    
    # Nod combinations
    "nod_turn_left",
    "nod_turn_right",
    
    # Raise eyebrows combinations
    "raise_eyebrows_left",
    "raise_eyebrows_right",
    "raise_eyebrows_smile",
    "raise_eyebrows_nod",
    "raise_eyebrows_blink",
    
    # Open mouth combinations
    "open_mouth_blink",
    "open_mouth_smile",
    "open_mouth_turn_left",
    "open_mouth_turn_right",
    "open_mouth_nod",

    # ─── SIMULTANEOUS PROMPTS (7) ───
    "nod_smile_together",
    "blink_smile_together",
    "raise_eyebrows_smile_together",
    "nod_open_mouth_together",
    "blink_open_mouth_together",
    "raise_eyebrows_open_mouth_together",
    "blink_raise_eyebrows_together",

    # ─── TIME-BASED PROMPTS (5) ───
    "smile_hold_2sec",
    "blink_hold_3sec",
    "move_closer",
    "continuous_blink_5sec",
    "slow_smile",
]

@app.get("/register/challenge")
def get_challenge():
    # Select 3 random combined prompts
    selected = random.sample(PROMPTS, 3)
    return {"prompts": selected}