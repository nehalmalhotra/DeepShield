from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import random
from auth import generate_otp, verify_otp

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