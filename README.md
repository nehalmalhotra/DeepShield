# DeepShield 🛡️

**Real-time deepfake detection for live video conferencing**

DeepShield is a browser-based security layer that continuously verifies meeting participants against their trusted identity baseline during live video calls — displaying live certification badges to flag anomalies in real time.

---

## 🚨 The Problem

Deepfake video calls are rising exponentially as generative AI becomes more accessible. Generic classifiers fail against novel variants that emerge daily. A real-world example: in March 2025, a finance director in Singapore was deceived into transferring ~$499,000 after a fake video conference with "senior executives."

DeepShield closes this gap.

---

## ✨ How It Works

| Phase          | Description                                                                                               |
| -------------- | --------------------------------------------------------------------------------------------------------- |
| **Enrollment** | One-time phone OTP verification + liveness challenges. Encrypted behavioral baseline stored securely.     |
| **Monitoring** | Live frame capture → physiological & behavioral signal extraction → comparison against personal baseline. |
| **Inference**  | Real-time suspicion scores for all participants with anomaly alerts and live certification badges.        |

### Detection Signals

- **rPPG** — remote photoplethysmography (blood-flow signals from facial skin)
- **Blink patterns** — natural blink rate and timing
- **Head motion dynamics** — micro-movements and natural head behavior
- **Lip-sync coordination** — audio-visual alignment

---

## 🏗️ Architecture

```
deepshield/
├── frontend/        # React.js — session UI, badge overlay, registration
├── backend/         # FastAPI — REST/WebSocket API, phone integration
├── ml/              # PyTorch — deepfake detection (FaceForensics++/GenConViT)
├── cv/              # MediaPipe — landmark detection, rPPG, blink, lip-sync
├── database/        # PostgreSQL — user baselines, session data
└── docs/            # Architecture diagrams, API docs, research notes
```

---

## 🛠️ Tech Stack

**Frontend:** React.js · getUserMedia API · Canvas API · HTML/CSS/JS  
**Backend:** Python · FastAPI · REST + WebSockets · JWT · HTTPS  
**ML/CV:** PyTorch · FaceForensics++ · GenConViT · MediaPipe Face Mesh · NumPy  
**Identity:** Phone OTP · PostgreSQL / Firebase
**Deployment:** Vercel (frontend) · Render (backend)

---

## ⚙️ Constraints

- Minimum 720p webcam
- Web browser environment (Chrome / Firefox / Edge)
- Inference latency target: **< 200ms**
- SMS delivery provider configuration required for production
- Adequate ambient lighting required for rPPG

---

## 🚀 Getting Started

### Prerequisites

- Node.js 18+
- Python 3.10+
- PostgreSQL 14+

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/deepshield.git
cd deepshield
```

### 2. Backend setup

```bash
cd backend
py -3.10 -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Or Command Prompt: .\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env  # fill in your credentials
$env:APP_ENV="development"   
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Development mode is explicit: it enables the development JWT fallback and
prints the development OTP to the backend terminal (`[DEV ONLY] OTP: ...`) as
well as returning it in the `dev_otp` response field. Production startup
requires a strong `JWT_SECRET` and configured LiveKit URL, API key, and API
secret; production requires a secure `wss://` LiveKit URL. The LiveKit API
secret stays in the backend. The authenticated
`/call/rooms/{room_id}/livekit-token` endpoint issues room-scoped participant
tokens after checking room membership. It never allows room administration.
Production startup never falls back to the development JWT secret or returns
`dev_otp`. Do not deploy with `APP_ENV=development`.

To use LiveKit during local development, set `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
and `LIVEKIT_API_SECRET` in `backend/.env` to match a running LiveKit server.
The API can start without LiveKit credentials in development, but calls will
not connect to the SFU until those values are configured.

#### Saving backend output to a file (Windows)

Gaze attempts (`GAZE_REVEAL` / `GAZE_ATTEMPT`), join results (`JOIN_VERIFY`),
LiveKit monitor errors and uvicorn's own lines are written to stderr. To keep
them for a trial while still seeing them live, run from `backend` in
PowerShell:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
$env:PYTHONUNBUFFERED = "1"   # flush print() lines immediately
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload 2>&1 |
  ForEach-Object { "$_" } | Tee-Object -FilePath logs\server.log
```

What to look for in it: successful `/enroll/monitor` heartbeats are not
access-logged (failures still are); instead each writes one `ENROLL_MONITOR`
line (gap since the previous heartbeat, face count, lock wait, processing
time, continuity), each enrollment step an `ENROLL_FACE_SAMPLES` line (frames,
single-face frames, dlib samples, face-box jumps, dlib time), and a broken
continuity a `WARNING ... Enrollment continuity broken` line with the reason.
The harmless Windows `ConnectionResetError [WinError 10054]` callback
tracebacks (a browser dropping a keep-alive connection) are filtered out.

`ForEach-Object { "$_" }` turns Windows PowerShell 5.1's stderr error records
back into plain lines; on PowerShell 7 `2>&1 | Tee-Object logs\server.log`
is enough. Use `-Append` on `Tee-Object` to keep earlier runs. `backend/logs/`
is gitignored (the `logs/` rule in the root `.gitignore`), so logs, which hold
room ids and member ids, are never committed. Then summarize gaze movement:

```powershell
python scripts\gaze_dx_distribution.py logs\server.log --format attempt
```

Enrollment requires explicit consent before the gaze or action camera flow
starts. Incomplete and failed attempts are stored separately from trusted user
profiles in MongoDB's `provisional_verification_evidence` collection. Records
contain only server-derived participant/session identifiers, check outcomes,
coarse frame-quality counts, an optional face-match distance, and sanitized
failure codes; frames, face encodings, landmarks, and feature vectors are not
stored there. `PROVISIONAL_EVIDENCE_TTL_SECONDS` defaults to 30 days (maximum
365 days). MongoDB TTL cleanup is supplemented by expiry cleanup when records
are written or read. A complete, consented enrollment is required to mark
identity verification complete and update the behavioral profile. For local
testing only, explicit `APP_ENV=development` permits call eligibility after
one successful action prompt; that path stores a face template marked
`development_only`, keeps identity status incomplete, and does not create or
update a behavioral profile. Production ignores development-only eligibility
and still requires all three prompts.

Use the virtual environment inside `backend/` only. The top-level `venv/` folder is unrelated to the backend and should not be used for running the API.

Each contributor should create their own local `.venv` inside `backend/`; the folder is ignored by Git and should not be committed.

### 3. Frontend setup

```bash
cd frontend
npm install
cp .env.example .env.local      # fill in your credentials
npm run dev
```

### 4. Database setup

```bash
cd database
psql -U postgres -f schemas/init.sql
```

---

## 📅 Work Plan

| Month | Milestone                                                                                   |
| ----- | ------------------------------------------------------------------------------------------- |
| 1     | Literature review, environment setup, phone OTP registration                                |
| 2     | rPPG extraction, blink detection, head motion tracking, lip-sync analysis, baseline builder |
| 3     | FastAPI backend, REST/WebSocket endpoints, PostgreSQL schema, getUserMedia capture          |
| 4     | Registration UI, badge overlay, integration testing, spoof attack simulations               |
| 5     | Performance optimisation, benchmarking, final demo video, cloud deployment                  |

---

## 👥 Team Contributions

| Area                | Responsibilities                                                                                   |
| ------------------- | -------------------------------------------------------------------------------------------------- |
| **ML**              | rPPG signal extraction, anomaly detection engine, behavioral baseline modeling, model optimization |
| **Computer Vision** | Blink pattern recognition, head motion dynamics, lip-sync coordination, frame processing pipeline  |
| **Backend**         | Phone OTP integration, PostgreSQL schema, FastAPI REST endpoints                                   |
| **Frontend**        | Chrome extension, registration UI, dashboard interface, badge rendering                            |
| **QA**              | Integration testing, spoof attack simulations, performance benchmarking, demo preparation          |

---

## 📄 License

This project is developed as a capstone project. See [LICENSE](LICENSE) for details.
