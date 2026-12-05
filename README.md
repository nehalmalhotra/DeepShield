# DeepShield

**Active challenge-response identity and liveness verification for video calls**

DeepShield checks that each person in a video call is the human who enrolled
under that account. It does not try to decide whether arbitrary footage is a
deepfake. Each user enrolls once, with consent, and gives a face template and a
behavioral baseline. Before every call they pass a fresh gaze challenge and a
face match. During the call the server compares their live video with their
own baseline and periodically issues new liveness challenges. If a
participant fails a challenge, their call token is revoked.

DeepShield ships its own video-call app, built on [LiveKit](https://livekit.io)
(LiveKit Cloud). It is not a plug-in for Zoom, Meet or Teams.

This is a capstone project. Thresholds and fusion weights are engineering
defaults that have not been calibrated against a dataset (see
[Current status](#current-status)).

---

## The problem

In early 2024, an employee in the Hong Kong office of the engineering firm
Arup joined a video conference with people who looked and sounded like the
company's UK-based CFO and other colleagues. All of them were deepfakes. On
their instructions, the employee made 15 transfers totalling HK$200 million
(about US$25 million). Hong Kong police reported the case in February 2024,
and Arup confirmed in May 2024 that it was the victim.

A similar case followed in March 2025, when a finance director in Singapore
was deceived into transferring ~$499,000 after a fake video conference with
"senior executives."

These attacks work because a video call gives a convincing face and voice but
no proof that a live, enrolled person is behind them. Generic deepfake
classifiers lag behind new generators. DeepShield asks a different question:
can this participant respond, live and on demand, to prompts they could not
have anticipated, while matching the face and behavior they enrolled with?

---

## How it works

| Step | What happens |
| ---- | ------------ |
| **1. Phone OTP (simulated)** | The user enters a name and phone number and receives a 6-digit OTP (5-minute expiry, 3 attempts, 30-second resend cooldown). **There is no SMS provider:** in development the OTP is printed to the backend terminal and returned in the response. A verified OTP issues a JWT. |
| **2. Consented enrollment** | The user must tick an explicit biometric-processing consent before any camera step. Enrollment is a 3-dot **gaze-following** challenge followed by **3 action prompts**, chosen at random from 31 face actions (blink, smile, head turn, nod, eyebrow raise, open mouth, and sequential, simultaneous or timed combinations) plus a hand-over-face **occlusion** prompt. The server runs MediaPipe Face Mesh (with iris landmarks) and MediaPipe Hands on the submitted frames to check each action. It computes dlib 128-D face encodings (via `face_recognition`) on frontal, single-face frames. When enrollment completes, the server stores a **face template** (the mean of the step encodings) and a **behavioral profile** built from Face Mesh landmark features (eye aspect ratio, mouth aspect ratio, blink timing, yaw/pitch/roll). |
| **3. Join-time re-verification** | Before every call the user passes a fresh 3-dot gaze challenge (up to 2 tries, each a fresh 3-dot sequence; any missed dot ends that try), followed by `/call/join-verify`. Every gaze step and every join frame must match the enrolled template and each other (Euclidean distance < `JOIN_FACE_MATCH_THRESHOLD`, default 0.6). Users without an enrollment are refused (`not_enrolled`). Success issues a call token valid for 1 hour. |
| **4. Room and media** | With the call token the user creates a room (6-character code) or joins one by code. The backend then issues a room-scoped LiveKit participant token (5-minute TTL; camera and microphone publish and subscribe only, with no room-admin rights). |
| **5. In-call monitoring** | The backend joins each LiveKit room as a **hidden, subscribe-only participant** and analyzes each participant's camera track server-side, so client-submitted frames are never trusted for monitoring. Live landmark features are compared with that participant's enrolled baseline (behavioral consistency). If enabled, GenConViT adds an advisory visual signal. The two are fused into one result per participant (see [Detection signals](#detection-signals)). |
| **6. In-call liveness challenges** | At random intervals (default 120 s, ±25%) the server issues a new challenge. Every third challenge is an occlusion prompt; the others are random action prompts. The user has 20 s to respond. **A failed or timed-out action challenge revokes the call token:** the monitor socket closes with code 4403, room routes reject the token, the room is notified, and the user must pass join verification again. A failed occlusion challenge is recorded as `insufficient` and does not revoke the token. |
| **7. What participants see** | One status per remote participant: **Checking…**, **Verified** or **Unverified**. No score or raw signal is shown. A participant whose identity verification is not complete always shows as **Unverified**. The status is recomputed about once per second, so it can change during the call. |

### How the per-participant result is decided

The server computes this in [backend/verification_fusion.py](backend/verification_fusion.py):

1. **Identity gate.** If the participant's identity verification status is not
   `verified`, the result is **Unverified** and no score is computed.
2. **Observation window.** For the first 15 s of a camera track the result is
   **Checking…**.
3. **Baseline required.** If the participant has no usable behavioral baseline,
   the result is **Unverified**. The reasons are `NO_BASELINE`,
   `BASELINE_PROVISIONAL` and `ID_MISMATCH`. A baseline becomes *established*
   only after 3 qualifying enrollment sessions
   (`BEHAVIORAL_MIN_BASELINE_SESSIONS`). Until then it is *provisional*.
4. **Weighted score.** The available signals are combined with renormalized
   weights: behavioral 0.8, GenConViT 0.2. If less than 0.5 of the weight is
   available, the result stays **Checking…**, so GenConViT alone never decides.
   A score ≥ 0.5 gives **Verified**; anything lower gives **Unverified**.

### Replay and injection defenses

Each of these defenses is implemented in the code:

- **Late reveal of challenge parameters.** An action is not known when the
  step starts: the client shows a 3-second "Get ready" countdown, then asks the
  server to reveal the action. Directional prompts (left/right) are resolved
  on the server at reveal time. Each reveal permits exactly one verification
  (`stale_attempt` / `not_revealed` otherwise), and each retry reveals a new
  action. Gaze dot positions are revealed one at a time in the same way.
- **Response-window timing.** The verification must reach the server within
  the response window (default 4 s, longer for timed prompts) plus 1.5 s of
  network grace, measured on the **server clock** from its own reveal time.
  Every frame's capture timestamp must fall inside the window. Reaction time
  (reveal to first passing frame) is computed and logged, but it does not
  decide pass or fail.
- **Session continuity.** During enrollment the client sends about one camera
  heartbeat per second to `/enroll/monitor`. A gap over 4 s, or more than 3
  consecutive heartbeats without a face (outside an action's own excused
  window), ends the enrollment session (`continuity_broken`). A broken session
  can never commit an enrollment.
- **Cross-prompt face consistency.** All step encodings in one enrollment must
  stay within 0.6 of each other (`identity_consistent`). At join time, each
  gaze step, each join frame and the mean of the join frames must match the
  template and each other.
- **Single face.** At least 80% of a step's frames must contain exactly one
  face. A frame with two or more faces rejects the encoding.
- **Occlusion frame replay checks.** Frames for in-call occlusion challenges
  must carry unique frame IDs, unique content hashes and increasing sequence
  numbers and timestamps. Completed challenge IDs cannot be replayed.

---

## Detection signals

Only the signals listed here are implemented and wired into the running system.

| Signal | Where it is used | Implementation | Role |
| ------ | ---------------- | -------------- | ---- |
| Face identity | Enrollment, join, gaze steps | dlib 128-D encodings via `face_recognition`, computed in a separate worker process | Hard gate |
| Action liveness prompts | Enrollment, in-call challenges | MediaPipe Face Mesh landmarks: eye aspect ratio (blink), smile ratio, mouth opening, eyebrow raise, yaw/pitch (turn, nod), face size (move closer) | Hard gate at enrollment; failure revokes the call token in a call |
| Occlusion (hand over face) | Enrollment prompt pool, every third in-call challenge | MediaPipe Hands + Face Mesh | Enrollment gate; in-call failure is recorded, not revoked |
| Gaze following | Enrollment (3 dots), every join (2 dots) | MediaPipe iris landmarks | Hard gate |
| Behavioral consistency | In call (LiveKit track, server-side) | Live eye aspect ratio, mouth aspect ratio and head yaw/pitch/roll compared with the enrolled baseline. Blink features are recorded at enrollment but excluded on the live path: frames are sampled every 0.2 s, which misses most blinks. | Primary fused signal (weight 0.8) |
| GenConViT ED (optional) | In call (LiveKit track, server-side) | Pinned [GenConViT](https://github.com/erprogs/GenConViT) ED model on face crops sampled every 3 s per participant | **Advisory** fused signal (weight 0.2), uncalibrated, off by default |

rPPG and lip-sync analysis are **not implemented** (see [Future work](#future-work)).

---

## Architecture

```
deepshield/
├── backend/                 # FastAPI app (run from this directory)
│   ├── api/main.py          # All HTTP + WebSocket routes, enrollment, join, in-call challenges
│   ├── config.py            # Validated settings (APP_ENV, JWT, LiveKit)
│   ├── sessions.py          # Enrollment/gaze sessions, late reveal, continuity, identity consistency
│   ├── cv_engine.py         # MediaPipe Face Mesh/Hands, prompt validation, gaze estimation
│   ├── ml_signals.py        # dlib encoder worker process
│   ├── livekit_monitoring.py# Hidden LiveKit subscriber; server-side per-participant analysis
│   ├── verification_fusion.py # Per-participant Checking/Verified/Unverified decision
│   ├── verification_log.py  # Local CSV of fused results (backend/logs/)
│   ├── escalation.py        # GREEN/YELLOW/RED tracker (not yet fed; see Current status)
│   ├── rooms.py             # In-memory rooms with 6-character codes
│   ├── provisional_evidence.py # Enrollment-attempt evidence with TTL
│   ├── security_limits.py   # Frame/body/message size and rate limits
│   ├── deepfake/            # GenConViT ED adapter and bounded inference worker
│   ├── validators/          # Liveness thresholds, behavioral features/profile/risk
│   ├── database/mongo.py    # MongoDB client (users, provisional evidence)
│   ├── scripts/             # Smoke test, latency benches, gaze log analysis
│   └── tests/               # pytest suite
├── frontend/                # React 19 + Vite 8 SPA (login, enrollment, profile, call join, call room)
├── certs/                   # your local mkcert dev certificate for Vite HTTPS (generated, not committed)
├── cv/extractors/           # Early prototypes (blink, head pose, rPPG); NOT used by the backend
├── ml/inference/            # Early baseline-builder prototype; NOT used by the backend
└── docs/                    # ws-protocol.md, audit and diagnosis notes
```

Some runtime state is held **in process memory**, not in a database: OTP
codes, enrollment and gaze sessions, call tokens and rooms. Restarting the
backend clears all of it. MongoDB stores user records and provisional
enrollment evidence.

The WebSocket message protocol is documented in [docs/ws-protocol.md](docs/ws-protocol.md).
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) predates the current design and is out of date.

---

## Tech stack

**Frontend:** React 19 · React Router 7 · Vite 8 (HTTPS dev server and API proxy) · `livekit-client` and `@livekit/components-react` · getUserMedia and Canvas for enrollment frames · Vitest  
**Backend:** Python 3.10 · FastAPI · Uvicorn · REST and WebSockets · JWT (HS256) · `livekit-api` and `livekit` (rtc) Python SDKs  
**CV/ML:** MediaPipe 0.10.14 (Face Mesh, Hands) · dlib via `face_recognition` 1.3.0 · OpenCV · NumPy · PyTorch 2.3 + timm 0.6.5 (GenConViT ED, optional)  
**Data:** MongoDB (local or Atlas) via PyMongo  
**Video:** LiveKit Cloud (SFU)

`requirements.txt` also lists `asyncpg`, `sqlalchemy` and `alembic`, but no code
imports them. PostgreSQL is not used.

---

## Getting started

### Prerequisites

- **Python 3.10.** This is the version used by CI and the team's virtual
  environments; other versions are untested.
- **Node.js 22.12 or newer.** Vite 8 needs `^20.19 || >=22.12`, and Vitest 5 needs `>=22.12`.
- **MongoDB:** a local `mongod` or a MongoDB Atlas cluster.
- **A LiveKit Cloud project:** its URL, API key and API secret. Calls cannot connect without one.
- **dlib** for `face_recognition` (see the Windows note below).
- A webcam, a modern browser with getUserMedia and WebRTC, and reasonable
  lighting (frames that are too dark are rejected as `poor_lighting`).

### 1. Clone the repository

```powershell
git clone https://github.com/nehalmalhotra/DeepShield.git
cd DeepShield
```

### 2. Backend setup

PowerShell (Windows):

```powershell
cd backend
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1          # Command Prompt: .\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

bash (macOS/Linux):

```bash
cd backend
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

**dlib on Windows.** `face_recognition` depends on `dlib`, which pip builds
from source. That needs CMake and the Visual Studio C++ build tools. The
team's working environment avoids the build: it uses the prebuilt `dlib-bin`
wheel and installs `face_recognition` without its dependency on `dlib`. If the
plain install fails on dlib, this reproduces that setup:

```powershell
python -m pip install dlib-bin
Get-Content requirements.txt | Where-Object { $_ -notmatch '^face_recognition' } | Set-Content "$env:TEMP\ds-requirements.txt"
python -m pip install -r "$env:TEMP\ds-requirements.txt"
python -m pip install --no-deps face_recognition==1.3.0
python -m pip install face_recognition_models Click
```

`pip check` will then report `face-recognition requires dlib, which is not
installed`. That warning is expected, because `dlib-bin` provides the `dlib`
module under a different package name.

Then edit `backend/.env`. The minimum for local development:

| Variable | Set it to |
| -------- | --------- |
| `APP_ENV` | `development` (**unset means `production`**) |
| `MONGO_URI` | your MongoDB connection string (or set `MONGO_ALLOW_IN_MEMORY_FALLBACK=true` to run without MongoDB; nothing persists) |
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | your LiveKit Cloud project values (`wss://<project>.livekit.cloud`) |
| `JWT_SECRET` | any value in development (a built-in development secret is used if empty) |

`api/main.py` loads `backend/.env` at startup. Variables already set in the
shell take precedence over the file. All variables are listed in
[Environment variables](#environment-variables).

### 3. Run the backend

The app module is `api.main:app`, and it must be started **from the `backend/`
directory**: it imports `config`, `sessions` and its other modules as
top-level modules. Uvicorn serves **plain HTTP**; the backend has no TLS in
development.

**One machine** (backend on loopback only):

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```bash
cd backend
source .venv/bin/activate
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**About `--reload`.** Add `--reload` only while editing backend code. Every
reload restarts the process, which:

- drops all in-memory state (OTP codes, enrollment sessions, call tokens and
  rooms), so anyone mid-enrollment or mid-call is cut off;
- restarts the dlib encoder process;
- with GenConViT enabled, reloads the model and re-hashes the checkpoint on the
  next call.

Do not use `--reload` for demos, recorded trials or GenConViT runs. Do not use
`--workers` greater than 1: the state lives in one process.

At startup, `APP_ENV=production` (or an unset `APP_ENV`) refuses to start
without a strong `JWT_SECRET` and complete LiveKit credentials. Any
environment refuses to start if MongoDB is unreachable, unless the in-memory
fallback is explicitly enabled in development.

### 4. Run the frontend

```powershell
cd frontend
npm install
npm run dev
```

The same commands work in bash. Open **https://localhost:5173**.

- **HTTPS is required, and you generate the certificate yourself.** Browsers
  allow camera access (getUserMedia) only on a secure origin.
  `frontend/vite.config.js` serves the dev server over HTTPS with
  `certs/deepshield.pem` and `certs/deepshield-key.pem`, and refuses to start
  without them. The private key is **not in the repository** (`.gitignore`
  excludes `certs/*.pem` and other key files), so every machine creates its
  own pair once, from the repository root, with
  [mkcert](https://github.com/FiloSottile/mkcert)
  (`winget install FiloSottile.mkcert`, `choco install mkcert`,
  `brew install mkcert`, or a release binary):

  ```powershell
  New-Item -ItemType Directory -Force certs
  mkcert -install
  mkcert -key-file certs/deepshield-key.pem -cert-file certs/deepshield.pem localhost 127.0.0.1 <your-LAN-IP>
  ```

  ```bash
  mkdir -p certs
  mkcert -install
  mkcert -key-file certs/deepshield-key.pem -cert-file certs/deepshield.pem localhost 127.0.0.1 <your-LAN-IP>
  ```

  `mkcert -install` adds a local root CA to this machine's trust store, so the
  browser here trusts the certificate without a warning. Include every
  address other devices will use (for Windows Mobile Hotspot, usually
  `192.168.137.1`). These files are development-only: never commit them and
  never reuse them anywhere else. A dev key was committed in the past and is
  still in Git history, so do not trust or reuse that old certificate.
- **The Vite proxy reaches the backend over plain HTTP.** The frontend calls
  relative paths (`/auth`, `/config`, `/profile`, `/enroll`, `/call`). Vite
  proxies them to `http://127.0.0.1:8000`, and the `/call/monitor` and
  `/call/signal` WebSockets to `ws://127.0.0.1:8000`. The browser talks HTTPS
  and `wss://` to Vite; Vite talks HTTP and `ws://` to Uvicorn. The proxy
  target is hard-coded, so Vite and the backend must run on the **same
  machine**. Only the machine running Vite needs the development certificate;
  a second laptop used only as a browser client does not need the certificate
  files.
- **Frontend environment variables:** none. The frontend reads no
  `import.meta.env` variables and has no `.env` file. The LiveKit server URL
  comes from the backend's token response.

### 5. Two laptops on the same network

Laptop A runs both the backend and the Vite dev server. Laptop B only needs a
browser.

1. On laptop A, start the backend exactly as in the one-machine setup
   (`--host 127.0.0.1`). Laptop B never talks to the backend directly. It
   reaches Vite, and Vite proxies to `localhost:8000` on laptop A. The
   backend is plain HTTP, so keeping it on loopback avoids exposing it on the
   network.
2. Start the frontend on laptop A with `npm run dev`. `server.host: true` in
   `vite.config.js` already makes Vite listen on all interfaces, and it
   prints the network URL.
3. Find laptop A's LAN IP (`ipconfig` in PowerShell, `ip addr` or `ifconfig`
   in bash). If laptop A shares its connection through Windows Mobile Hotspot,
   the address is usually `192.168.137.1`. Make sure the certificate you
   generated in step 4 of the one-machine setup includes it.
4. Allow inbound TCP 5173 on laptop A (PowerShell as Administrator):

   ```powershell
   New-NetFirewallRule -DisplayName "DeepShield Vite 5173" -Direction Inbound -Protocol TCP -LocalPort 5173 -Action Allow -Profile Private
   ```

5. On laptop B, open `https://<laptop-A-IP>:5173`. To avoid the certificate
   warning, generate the certificate with that IP included (step 4 above) and
   trust laptop A's mkcert root CA on laptop B (`mkcert -CAROOT` shows where
   it is). Laptop B does not need the app's certificate or private key; never
   copy `rootCA-key.pem` or `deepshield-key.pem` to it. Otherwise, accept the
   warning.
6. Both laptops need internet access: browsers connect directly to LiveKit
   Cloud for media, and the backend's hidden monitor connects to it too.

Binding the backend to `0.0.0.0` (`--host 0.0.0.0`) is only needed when
another device must call the API directly, without the Vite proxy. That
exposes the API over unencrypted HTTP to the whole network. The current
frontend setup does not need it.

### 6. Database (MongoDB)

The backend uses **MongoDB only**, through `MONGO_URI` (database
`deepshield`).

- **Local:** `MONGO_URI=mongodb://localhost:27017/`
- **Atlas:** `MONGO_URI=mongodb+srv://<user>:<password>@<cluster-host>/`.
  Add your IP to the Atlas network access list.

At startup the backend pings the server (2-second timeout) and aborts if that
fails. The exception is `APP_ENV=development` with
`MONGO_ALLOW_IN_MEMORY_FALLBACK=true`, which uses a non-persistent in-memory
store. No schema migration is needed. These collections and indexes are
created automatically:

| Collection | Contents | Indexes created at startup |
| ---------- | -------- | -------------------------- |
| `users` | phone, name, member ID, face template, behavioral profile, identity verification status, consent record | none |
| `provisional_verification_evidence` | one record per enrollment step attempt (see below) | TTL index `provisional_evidence_ttl` on `expires_at` (`expireAfterSeconds=0`); `provisional_evidence_participant_time` on `(participant_id, server_timestamp desc)` |

### 7. GenConViT (optional, advisory)

GenConViT ED is off by default. Without it, behavioral consistency is the only
fused signal. To enable it:

1. Clone the upstream source **as a git checkout** at the pinned commit. The
   backend checks the revision with `git rev-parse HEAD`, so an extracted zip
   is rejected:

   ```powershell
   git clone https://github.com/erprogs/GenConViT D:\models\GenConViT
   git -C D:\models\GenConViT checkout 2c1d0bd7eecea94926595781a744e3f4b8b55290
   ```

2. Download `genconvit_ed_inference.pth` from the
   [model card](https://huggingface.co/Deressa/GenConViT). Place it at
   `<checkout>\weight\genconvit_ed_inference.pth`, or point
   `DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH` at it. Its SHA-256 must be
   `86f0c2e875016435def7d031b357bda5dc0061367290d73de121186df3f03f8c`. The
   weights are licensed **CC BY-NC 4.0** (non-commercial) and are not stored
   in this repository.
3. Make sure `timm==0.6.5` (in `requirements.txt`) and **PyYAML** are
   installed. `deepfake/genconvit_ed.py` imports `yaml`, but PyYAML is not
   listed in `requirements.txt`:

   ```powershell
   python -m pip install timm==0.6.5 PyYAML
   ```

4. Set the variables in `backend/.env`:

   ```ini
   DEEPSHIELD_GENCONVIT_ENABLED=true
   DEEPSHIELD_GENCONVIT_SOURCE_PATH=D:\models\GenConViT
   # CPU-only machine: pick one of these
   DEEPSHIELD_GENCONVIT_DEVICE=cpu
   # DEEPSHIELD_GENCONVIT_ALLOW_CPU=true
   ```

**GPU and CPU behavior.** With `DEVICE=auto` the worker uses CUDA when it is
available. Without CUDA it refuses to run on CPU unless `ALLOW_CPU=true` or
`DEVICE=cpu`. `DEVICE=cuda` fails if CUDA is missing. `PRECISION=fp16` is
CUDA-only. The default PyPI `torch==2.3.0` wheel on Windows is CPU-only. A
CUDA build must be installed from the PyTorch package index.

**Startup.** The model is not loaded when the API starts. It loads in the
background, on the worker's own thread, when the first LiveKit room monitor
starts (the first `livekit-token` request). Loading includes hashing the
checkpoint. Load time and per-inference latency have **not been measured**.
After video starts, the signal needs at least 3 observations at 3-second
intervals, so it cannot contribute for roughly the first 9 s. If it is
disabled or fails to load, calls and behavioral monitoring continue without
it, and the startup log shows the reason (for example,
`GenConViT worker disabled: DEEPSHIELD_GENCONVIT_ENABLED is not 'true'`).

---

## Environment variables

All variables are read by the backend; the frontend reads none.
[backend/.env.example](backend/.env.example) lists every one, with tuning
knobs commented out at their defaults.

**Core**

| Variable | Dev | Prod | Default | Purpose |
| -------- | --- | ---- | ------- | ------- |
| `APP_ENV` | set to `development` | `production` | `production` | `development`, `test` or `production`. Gates the dev OTP, dev JWT fallback, skip button, partial enrollment, debug metrics and in-memory DB fallback |
| `JWT_SECRET` | optional | **required** (≥32 chars, ≥8 distinct, no placeholder text) | built-in dev secret in development only | Signs user JWTs |
| `JWT_ALGORITHM` | optional | optional | `HS256` | Must be `HS256` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | optional | optional | `60` | JWT lifetime |
| `LIVEKIT_URL` | needed for calls | **required**, `wss://` | none | LiveKit server URL; returned to browsers in token responses |
| `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | needed for calls | **required** | none | Sign participant and monitor tokens; the secret never leaves the backend. All three LiveKit values must be set together |
| `MONGO_URI` | required (unless fallback) | **required** | none | MongoDB connection string |
| `MONGO_ALLOW_IN_MEMORY_FALLBACK` | optional | ignored | `false` | Development only: use a non-persistent store when MongoDB is unavailable |
| `ALLOWED_ORIGINS` | optional | set for your frontend origin | `http://localhost:5173,http://127.0.0.1:5173` | CORS allow-list (irrelevant behind the Vite proxy) |
| `LIVENESS_TEST_MODE` | optional | must be off | `false` | Relaxes action-prompt checks and shows a TEST MODE banner; startup fails if set outside development |
| `FACE_MATCH_TEST_MODE` | optional | must be off | `false` | Development only: relaxes face-match distance cutoffs to at least `0.8` and shows a DEMO MODE banner; results are not valid verification and startup fails outside development |
| `DEBUG_METRICS` | optional | ignored | on in development | Per-frame liveness metric tables in the log |
| `DEEPSHIELD_VERIFICATION_DEBUG` | optional | keep `false` | on only in development | Sends fused score detail to clients for the `?debug=1` call panel |
| `PROVISIONAL_EVIDENCE_TTL_SECONDS` | optional | optional | `2592000` (30 days, max 365 days) | Retention of enrollment-attempt evidence |
| `ROOM_TTL_SECONDS` / `MEMBER_STALE_SECONDS` | optional | optional | `7200` / `30` | Idle room expiry; time before a disconnected member is stale |
| `FACE_MATCH_THRESHOLD` | optional | optional | `0.6` | Euclidean distance cutoff for enrollment, gaze steps, and monitor samples (uncalibrated) |
| `JOIN_FACE_MATCH_THRESHOLD` | optional | optional | follows `FACE_MATCH_THRESHOLD` | Optional Euclidean distance cutoff for join and in-call face checks |

**GenConViT** (`backend/deepfake/config.py`, `backend/deepfake/worker.py`). All
are optional. Booleans must be exactly `true` or `false`.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `DEEPSHIELD_GENCONVIT_ENABLED` | `false` | Enables the worker |
| `DEEPSHIELD_GENCONVIT_SOURCE_PATH` | none | Pinned GenConViT git checkout |
| `DEEPSHIELD_GENCONVIT_ED_CHECKPOINT_PATH` | `<source>/weight/genconvit_ed_inference.pth` | ED checkpoint |
| `DEEPSHIELD_GENCONVIT_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `DEEPSHIELD_GENCONVIT_PRECISION` | `fp32` | `fp32` or `fp16` (CUDA only) |
| `DEEPSHIELD_GENCONVIT_ALLOW_CPU` | `false` | Permit CPU when `DEVICE=auto` and CUDA is missing |
| `DEEPSHIELD_GENCONVIT_SAMPLE_INTERVAL_SECONDS` | `3` (2–4) | Per-participant sampling interval |
| `DEEPSHIELD_GENCONVIT_QUEUE_CAPACITY` | `8` (1–32) | Queued crops |
| `DEEPSHIELD_GENCONVIT_MAX_INFERENCES_PER_SECOND` | `4` (1–8) | Global rate limit |
| `DEEPSHIELD_GENCONVIT_OBSERVATION_WINDOW_SIZE` | `5` (1–16) | Rolling window |
| `DEEPSHIELD_GENCONVIT_MIN_OBSERVATIONS` | `3` | Observations before the signal is available |
| `DEEPSHIELD_GENCONVIT_MAX_OBSERVATION_AGE_SECONDS` | `30` (10–120) | Observation staleness |
| `DEEPSHIELD_GENCONVIT_MAX_JOB_AGE_SECONDS` | `12` (1–60) | Queued-job staleness |

**Tuning (all optional; defaults are uncalibrated engineering values)**

| Area | Variables (defaults) | Read in |
| ---- | -------------------- | ------- |
| Fusion | `DEEPSHIELD_FUSION_WEIGHT_FACE_MATCH` (0.30), `DEEPSHIELD_FUSION_WEIGHT_BEHAVIORAL` (0.35), `DEEPSHIELD_FUSION_WEIGHT_GENCONVIT` (0.15), `DEEPSHIELD_FUSION_WEIGHT_LIVENESS` (0.20), `DEEPSHIELD_FUSION_WEIGHT_APPEARANCE` (0.0), `DEEPSHIELD_FUSION_MIN_AVAILABLE_WEIGHT` (0.55), `DEEPSHIELD_BADGE_YELLOW_MIN` (0.50; the verified threshold, older name `DEEPSHIELD_FUSION_VERIFIED_MIN_SCORE`), `DEEPSHIELD_BADGE_GREEN_MIN` (0.65), `DEEPSHIELD_FUSION_SMOOTHING_SECONDS` (10), `DEEPSHIELD_FUSION_HYSTERESIS_MARGIN` (0.05), `DEEPSHIELD_VERIFICATION_WINDOW_SECONDS` (15), `DEEPSHIELD_FUSION_BEHAVIORAL_MAX_AGE_SECONDS` (5), `DEEPSHIELD_LIVENESS_HISTORY` (3) | `verification_fusion.py` |
| Verification CSV | `DEEPSHIELD_VERIFICATION_CSV` (true), `DEEPSHIELD_VERIFICATION_CSV_PATH` (`backend/logs/verification_results.csv`), `DEEPSHIELD_VERIFICATION_TRIAL_LABEL` (empty) | `verification_log.py` |
| In-call challenges | `CHALLENGE_INTERVAL_SECONDS` (120), `CHALLENGE_TIMEOUT_SECONDS` (20), `OCCLUSION_CAPTURE_SECONDS` (8), `OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES` (3), `OCCLUSION_RELEASE_CONSECUTIVE_FRAMES` (2) | `api/main.py` |
| Enrollment | `ACTION_RESPONSE_WINDOW_MS` (4000), `ACTION_NETWORK_GRACE_MS` (1500), `HEAD_MOVE_FACE_LOSS_MAX_MS` (1000), `ENROLLMENT_OCCLUSION_REQUIRED_MS` (3000), `GAZE_JOIN_MAX_SEQUENCES` (2), `GAZE_ENROLL_MAX_SEQUENCES` (3), `GAZE_JOIN_MAX_NEW_SESSIONS` (3), `GAZE_ENROLL_MAX_NEW_SESSIONS` (6), `GAZE_NEW_SESSION_WINDOW_SECONDS` (600) | `sessions.py` |
| Identity sampling | `IDENTITY_MAX_SAMPLES_PER_STEP` (6), `IDENTITY_MAX_ABS_YAW` (0.25), `IDENTITY_MAX_ABS_PITCH` (0.30) | `api/main.py`, `cv_engine.py` |
| Gaze | `GAZE_MOVEMENT_MIN_X` (0.04), `GAZE_MOVEMENT_MIN_Y` (0.03), `GAZE_VERTICAL_MODE` (off), `GAZE_MIN_REACTION_MS` (120), `GAZE_MAX_REACTION_MS` (1000), `GAZE_OFF_AXIS_MAX_DRIFT` (0.35), `GAZE_TARGET_AXIS_EPS` (0.5), `GAZE_BASELINE_FRAMES` (3), `MIN_FRAMES_FOR_GAZE_CHECK` (3) | `cv_engine.py` |
| Behavioral features | `BEHAVIORAL_CLOSED_EAR_THRESHOLD` (0.12), `BEHAVIORAL_OPEN_EAR_THRESHOLD` (0.20), `BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS` (1000) | `validators/behavioralFeatures.py` |
| Behavioral profile | `BEHAVIORAL_MIN_BASELINE_SESSIONS` (3, min 2), `BEHAVIORAL_MIN_SESSION_OBSERVATION_MS` (1000), `BEHAVIORAL_MAX_INVALID_FRAME_RATIO` (0.25), `BEHAVIORAL_MAX_DUPLICATE_FRAME_RATIO` (0.25), `BEHAVIORAL_MAX_CROSS_SESSION_CV` (0.50), `BEHAVIORAL_MAX_YAW_PITCH_STD` (0.25), `BEHAVIORAL_MAX_ROLL_CIRCULAR_STD_RAD` (0.35), plus per-feature `BEHAVIORAL_MIN_<FEATURE>_SESSIONS` and `BEHAVIORAL_MIN_<FEATURE>_OBSERVATIONS` for EAR, MAR, BLINK_DURATION, BLINK_INTERVAL, BLINK_FREQUENCY, YAW, PITCH, ROLL | `validators/behavioralProfile.py` |
| Live deviation | `BEHAVIORAL_RISK_MIN_OBSERVATION_MS` (1000), `BEHAVIORAL_RISK_MIN_VALID_FRAMES` (5), `BEHAVIORAL_RISK_MAX_INVALID_RATIO` (0.25), `BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO` (0.25), `BEHAVIORAL_RISK_MIN_COVERAGE` (0.60), `BEHAVIORAL_RISK_ELEVATED_THRESHOLD` (0.65), `BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES` (2), `BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION` (0.25), `BEHAVIORAL_YAW_PITCH_Z_THRESHOLD` (2.5), `BEHAVIORAL_YAW_PITCH_FLOOR_STD` (0.05), `BEHAVIORAL_ROLL_ANGLE_THRESHOLD_DEGREES` (15) | `validators/behavioralRisk.py` |
| Live window | `LIVE_BEHAVIORAL_WINDOW_MS` (7000), `LIVE_BEHAVIORAL_MAX_FRAME_GAP_MS` (1500), `LIVE_BEHAVIORAL_MAX_SEEN_ENTRIES` (10000) | `validators/liveBehavioralAccumulator.py` |
| Resource limits | `MAX_ENCODED_FRAME_BYTES`, `MAX_FRAME_WIDTH`, `MAX_FRAME_HEIGHT`, `MAX_FRAME_PIXELS`, `MAX_HTTP_BODY_BYTES`, `MAX_WS_MESSAGE_BYTES`, `MAX_FRAMES_PER_REQUEST`, `MAX_FRAMES_PER_TOKEN_PER_MINUTE`, `MAX_MESSAGES_PER_TOKEN_PER_MINUTE`, `MAX_CONCURRENT_FRAME_WORK`, `MAX_CONCURRENT_HEARTBEATS` (values in `.env.example`) | `security_limits.py` |
| dlib worker | `DEEPSHIELD_DLIB_SUBPROCESS` (true) | `ml_signals.py` |

`scripts/smoke_test.py` also reads `BASE_URL` (default `http://127.0.0.1:8000`) and `WS_URL`.

---

## Development mode vs production

`APP_ENV=development` must be set explicitly. When it is:

- The OTP is printed to the backend terminal (`[DEV ONLY] OTP: ...`) and
  returned in the `dev_otp` response field. The login page does not display
  it; read it from the terminal.
- An empty `JWT_SECRET` falls back to a built-in development secret.
- A **Skip** button appears for enrollment steps. A skipped step counts as
  failed, and that session can never commit an enrollment.
- **Partial enrollment for local testing:** after 1 or 2 of the 3 action
  prompts pass, the user becomes call-eligible. Their identity status stays
  `incomplete` and the `identity_verification` record is marked
  `development_only`. A face template is stored only if the user has no valid
  one yet, and no behavioral profile is created or updated. In a call such a
  user always shows as **Unverified**.
- `DEBUG_METRICS` and `DEEPSHIELD_VERIFICATION_DEBUG` default to on.

Production (`APP_ENV=production`, or `APP_ENV` unset) never falls back to the
development JWT secret, never returns `dev_otp`, ignores development-only
eligibility, and requires all three prompts. It requires a strong `JWT_SECRET`
and complete LiveKit credentials with a `wss://` URL. **Because no SMS provider
is integrated, production mode currently has no way to deliver the OTP.** Do
not deploy with `APP_ENV=development`.

The LiveKit API secret stays in the backend. The authenticated
`/call/rooms/{room_id}/livekit-token` endpoint issues a room-scoped participant
token only after checking that the caller is a member of that room. It never
grants room administration. Without LiveKit credentials, development starts
normally, but `livekit-token` returns 503 `livekit_not_configured` and calls
cannot connect.

## Enrollment evidence and retention

Enrollment requires explicit consent before the gaze or action camera flow
starts. Every action-step attempt, passed or failed, writes one record to
MongoDB's `provisional_verification_evidence` collection. That collection is
separate from user profiles. When a session completes and commits, its
passing attempts are marked `verified`.

A record contains only:

- server-derived participant and session identifiers;
- the prompt code and attempt number;
- which checks were attempted and passed;
- coarse frame-quality counts;
- an optional face-match distance;
- sanitized failure codes.

Frames, face encodings, landmarks and feature vectors are never stored there.
`PROVISIONAL_EVIDENCE_TTL_SECONDS` defaults to 30 days (maximum 365 days). The
MongoDB TTL index is supplemented by explicit expiry cleanup whenever records
are written or read. A complete, consented enrollment is required to mark
identity verification complete and to update the behavioral profile.

## Saving backend output to a file (Windows)

Gaze attempts (`GAZE_REVEAL` / `GAZE_ATTEMPT`), action prompts
(`ACTION_REVEAL` / `ACTION_ATTEMPT`), join results (`JOIN_VERIFY`), LiveKit
monitor errors and Uvicorn's own lines are written to stderr. To keep them for
a trial while still watching them live, run this from `backend` in PowerShell:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
$env:PYTHONUNBUFFERED = "1"   # flush print() lines immediately
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 2>&1 |
  ForEach-Object { "$_" } | Tee-Object -FilePath logs\server.log
```

What to look for in the log:

- Successful `/enroll/monitor` heartbeats are not access-logged (failures
  still are). Instead, each writes one `ENROLL_MONITOR` line: the gap since
  the previous heartbeat, face count, lock wait, processing time and
  continuity.
- Each enrollment step writes an `ENROLL_FACE_SAMPLES` line: frames,
  single-face frames, dlib samples, face-box jumps and dlib time.
- A broken continuity writes a `WARNING ... Enrollment continuity broken` line
  with the reason.
- The harmless Windows `ConnectionResetError [WinError 10054]` callback
  tracebacks (a browser dropping a keep-alive connection) are filtered out.

`ForEach-Object { "$_" }` turns the stderr error records of Windows
PowerShell 5.1 back into plain lines. On PowerShell 7,
`2>&1 | Tee-Object logs\server.log` is enough. Add `-Append` to `Tee-Object`
to keep earlier runs.

`backend/logs/` is gitignored (the `logs/` rule in the root `.gitignore`).
Logs hold room IDs and member IDs, so they must never be committed. The same
folder holds `verification_results.csv`, one row per fused verification result
for FAR/FRR analysis; label a trial with `DEEPSHIELD_VERIFICATION_TRIAL_LABEL`.
To summarize gaze movement afterwards:

```powershell
python scripts\gaze_dx_distribution.py logs\server.log --format attempt
```

## Virtual environments

Use only the virtual environment inside `backend/` (`backend/.venv`). The
top-level `venv/` and `venv310/` folders are not the backend environment;
don't use them to run the API. Each contributor creates their own
`backend/.venv`. It is ignored by Git and must not be committed.

---

## Running tests

Backend (no MongoDB, LiveKit or camera needed; `tests/conftest.py` forces
development mode, the in-memory store and in-process dlib stubs):

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q
```

```bash
cd backend && source .venv/bin/activate && python -m pytest tests -q
```

Current result (branch `updatebranch`, 29 Nov 2026): **731 passed, 1 skipped**.
The skipped test needs a real face photo at `backend/tests/fixtures/face.jpg`,
which is not bundled.

Frontend:

```powershell
cd frontend
npm test
```

Current result: **33 tests passed** in 11 files.

---

## Troubleshooting

| Symptom | Cause and fix |
| ------- | ------------- |
| Vite logs `EPROTO ... wrong version number` and Uvicorn logs `Invalid HTTP request received` | The proxy target is `https://` (or `wss://`), but Uvicorn serves plain HTTP. The targets in `frontend/vite.config.js` must be `http://localhost:8000` and `ws://localhost:8000`. |
| The GenConViT (visual) signal never appears; the log says `GenConViT worker disabled: DEEPSHIELD_GENCONVIT_ENABLED is not 'true'` | Set `DEEPSHIELD_GENCONVIT_ENABLED=true`, exactly that value. `1` or `yes` is a configuration error. Then check the other requirements in [GenConViT](#7-genconvit-optional-advisory): the git checkout at the pinned commit, the checkpoint SHA-256, `timm` and PyYAML, and `DEVICE=cpu` or `ALLOW_CPU=true` on a CPU-only machine. The log names the failing step. |
| A call never connects; `livekit-token` returns 503 `livekit_not_configured` | `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` are missing or still placeholders in `backend/.env`. Restart the backend after setting them. A 503 `server_side_media_monitor_unavailable` means the backend's own connection to LiveKit failed: check the URL, credentials and internet access. |
| Backend exits with `JWT_SECRET must be ...` or `LIVEKIT_URL, ... are required in production` | `APP_ENV` is unset, which means production. Set `APP_ENV=development` for local work. |
| Backend exits with `MongoDB unavailable (...)` | `MONGO_URI` is missing or unreachable (for Atlas, check the IP access list). For a throwaway local run, set `MONGO_ALLOW_IN_MEMORY_FALLBACK=true` with `APP_ENV=development`. |
| `ModuleNotFoundError: No module named 'config'` | Uvicorn was started outside `backend/`. Run it from `backend/`. |
| The camera does not start / `getUserMedia` is undefined | The page is not on a secure origin. Use `https://localhost:5173` (or the HTTPS LAN URL), not `http://`. |
| No OTP arrives | No SMS is sent. In development, copy it from the backend terminal (`[DEV ONLY] OTP: ...`). |
| A participant shows **Unverified** right after enrolling | Expected until their behavioral baseline is established: it needs 3 qualifying enrollment sessions (`BASELINE_PROVISIONAL`). |

---

## Deployment

No deployment configuration exists in the repository: no Vercel, Render or
Docker files. Hosting the frontend on Vercel and the backend on Render is
**planned, not done**. Before it can work:

- The backend keeps OTPs, enrollment sessions, call tokens and rooms in
  process memory. It must run as a **single process and a single instance**.
  The `/call/monitor` WebSocket is stateful, so any load balancer also needs
  **sticky sessions**. Scaling beyond one instance needs shared state first.
- The frontend calls relative API paths that the Vite dev server proxies. A
  production build has no proxy, so the hosting layer must route `/auth`,
  `/config`, `/profile`, `/enroll` and `/call` (including WebSocket upgrades)
  to the backend, or the frontend must be changed to use an API base URL.
- An SMS provider is required before production login can work.
- TLS must terminate in front of Uvicorn; the backend serves none itself.

---

## Constraints

- A webcam is required. Enrollment requests 640×480; there is no minimum
  resolution check.
- A browser environment with getUserMedia and WebRTC on a secure (HTTPS) origin.
- Adequate, even lighting. Dark frames are rejected (`poor_lighting`), and
  Face Mesh and Hands detection degrade in low light.
- One face in frame during enrollment and join.
- Up to 8 monitored participants per room.
- Internet access to LiveKit Cloud.

---

## Current status

**Working**

- Name and phone OTP login (simulated delivery) with JWT.
- Consented enrollment: 3-dot gaze challenge plus 3 random action or occlusion
  prompts, with late reveal, server-clock response windows, session continuity
  and cross-prompt face consistency. Unlimited step retries within the session
  timeout.
- Join-time re-verification: 2-dot gaze challenge and face match bound to the
  same face across all steps.
- LiveKit video calls with 6-character room codes and room-scoped tokens.
- Server-side monitoring of each participant's LiveKit track; behavioral
  consistency against the enrolled baseline; optional GenConViT advisory
  signal; a fused Checking/Verified/Unverified status per participant.
- Periodic in-call liveness challenges; call-token revocation on a failed or
  timed-out action challenge.
- Profile page showing identity, gaze and baseline status. Provisional
  evidence with TTL. A CSV log of fused results for FAR/FRR analysis.

**In progress / known gaps**

- `backend/escalation.py` defines a GREEN/YELLOW/RED tracker (≥0.85 green,
  ≥0.60 yellow, otherwise red) intended for a validated detector score.
  Nothing feeds it yet: its state stays `unknown` and it does **not** drive
  token revocation. Revocation comes only from failed liveness challenges.
- No thresholds or fusion weights have been calibrated. There are no FAR/FRR,
  accuracy or latency measurements in the repository yet.
- GenConViT has not been benchmarked on this hardware (load time and CPU
  latency unknown).
- A behavioral baseline needs 3 enrollment sessions before in-call results
  can be **Verified**.

## Future work

- **rPPG** (remote photoplethysmography). Only an unused prototype exists in
  `cv/extractors/rppg_extractor.py`.
- **Lip-sync / audio-visual coordination.** Not implemented.
- **Chrome extension / Google Meet overlay.** Only a message-schema draft
  exists (`extension_message_schema.md`).
- Feeding a validated score into the GREEN/YELLOW/RED escalation tracker.
- Real SMS OTP delivery.
- Calibration of thresholds and fusion weights on recorded trials (FAR/FRR).
- Shared state (for example Redis) for multi-instance deployment, and cloud
  deployment.
- Blink features on the live path (they need a higher analysis frame rate).

---

## Team contributions

| Area | Member | Responsibilities |
| ---- | ------ | ---------------- |
| **Backend** | Nehal | Phone OTP (simulated), MongoDB persistence, FastAPI REST and WebSocket endpoints |
| **CV / ML** | Vandana Verma | MediaPipe, dlib, GenConViT |
| **Video-call app** | Ananya Gupta | LiveKit-based video-call app |
| **Frontend** | | Registration UI, dashboard interface, badge rendering |
| **QA** | | Integration testing, spoof attack simulations, performance benchmarking, demo preparation |

---

## License and attribution

No license file has been added to this repository yet. GenConViT source code
([erprogs/GenConViT](https://github.com/erprogs/GenConViT)) is MIT licensed.
The GenConViT ED checkpoint is **CC BY-NC 4.0**. Model: Deressa Wodajo et al.,
"Deepfake Video Detection Using Generative Convolutional Vision Transformer"
([arXiv:2307.07036](https://arxiv.org/abs/2307.07036)). See
[backend/deepfake/README.md](backend/deepfake/README.md).
