# DeepShield — report facts

Facts gathered from the code, configs, docs, tests and git history of this repository on 2026-12-02 (branch `updatebranch`, HEAD `51927a0`). Every fact cites its source. "NOT FOUND" means the repository does not contain it. Where two sources disagree, the code is treated as current and the disagreement is listed in §18.

No secrets appear here: environment variables are given by name and code default only.

---

## 1. Project summary

DeepShield is an active challenge-response identity and liveness verification system for video calls. It checks that each person in a call is the human who enrolled under that account; it does not try to classify arbitrary footage as a deepfake (`README.md`, intro). A user logs in with a phone number and a simulated OTP, gives explicit biometric consent, and enrolls. Enrollment is a 3-dot "follow the dot" gaze check plus 3 random action prompts (blink, smile, head turn, occlusion and others), checked server-side with MediaPipe Face Mesh and Hands. A dlib 128-D face template and a landmark-based behavioural profile are stored in MongoDB (`README.md` "How it works"; `backend/api/main.py` `_commit_enrollment_face_encoding`). Before every call the user passes a fresh 3-dot gaze check bound to the enrolled face, then `/call/join-verify`, which issues a call token (`backend/api/main.py` `_do_join_verify`). Calls run on the project's own LiveKit-based video app. A hidden, subscribe-only server participant analyses each participant's LiveKit camera track. It fuses four signals into a per-participant Trust Dashboard badge: face match, behavioural consistency, an optional GenConViT deepfake signal, and liveness. Randomly timed in-call liveness checks hold the checked person's published video on one frame while they answer (`backend/livekit_monitoring.py`, `backend/verification_fusion.py`, `frontend/src/utils/checkFreeze.js`). `README.md` and `docs/ws-protocol.md` describe it as a capstone project whose thresholds and fusion weights are uncalibrated engineering defaults.

---

## 2. Tech stack with exact versions

### 2.1 Runtime

| Item | Version | Pinned? | Source |
|---|---|---|---|
| Python | 3.10 (CI); local `.venv` is 3.10.11 | CI pins `3.10` | `.github/workflows/ci.yml`; `.venv/pyvenv.cfg` |
| Node.js | CI: 18; README requires ≥ 22.12 (Vite 8, Vitest 5); local: v22.17.0 | CI pins 18 | `.github/workflows/ci.yml`; `README.md` "Prerequisites"; `node --version` |
| MongoDB server | not pinned (local `mongod` or Atlas) | — | `README.md` §6 |
| LiveKit server | LiveKit Cloud (SFU); no version in repo | NOT FOUND | `README.md` "Tech stack" |

### 2.2 Backend dependencies (`backend/requirements.txt`; no `pyproject.toml` exists)

| Package | Spec | Pinned? | Used by code? |
|---|---|---|---|
| fastapi | ==0.111.0 | yes | yes (`api/main.py`) |
| uvicorn[standard] | ==0.29.0 | yes | yes (server) |
| websockets | ==12.0 | yes | yes |
| python-multipart | ==0.0.9 | yes | NOT FOUND as an import |
| livekit-api | ==1.1.1 | yes | yes (`AccessToken`, `VideoGrants`) |
| livekit (rtc SDK) | ==1.1.7 | yes | yes (`livekit_monitoring.py` `rtc.VideoStream`) |
| python-jose[cryptography] | ==3.3.0 | yes | NOT FOUND as an import (JWT uses PyJWT) |
| passlib[bcrypt] | ==1.7.4 | yes | NOT FOUND as an import |
| httpx | ==0.27.0 | yes | tests (FastAPI TestClient) |
| PyJWT | ==2.8.0 | yes | yes (`auth_jwt.py`) |
| pytest | ==8.2.0 | yes | tests |
| pytest-asyncio | ==0.23.7 | yes | tests |
| torch | ==2.3.0 | yes | GenConViT (local `.venv` has `2.3.0+cu121`) |
| torchvision | ==0.18.0 | yes | GenConViT |
| mediapipe | ==0.10.14 | yes | Face Mesh (478 pts incl. iris), Hands (`cv_engine.py`) |
| protobuf | >=4.25.3,<5 | **range** | mediapipe dependency |
| numpy | ==1.26.4 | yes | yes |
| opencv-python | ==4.9.0.80 | yes | yes |
| Pillow | ==10.3.0 | yes | yes |
| scikit-learn | ==1.4.2 | yes | NOT FOUND as an import |
| face_recognition | ==1.3.0 | yes | dlib 128-D encodings (`api/face_utils.py`, `ml_signals.py`) |
| dlib | **not listed** | **unpinned** | Local env uses `dlib-bin` (installed: dlib 20.0.1) per `README.md` "dlib on Windows" |
| timm | ==0.6.5 | yes | GenConViT |
| PyYAML | **not listed** | **missing** | imported by `deepfake/genconvit_ed.py` (`README.md` §7 step 3) |
| asyncpg | ==0.29.0 | yes | **unused** (`README.md`: "no code imports them") |
| sqlalchemy[asyncio] | ==2.0.30 | yes | **unused** |
| alembic | ==1.13.1 | yes | **unused** |
| pymongo | ==4.13.0 | yes | MongoDB driver (`database/mongo.py`) |
| python-dotenv | ==1.0.1 | yes | loads `backend/.env` (`api/main.py`) |
| pydantic | ==2.7.1 | yes | request models |
| pydantic-settings | ==2.2.1 | yes | NOT FOUND as an import |

Installed in local `.venv` (from `pip list`): fastapi 0.111.0, uvicorn 0.29.0, livekit 1.1.7, livekit-api 1.1.1, livekit-protocol 1.1.17, pymongo 4.13.0, mediapipe 0.10.14, face-recognition 1.3.0, dlib 20.0.1, torch 2.3.0+cu121, timm 0.6.5, numpy 1.26.4, pydantic 2.7.1, PyJWT 2.8.0, python-jose 3.3.0, pytest 8.2.0, websockets 12.0, httpx 0.27.0.

### 2.3 Frontend dependencies (`frontend/package.json`; resolved versions from `frontend/package-lock.json`)

| Package | Spec (caret = unpinned minor) | Resolved | Kind |
|---|---|---|---|
| react | ^19.2.4 | 19.2.4 | dep |
| react-dom | ^19.2.4 | 19.2.4 | dep |
| react-router-dom | ^7.14.0 | 7.18.1 | dep |
| livekit-client | ^2.25.0 | 2.25.0 | dep |
| @livekit/components-react | ^2.9.26 | 2.9.26 | dep |
| @livekit/components-styles | ^1.2.0 | 1.2.0 | dep |
| @mediapipe/tasks-vision | ^0.10.34 | 0.10.34 | dep |
| prop-types | ^15.8.1 | 15.8.1 | dep |
| vite | ^8.0.4 | 8.1.3 | dev |
| @vitejs/plugin-react | ^6.0.1 | 6.0.1 | dev |
| vitest | ^5.1.2 | 5.1.2 | dev |
| @testing-library/react | ^16.3.2 | 16.3.2 | dev |
| jsdom | ^26.1.0 | 26.1.0 | dev |
| eslint | ^9.39.4 | 9.39.4 | dev |
| @eslint/js, eslint-plugin-react-hooks, eslint-plugin-react-refresh, globals, @types/react, @types/react-dom | ^9.39.4, ^7.0.1, ^0.5.2, ^17.4.0, ^19.2.14, ^19.2.3 | — | dev |

Root `package.json` (separate, legacy): `@mediapipe/camera_utils ^0.3.1675466862`, `@mediapipe/face_mesh ^0.4.1633559619`. NOT FOUND as imports in `frontend/src`.

All frontend specs use `^`; exact versions are fixed only by `package-lock.json` (CI uses `npm ci`).

### 2.4 ML models

| Model | Where it comes from | Source |
|---|---|---|
| MediaPipe Face Mesh (refine landmarks → 478 points incl. 10 iris) and MediaPipe Hands | bundled with `mediapipe==0.10.14` | `backend/cv_engine.py` `_new_face_mesh`, `_TOTAL_LANDMARKS = 478` |
| dlib ResNet 128-D face encoder, 5-point "small" landmark model, `num_jitters=1` | `face_recognition` / `face_recognition_models` | `backend/api/face_utils.py` `FACE_TEMPLATE_PROVENANCE` |
| GenConViT ED | upstream git checkout `erprogs/GenConViT` at commit `2c1d0bd7eecea94926595781a744e3f4b8b55290`; weights `genconvit_ed_inference.pth` downloaded from the Hugging Face model card `Deressa/GenConViT`, SHA-256 `86f0c2e8…3f03f8c` checked at load; weights licensed CC BY-NC 4.0, code MIT; **not stored in the repo** | `backend/deepfake/config.py` `GENCONVIT_SOURCE_COMMIT`, `GENCONVIT_ED_CHECKPOINT_SHA256`; `backend/deepfake/genconvit_ed.py` `verify_checkpoint`, `_verify_source_revision`; `README.md` §7 |

### 2.5 Test frameworks

Backend: pytest 8.2.0 + pytest-asyncio 0.23.7 (`backend/requirements.txt`). Frontend: Vitest 5.1.2 + @testing-library/react 16.3.2 + jsdom 26.1.0 (`frontend/package.json`). Coverage tools (`coverage`, `pytest-cov`, `@vitest/coverage-*`): NOT FOUND.

---

## 3. Repository structure

```
DeepShield/
├── .github/workflows/ci.yml   CI: backend pytest (Py 3.10) + frontend lint/test/build (Node 18); triggers on main/develop only
├── README.md                  Main documentation (current)
├── CONTRIBUTING.md            Branch/commit conventions, module ownership
├── extension_message_schema.md  Draft schema for a Chrome/Meet extension (no code)
├── recon_face_match.md        Historical recon notes for branch deepfake-new
├── package.json               Legacy root deps (@mediapipe/camera_utils, face_mesh), unused
├── backend/                   FastAPI app; run from this directory (`api.main:app`)
│   ├── api/
│   │   ├── main.py            All HTTP + WebSocket routes, enrollment, gaze, join, in-call checks (5405 lines)
│   │   ├── auth.py            In-memory OTP store: generate/verify/cooldown
│   │   ├── face_utils.py      dlib encoding validation, FACE_TEMPLATE_PROVENANCE
│   │   ├── security_event.py  Pydantic schema for a participant analysis event (schema only)
│   │   ├── blink.py, behvior.py  Small legacy helpers
│   ├── appearance/            Plug-in point for appearance checks (no-op stubs; weight 0)
│   ├── auth_jwt.py            JWT issue/decode (PyJWT, HS256)
│   ├── config.py              Validated settings: APP_ENV, JWT, LiveKit
│   ├── cv_engine.py           MediaPipe wrappers, prompt validation, gaze estimation/judgement, face boxes
│   ├── database/mongo.py      MongoDB client + in-memory fallback; collections and indexes
│   ├── database/schemas/models/user_model.py  Empty file (0 bytes)
│   ├── deepfake/              GenConViT ED loader, preprocessing, inference service, bounded worker
│   ├── escalation.py          GREEN/YELLOW/RED tracker (not fed; state stays "unknown")
│   ├── gaze_config.py         GAZE_VERTICAL_MODE off|shadow|on
│   ├── livekit_monitoring.py  Hidden LiveKit subscriber; per-participant pipelines, fusion, dashboard
│   ├── log_hygiene.py         Log filters (WinError 10054, quiet /enroll/monitor access lines)
│   ├── ml_signals.py          dlib encoder worker process; legacy score_frame (not_implemented)
│   ├── phone_numbers.py       E.164 (+91) normalisation
│   ├── provisional_evidence.py  Per-attempt evidence records with TTL
│   ├── rooms.py               In-memory rooms, 6-char codes, check-in-progress state
│   ├── security_limits.py     Frame/body/message size limits, sliding-window rate limiter
│   ├── sessions.py            Enrollment + gaze sessions, late reveal, continuity, gaze sequences
│   ├── verification_fusion.py Fused score, badge, smoothing/hysteresis (ScoreStabilizer)
│   ├── verification_log.py    CSV of every fused result (backend/logs/, gitignored)
│   ├── validators/            Liveness thresholds, prompt mapping, occlusion, behavioural features/profile/risk
│   ├── scripts/               Calibration, migration, benchmarks, smoke tests (see §12)
│   └── tests/                 pytest suite: 66 test files, 1017 tests (§11)
├── frontend/                  React 19 + Vite 8 SPA
│   ├── vite.config.js         HTTPS dev server (mkcert certs), proxy to http/ws://localhost:8000
│   └── src/
│       ├── App.jsx            Routes (§16)
│       ├── pages/             Home, About, HowItWorks, Login, Verification (enrollment), Profile, CallJoin, CallRoom, GazeCalibration
│       ├── components/        GazeChallenge, LiveKitCallMedia, TrustDashboard, ParticipantMonitoringPanel, NavBar, banners
│       ├── utils/             session/authFetch, callApi, checkFreeze, verificationStatus, prompt labels, roster
│       └── styles/            theme.css, tokens.js
├── cv/extractors/             Early prototypes (blink, head_pose (empty), rPPG); NOT imported by backend
├── ml/inference/              Early baseline_builder prototype; NOT imported by backend
├── docs/                      ARCHITECTURE (stale), CONTRACTS, ws-protocol, AUDIT, DIAGNOSIS, HANDOFF, metrics/
├── certs/                     Local mkcert dev cert (gitignored; not tracked since 17496b9/0e8278d)
└── venv310/                   A Python virtualenv COMMITTED to git (4215 tracked files)
```

Sources: `git ls-files`; `README.md` "Architecture"; file headers. Tracked files: 4441 total, 226 excluding `venv310/`.

---

## 4. Architecture

### 4.1 Components and links

| From → To | Protocol / port | Purpose | Source |
|---|---|---|---|
| Browser → Vite dev server | HTTPS / WSS, port 5173 (`server.host: true`, all interfaces) | SPA + API proxy; HTTPS needed for getUserMedia | `frontend/vite.config.js` |
| Vite → FastAPI (Uvicorn) | plain HTTP `http://localhost:8000` for `/auth`, `/config`, `/profile`, `/enroll`, `/call`; plain WS `ws://localhost:8000` for `/call/monitor`, `/call/signal` | Same-machine proxy | `frontend/vite.config.js` |
| FastAPI → MongoDB | MongoDB wire protocol via PyMongo (`MONGO_URI`, db `deepshield`), 2 s ping at startup | users + provisional evidence | `backend/database/mongo.py` `initialize_user_store` |
| FastAPI → LiveKit Cloud | LiveKit server API (token signing, local) and `livekit` rtc SDK over `wss://` (`LIVEKIT_URL`) | Hidden monitor joins each room, subscribes to camera tracks | `backend/livekit_monitoring.py` `worker_token`, `RoomMonitor.start` |
| Browser → LiveKit Cloud | WebRTC + `wss://` (URL from backend token response) | Call media (camera, mic) | `backend/api/main.py` `create_livekit_room_token`; `frontend/src/components/LiveKitCallMedia.jsx` |
| FastAPI → dlib worker | local subprocess pool (`DEEPSHIELD_DLIB_SUBPROCESS=true`) | 128-D face encodings | `backend/ml_signals.py` `_encoder_pool` |
| FastAPI → GenConViT worker | in-process thread, bounded queue | Advisory deepfake signal | `backend/deepfake/worker.py` |
| Browser ↔ FastAPI `/call/monitor` | WebSocket, `?token=<call_token>` | Monitoring updates, trust dashboard, liveness challenges | `docs/ws-protocol.md` §2–4 |
| Browser ↔ FastAPI `/call/signal` | WebSocket, `?token=<call_token>` | Room-scoped JSON relay (legacy WebRTC signalling) | `docs/ws-protocol.md` §8 |

State held in process memory (lost on restart): OTPs (`api/auth.py` `otp_store`), enrollment and gaze sessions (`sessions.py` `SESSIONS`), call tokens (`api/main.py` `CALL_TOKENS`), rooms (`rooms.py` `ROOMS`), signalling groups (`api/main.py` `SIGNAL_ROOMS`). `README.md` says the backend must run as one process.

### 4.2 Mermaid component diagram

```mermaid
flowchart LR
  subgraph Client["Browser (React 19 SPA)"]
    UI["Pages: Login, Verify, Profile, CallJoin, CallRoom"]
    CAM["getUserMedia camera"]
    LKC["livekit-client"]
  end
  VITE["Vite dev server :5173 (HTTPS, proxy)"]
  subgraph Backend["FastAPI / Uvicorn :8000 (HTTP)"]
    REST["REST: /auth /config /profile /enroll /call"]
    WSM["WS /call/monitor"]
    WSS["WS /call/signal"]
    SES["sessions.py, rooms.py (in-memory)"]
    CV["cv_engine (MediaPipe Face Mesh + Hands)"]
    DLIB["dlib encoder subprocess"]
    MON["livekit_monitoring (hidden subscriber)"]
    FUS["verification_fusion"]
    GCV["GenConViT ED worker (optional)"]
  end
  DB[("MongoDB: users, provisional_verification_evidence")]
  LK["LiveKit Cloud SFU"]

  UI -->|HTTPS / WSS| VITE
  VITE -->|HTTP / WS localhost:8000| REST
  VITE --> WSM
  VITE --> WSS
  REST --> SES
  REST --> CV
  REST --> DLIB
  REST -->|PyMongo| DB
  REST -->|room token| LKC
  CAM --> LKC
  LKC -->|WebRTC| LK
  MON -->|rtc SDK wss| LK
  MON --> CV
  MON --> DLIB
  MON --> GCV
  MON --> FUS
  FUS --> WSM
  WSM -->|monitoring_update, challenge| UI
```

### 4.3 TikZ component diagram (positioning + arrows.meta only)

```latex
% \usetikzlibrary{positioning,arrows.meta}
\begin{tikzpicture}[
  node distance=1.2cm and 1.8cm,
  box/.style={draw, rounded corners, align=center, minimum width=3.2cm, minimum height=0.9cm, font=\small},
  db/.style={draw, align=center, minimum width=3.2cm, minimum height=0.9cm, font=\small},
  arr/.style={-{Latex[length=2mm]}, thick},
  lbl/.style={font=\scriptsize, midway, fill=white, inner sep=1pt}
]
  \node[box] (browser) {Browser\\React 19 SPA\\(getUserMedia, livekit-client)};
  \node[box, right=of browser] (vite) {Vite dev server\\HTTPS :5173\\(proxy)};
  \node[box, right=of vite] (api) {FastAPI / Uvicorn\\HTTP :8000\\REST + WebSockets};
  \node[box, below=of api] (mon) {LiveKit monitor\\(hidden subscriber)};
  \node[box, right=of api] (ml) {ML: MediaPipe,\\dlib subprocess,\\GenConViT (opt.)};
  \node[db, above=of api] (mongo) {MongoDB\\users, provisional\_\\verification\_evidence};
  \node[box, below=of browser] (lk) {LiveKit Cloud\\SFU};
  \node[box, below=of ml] (fus) {verification\_fusion\\(score, badge)};

  \draw[arr] (browser) -- node[lbl]{HTTPS/WSS} (vite);
  \draw[arr] (vite) -- node[lbl]{HTTP/WS} (api);
  \draw[arr] (api) -- node[lbl]{PyMongo} (mongo);
  \draw[arr] (api) -- node[lbl]{frames} (ml);
  \draw[arr] (browser) -- node[lbl]{WebRTC} (lk);
  \draw[arr] (mon) -- node[lbl]{rtc SDK wss} (lk);
  \draw[arr] (mon) -- node[lbl]{frames} (ml);
  \draw[arr] (mon) -- node[lbl]{signals} (fus);
  \draw[arr] (fus) -- node[lbl]{dashboard} (api);
  \draw[arr] (api) -- node[lbl]{starts} (mon);
\end{tikzpicture}
```

---

## 5. API reference

Auth: **none**; **JWT** = `Authorization: Bearer <jwt>` (`api/main.py` `require_auth`); **CALL** = `Authorization: Bearer <call_token>` (`require_call_token`; `/call/me` uses `require_call_token_allow_revoked`). Response fields are from the handlers and `docs/ws-protocol.md` §9.

| Method | Path | Auth | Request fields | Response fields | Purpose | file:function |
|---|---|---|---|---|---|---|
| POST | `/auth/send-otp` | none | `phone`, `name` | `ok`, `dev_otp` (only when `APP_ENV=development`) | Create OTP; 429 `otp_cooldown`, 422 `invalid_phone` | `api/main.py:auth_send_otp` → `_do_send_otp` |
| POST | `/auth/verify-otp` | none | `phone`, `otp` | `ok`, `token` (JWT) | Verify OTP, upsert user, issue JWT; 401 `invalid_otp` | `auth_verify_otp` → `_do_verify_otp` |
| GET | `/config` | none | — | `liveness_test_mode`, `action_skip_allowed` | Runtime flags for UI banner/skip | `public_config` |
| GET | `/profile` | JWT | — | `identity_verification{status, checks_passed, checks_required, call_eligible, call_checks_required, development_partial_access}`, `gaze_verification{status, required_dots}`, `behavioral_baseline{status, eligible_sessions, required_sessions}` | Profile status; 404 `profile_not_found` | `get_profile` |
| GET | `/enroll/challenge` | JWT | — | `session_id`, `prompt_count`, `countdown_seconds`, `response_window_ms`, `network_grace_ms`, `skip_allowed`, `evidence_retention_seconds` | Create enrollment session (3 hidden prompts) | `enroll_challenge` → `_do_challenge` |
| POST | `/enroll/consent` | JWT | `session_id`, `consent` (strict bool) | `ok`, `consented_at` | Record consent (version `deepshield-enrollment-v1`) | `enroll_consent` → `_do_enrollment_consent` |
| POST | `/enroll/monitor` | JWT | `session_id`, `frame` | `ok`, `face_present`, `continuity_ok`, `identity_consistent` (+ session flags) | ~1/s heartbeat: continuity + background identity sample | `enroll_monitor_frame` → `_do_enrollment_monitor_frame` |
| GET | `/enroll/provisional-evidence` | JWT | query `limit` 1..100 (default 50) | `records[]` | Own unexpired attempt metadata | `enroll_provisional_evidence` |
| GET | `/enroll/reveal` | JWT | query `session_id`, `index` | `prompt`, `instruction`, `type`, `param`, `revealed_at` (ms), `attempt`, `response_window_ms`, `network_grace_ms`, `next_attempt_number` or `error` | Late reveal of one action | `enroll_reveal` → `_do_reveal` → `sessions.reveal` |
| POST | `/enroll/skip-prompt` | JWT | `session_id`, `prompt_index` | `ok:false`, `detail:"skipped"`, `commit_blocked:true` | **Development only** (404 otherwise); session can no longer commit | `enroll_skip_prompt` → `_do_skip_prompt` |
| POST | `/enroll/verify-prompt` | JWT | `session_id`, `prompt_index`, `frames[]`, `timestamps[]`, `monotonic_timestamps[]`, `frame_ids[]`, `frame_indices[]`, `attempt_number`, `monitor_frames[]`, `monitor_timestamps[]`, `reveal_shown_at`, `reveal_received_monotonic_ms` | `ok`, `detail`, `liveness_ok`, `face_match`, `distance?`, `session?`, `attempt`, `session_dead`, `dead_reason` | Judge one action attempt + identity | `enroll_verify_prompt` → `_do_verify_prompt` → `_process_verify_prompt` |
| GET | `/enroll/gaze-challenge` | JWT | query `dot_count` (default 3, 1..pool size), `enrollment_session_id?` | `session_id`, `dot_count` | Create gaze session (enrollment-linked requires consent) | `enroll_gaze_challenge` → `_do_gaze_challenge` |
| GET | `/enroll/gaze-calibration` | JWT | — | `session_id`, `dot_count:32`, `calibration:true` | **Development only**: `APP_ENV=development` and `GAZE_VERTICAL_MODE=shadow`, else 404 `calibration_unavailable` | `enroll_gaze_calibration`, `gaze_calibration_available` |
| GET | `/enroll/gaze-reveal` | JWT | query `session_id`, `index` | `x`, `y` (−1..1), `revealed_at` (ms), `sequence`, `max_sequences`, `sequences_remaining`, or `error`, `reason`, `next_index`, `dead_reason` | Late reveal of one dot | `enroll_gaze_reveal` → `sessions.reveal_gaze` |
| POST | `/enroll/gaze-verify` | JWT | `session_id`, `index`, `frames[]`, `timestamps[]` (client ms), `target_shown_at` | `ok`, `detail`, `sequence`, `max_sequences`, `sequences_remaining`, `sequence_failed`, `next_index`, `session_dead`, `dead_reason`, `identity_pending?` | Judge one dot | `enroll_gaze_verify` → `_do_gaze_verify` |
| POST | `/call/join-verify` | JWT | `gaze_session_id`, `frames[]` (≤ 8) | `ok`, `call_token` or `detail` | Join gate; issues 1 h call token; 404 `not_enrolled` | `call_join_verify` → `_do_join_verify` |
| GET | `/call/me` | CALL (revoked allowed) | — | `name`, `phone_masked`, `member_id`, `room_id`, `state`, `score:null`, `challenge_pending`, `liveness_status`, `visual_deepfake_detection_status`, `revoked` | Restore client UI | `call_me` |
| POST | `/call/rooms` | CALL | — | `room_id` | Create room (6 chars) and join; logs `ROOM_EVENT create` | `create_call_room` |
| POST | `/call/rooms/{room_id}/join` | CALL | — | `room_id`, `members[]` | Join by code; 404 `room_not_found` | `join_call_room` |
| POST | `/call/rooms/{room_id}/leave` | CALL | — | `ok` | Idempotent leave; cancels a running check | `leave_call_room` |
| GET | `/call/rooms/{room_id}` | CALL | — | `room_id`, `members[]` | Room snapshot; 403 `not_room_member` | `get_call_room` |
| POST | `/call/rooms/{room_id}/livekit-token` | CALL | — | `server_url`, `token`, `expires_in:300` | Room-scoped LiveKit token; starts monitor; 503 `livekit_not_configured` / `server_side_media_monitor_unavailable` | `create_livekit_room_token` |
| WS | `/call/monitor?token=` | call token (query) | client: `challenge_response{frames, passed}`, `occlusion_frame{challenge_id, frame, frame_id, frame_sequence, monotonic_timestamp_ms}`, `occlusion_finish{challenge_id}`; `frame` rejected | server: `room_snapshot`, `monitoring_snapshot`, `status`, `challenge`, `occlusion_challenge`, `occlusion_progress`, `occlusion_result`, `monitoring_update`, `member_update`, `error`; close 4401/4403 | Monitoring + in-call checks | `call_monitor` |
| WS | `/call/signal?token=` | call token (query) | any JSON, optional `to` | same JSON + server-set `from`; close 4401/4403/4409 | Room-scoped relay | `call_signal` |

`/dev` routes: no backend route starts with `/dev` (grep over `backend/*.py`). The frontend route `/dev/gaze-calibration` exists only when `import.meta.env.DEV` is true (`frontend/src/App.jsx`) and calls `/enroll/gaze-calibration`. Other environment-gated behaviour: `dev_otp` in the response and `[DEV ONLY] OTP` printed to the terminal (`_do_send_otp`); `/enroll/skip-prompt` (`_action_skip_allowed`); development partial enrollment (`_development_partial_enrollment_enabled`); `challenge_response.passed` honoured only when `_debug_metrics_enabled()`. All require `APP_ENV=development`.

Error codes beyond the table: 401 `missing_token` / `invalid_token` / `token_expired` / `invalid_call_token`; 403 `session_not_owned`, `enrollment_consent_required`; 413 `too_many_frames`; 429 `frame_rate_limit_exceeded` (`_consume_http_frame_budget`) (`docs/ws-protocol.md` §9 "Error responses").

---

## 6. Data model

### 6.1 MongoDB collections (database `deepshield`, `backend/database/mongo.py`)

**`users`.** No indexes are created (`initialize_user_store` creates none; `README.md` §6 agrees). One document per canonical phone.

| Field | Type | Written by | Read by |
|---|---|---|---|
| `_id` | ObjectId | Mongo | `migrate_phone_e164.py` |
| `phone` | string, E.164 `+91XXXXXXXXXX` | `api/main.py:_upsert_user`, `_commit_enrollment_face_encoding` | all lookups (`find_one({"phone":…})`) |
| `name` | string \| null, write-once | `_upsert_user` | JWT claim, rooms |
| `member_id` | string, 12 hex chars (`secrets.token_hex(6)`) | `_upsert_user`, `ensure_member_id` (lazy backfill) | rooms, LiveKit identity, evidence `participant_id` |
| `face_encoding` | array of 128 floats (mean of step encodings) | `_commit_enrollment_face_encoding`, `_commit_development_partial_face_encoding` | `_do_join_verify`, `_process_verify_prompt` (re-enrollment), `livekit_monitoring` face re-check |
| `face_encoding_provenance` | object `{version:1, encoder:"dlib_resnet_128d", box_source:"mediapipe_face_mesh", landmark_model:"dlib_5_point_small", num_jitters:1, recorded_at: datetime}` | `_new_template_provenance` | `_template_provenance`, `scripts/calibrate_face_threshold.py` |
| `identity_verification` | object `{status: "verified"\|"incomplete", checks_passed:int, checks_required:3, verified_at: datetime\|null}` (+ `development_only` on partial) | `_commit_enrollment_face_encoding` | `_identity_verification_summary` |
| `enrollment_consent` | object `{version:"deepshield-enrollment-v1", consented_at: datetime}` | commit | `_identity_verification_summary` |
| `behavioral_profile` | object, see below | `build_behavioral_profile` via commit; `scripts/reevaluate_behavioral_baselines.py` | `behavioralBaselineLoader`, `livekit_monitoring`, `/profile` |
| `appearance_features` | object `{<check_name>: {version, vector_or_data, quality, captured_at}}`, optional | `_enrollment_appearance_features` (only if a check produced data) | `appearance.load_appearance_features` |

`behavioral_profile` (`validators/behavioralProfile.py:build_behavioral_profile`, `evaluate_behavioral_baseline`): `version` (1), `status` (`provisional`\|`established`), `created_at`, `updated_at`, `sessions_count`, `total_observations`, `features`, `quality`, `capture_resolution`, `enrollment_sessions[]` (each: `session_id`, `created_at`, `total_observations`, `features`, `quality`, `prompt_summaries[]`, `attempt_summaries[]`), and `baseline` (`version`, `status`, `established_at`, `features`, `consistency`, `eligible_session_count`, `consistent_features`, `consistent_feature_coverage`, `eligible_session_ids`, `exclusion_counts`, `establishment_reasons`, `criteria{…, scientifically_validated:false}`).

**`provisional_verification_evidence`** (`provisional_evidence.py:record_provisional_evidence`; read by `list_participant_evidence`; marked by `mark_session_verified`):

| Field | Type |
|---|---|
| `_id` | string event id |
| `participant_id` | string (= `member_id`) |
| `session_id` | string |
| `prompt_index`, `attempt_number` | int |
| `prompt_code` | string (≤ 64 chars) |
| `server_timestamp`, `expires_at` | datetime (expires = now + `PROVISIONAL_EVIDENCE_TTL_SECONDS`) |
| `verification_state` | `"provisional"` → `"verified"` on commit |
| `checks_attempted`, `checks_passed` | sanitized lists |
| `face_quality` | `{valid_frame_count, invalid_frame_count, assessment}` |
| `match_distance` | float \| null |
| `liveness_results`, `failure_reasons` | sanitized values |

Indexes: `provisional_evidence_ttl` on `expires_at` (`expireAfterSeconds=0`); `provisional_evidence_participant_time` on `(participant_id 1, server_timestamp -1)` (`mongo.py:initialize_provisional_evidence_store`). No frames, encodings, landmarks or feature vectors (`README.md` "Enrollment evidence and retention").

### 6.2 Not in MongoDB (in-memory)

| Store | Key → contents | Source |
|---|---|---|
| OTP | phone → `{otp, name, created_at, expires_at, attempts}` | `api/auth.py` `otp_store` |
| Enrollment sessions | uuid hex → prompts, attempts, continuity counters, candidate encodings, behavioural observations, consent | `sessions.py` `create_session` |
| Gaze sessions | uuid hex → `kind:"gaze"`, `dot_count`, `gaze_sequence`, `last_revealed_target[]`, `gaze_revealed_at[]`, `gaze_verified_at[]`, `gaze_results[]`, `gaze_dot_tries[]`, `gaze_awaiting_verify[]`, `gaze_step_encodings[]`, `dead_reason`, `enrollment_session_id?`, `calibration?` | `sessions.py` `create_gaze_session` |
| Call tokens | uuid hex → phone, member_id, name, statuses, room_id, created, tracker, challenge/check state, `trust_evidence{face_distance, face_threshold, face_source, join_face_mismatch, liveness_outcomes[], liveness_inconclusive}` | `api/main.py` `_do_join_verify`, `_new_trust_evidence` |
| Rooms | 6-char id → `members{member_id → name, phone, statuses, state, last_seen, check_* fields, trust_evidence}`, `last_activity` | `rooms.py` |
| Signal groups | room_id → list of `{ws, member_id}` | `api/main.py` `SIGNAL_ROOMS` |

Phone/E.164 storage: `phone_numbers.normalize_phone` accepts `9876543210`, `+919876543210`, `+91 98765 43210`, `09876543210`, `919876543210` and returns `+91` + 10 digits; Indian numbers only (`COUNTRY_CODE = "91"`). Applied in `SendOtpRequest`/`VerifyOtpRequest` validators, `_canonical_phone`, and `require_auth` (old tokens). Existing data was rewritten by `scripts/migrate_phone_e164.py` (`docs/HANDOFF-2026-12-01.md` §1).

### 6.3 ER diagram

```mermaid
erDiagram
  USERS ||--o{ PROVISIONAL_VERIFICATION_EVIDENCE : "member_id = participant_id"
  USERS ||--o| BEHAVIORAL_PROFILE : embeds
  BEHAVIORAL_PROFILE ||--|{ ENROLLMENT_SESSION_SUMMARY : "enrollment_sessions[]"
  BEHAVIORAL_PROFILE ||--o| BASELINE : baseline
  USERS ||--o| FACE_ENCODING_PROVENANCE : embeds
  USERS ||--o{ CALL_TOKEN_MEM : "phone (in-memory)"
  CALL_TOKEN_MEM }o--o| ROOM_MEM : "room_id (in-memory)"
  USERS ||--o{ GAZE_SESSION_MEM : "phone (in-memory)"
  USERS {
    string phone "E.164, +91XXXXXXXXXX"
    string name "write-once"
    string member_id "12 hex"
    float_array face_encoding "128-D"
    object identity_verification
    object enrollment_consent
    object appearance_features "optional"
  }
  FACE_ENCODING_PROVENANCE {
    int version
    string encoder
    string box_source
    string landmark_model
    int num_jitters
    datetime recorded_at
  }
  BEHAVIORAL_PROFILE {
    int version
    string status
    int sessions_count
    int total_observations
    object features
    object quality
  }
  ENROLLMENT_SESSION_SUMMARY {
    string session_id
    datetime created_at
    object features
    object quality
  }
  BASELINE {
    string status
    datetime established_at
    int eligible_session_count
    object features
    object consistency
  }
  PROVISIONAL_VERIFICATION_EVIDENCE {
    string _id
    string participant_id
    string session_id
    int prompt_index
    int attempt_number
    datetime server_timestamp
    datetime expires_at "TTL index"
    string verification_state
    float match_distance
  }
  CALL_TOKEN_MEM {
    string call_token
    string member_id
    string room_id
    object trust_evidence
  }
  ROOM_MEM {
    string room_id "6 chars"
    object members
    float last_activity
  }
  GAZE_SESSION_MEM {
    string session_id
    int dot_count
    int gaze_sequence
    string dead_reason
  }
```

---

## 7. Main workflows

### 7a. Phone OTP login and JWT issue (OTP is **simulated**)

1. Client `POST /auth/send-otp {phone, name}`. Phone is normalised to E.164 (`SendOtpRequest.validate_phone`).
2. If the previous OTP for that phone is < 30 s old, the server returns 429 `otp_cooldown` (`api/auth.py:is_otp_on_cooldown`).
3. `generate_otp` makes a 6-digit code (`secrets.randbelow(900000)+100000`), TTL 300 s, 0 attempts.
4. **No SMS provider.** In development it prints `[DEV ONLY] OTP: …` and returns `dev_otp`; in production the OTP cannot be delivered (`README.md` "Development mode vs production").
5. Client `POST /auth/verify-otp {phone, otp}`. The name is read first, then `verify_otp`: it fails if expired or attempts ≥ 3; success deletes the record (single use).
6. `_upsert_user` creates `{phone, name, member_id}` or keeps the stored name (write-once).
7. `issue_token` signs an HS256 JWT `{phone, name, iat, exp}` (default 60 min). The client stores `ds_token` and `ds_user` in localStorage (`frontend/src/pages/LoginPage.jsx`).

```mermaid
sequenceDiagram
  participant B as Browser (LoginPage)
  participant A as FastAPI
  participant O as otp_store (memory)
  participant M as MongoDB users
  B->>A: POST /auth/send-otp {phone, name}
  A->>A: normalize_phone -> +91XXXXXXXXXX
  A->>O: is_otp_on_cooldown? (30 s)
  A->>O: generate_otp (6 digits, 300 s)
  A-->>B: {ok, dev_otp (development only)}
  Note over A: no SMS sent; dev prints OTP to terminal
  B->>A: POST /auth/verify-otp {phone, otp}
  A->>O: get_otp_name, verify_otp (max 3 attempts, single use)
  A->>M: _upsert_user (name write-once, member_id)
  A-->>B: {ok, token: JWT HS256, 60 min}
```

### 7b. Enrollment

1. `GET /enroll/challenge` (JWT) creates a session with 3 prompts sampled from 31 face actions + `occlusion` (`sessions.create_session`, `random.sample(ENROLLMENT_PROMPTS, 3)`), session timeout 600 s.
2. `POST /enroll/consent` records consent. Camera processing and gaze/action verification require it (`_do_enrollment_consent`; checks in `enroll_gaze_challenge`, `_do_gaze_verify`, commit).
3. **Gaze check**: 3-dot gaze session linked to the enrollment session, 3 sequences allowed (§7c). Enrollment gaze sessions do no face check (`_gaze_step_face_check` status `not_applicable`).
4. **Heartbeats**: the client posts `/enroll/monitor` every 1000 ms (`frontend/src/pages/VerificationPage.jsx`). The server runs MediaPipe for face presence and count. Every 5 s it queues a background dlib identity sample from a still, frontal, between-steps frame (`_process_monitor_frame`, `MONITOR_IDENTITY_SAMPLE_INTERVAL_MS = 5000`).
5. **Continuity**: a heartbeat gap > 4 s (`CONTINUITY_GAP_MS`) or 5 consecutive face-less heartbeats (`CONTINUITY_MAX_CONSECUTIVE_NO_FACE`) fails only the step in progress. That step is retried with a new action. The session ends (`continuity_broken`) only when cumulative lost time exceeds `ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS` (15) (`sessions.py` comments and `_check_cumulative_continuity`).
6. **Second-face rule**: the largest face is used. A second face counts only if its box is ≥ `ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO` (0.5) of the primary's area (`_enrollment_face`). Within a step's frames, any counted second face fails the step (`multiple_faces_detected`). On heartbeats, `CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES` (2) in a row fails the step in progress, which is retried; the session never ends for this (`sessions.py`, `.env.example`).
7. **Action step**: a 3 s "Get ready" countdown (`ACTION_COUNTDOWN_SECONDS = 3`), then `GET /enroll/reveal` (late reveal; left/right resolved server-side), capture, then `POST /enroll/verify-prompt`. The server enforces the response window `ACTION_RESPONSE_WINDOW_MS` (4000) + `ACTION_NETWORK_GRACE_MS` (1500) on its own clock, and frame monotonic timestamps must fall within the window (±250 ms) (`_action_timing_error`). Liveness is judged by `cv_engine.validate_prompt`, and ≥ 80 % of counted frames must have exactly one face (`ENROLLMENT_MIN_SINGLE_FACE_FRACTION`). Retries draw a new action (`sessions._retry_action`). The code sets no per-step attempt cap within the 600 s session (§18).
8. **Identity frames**: frames are kept only if they show a single face, |yaw| ≤ 0.12, pitch within 0.10 of the step median, motion ≤ 0.03 box widths, eyes open (≥ 0.14) and mouth ≤ 0.025. Up to 3 evenly spaced frames, plus the nearest qualifying frame on each side of face-box jumps, at most 6 per step (`_identity_frame_quality`, `_enrollment_identity_positions`). With fewer than 2 such frames, the step skips its face check (`identity=insufficient_frames`) (`_finish_step_without_identity`).
9. **Face judgement**: the step distance is the largest of the medians against the stored template (re-enrollment), the session references (heartbeat samples, other steps), the step's own element-wise median centre (first enrollment), and before/after-jump continuity. Pass if < `FACE_MATCH_THRESHOLD` (0.6) (`_step_identity_distances`). Three mismatched steps in a row end the session (`ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES = 3`).
10. **Template saving**: when the last prompt passes and all 3 passed, continuity and identity are OK, and at least 2 steps have face evidence (`ENROLLMENT_MIN_FACE_EVIDENCE_STEPS = 2`), the template is the mean of the staged step encodings (each step's inlier mean). It is written with `face_encoding_provenance`, `identity_verification`, `enrollment_consent` and the new `behavioral_profile` using a compare-and-swap update (`_commit_enrollment_face_encoding`). Passing evidence records are marked `verified`.
11. **Behavioural baseline over 3 sessions**: each committed enrollment appends one `enrollment_sessions[]` entry. The baseline becomes `established` after `BEHAVIORAL_MIN_BASELINE_SESSIONS` (3) eligible sessions with enough consistent features. After that it is frozen (§8.8). The handoff notes say to do the 3 sessions on the same camera, place and light (`docs/HANDOFF-2026-12-01.md` §5).
12. In development, after 1–2 of 3 prompts pass, a partial enrollment makes the user call-eligible with `identity_verification.status = incomplete`. No behavioural profile is written (`_commit_development_partial_face_encoding`; `README.md`).

```mermaid
sequenceDiagram
  participant B as Browser (VerificationPage)
  participant A as FastAPI
  participant S as sessions (memory)
  participant W as dlib worker
  participant M as MongoDB
  B->>A: GET /enroll/challenge
  A->>S: create_session (3 random prompts, 600 s)
  B->>A: POST /enroll/consent
  B->>A: GET /enroll/gaze-challenge?enrollment_session_id
  loop 3 dots (up to 3 sequences)
    B->>A: GET /enroll/gaze-reveal
    B->>A: POST /enroll/gaze-verify (frames, timestamps, target_shown_at)
  end
  par every 1 s
    B->>A: POST /enroll/monitor (frame)
    A->>S: check_monitor_continuity
    A-->>W: identity sample (every 5 s, between steps)
  end
  loop 3 action steps
    B->>B: 3 s countdown
    B->>A: GET /enroll/reveal
    B->>A: POST /enroll/verify-prompt (frames + timing)
    A->>A: timing window, validate_prompt, single-face >= 80%
    A->>W: encode identity-quality frames (<= 6)
    A->>A: median distance < 0.6 ?
  end
  A->>M: commit face_encoding, provenance, behavioral_profile, identity_verification
  A-->>B: Enrollment complete
```

### 7c. Gaze "follow the dot" check (enrollment and join)

1. The client asks `GET /enroll/gaze-challenge` (default `dot_count=3`; join requires ≥ `GAZE_JOIN_DOT_COUNT` = 3) (`sessions.py`).
2. **Dot generation**: targets are not pre-sampled. On each reveal, `_pick_gaze_target` draws from `GAZE_TARGET_POOL`, with 6 horizontal targets (4 corners + left/right midpoints). Straight up/down are added only when `GAZE_VERTICAL_MODE` ≠ `off`, and the centre is never a target. A dot never repeats its previous target. The last dot of a sequence is never judged in the same direction as all the earlier ones, so no left-left-left (`_pick_gaze_target`, `gaze_judged_direction`).
3. **Client timing**: a 500 ms centre fixation dot, then the target for 2000 ms, capturing a frame every 90 ms (`frontend/src/components/GazeChallenge.jsx` `GAZE_FIXATION_MS`, `GAZE_DOT_VISIBLE_MS`, `GAZE_CAPTURE_INTERVAL_MS`); about 27 frames per try per the handoff. The client sends `timestamps` (Date.now) and `target_shown_at`.
4. One verify per reveal (`begin_gaze_verify`). A reveal repeated within 5 s returns the same target. A reveal left unanswered > 5 s fails the sequence (`reveal_abandoned`) (`GAZE_REVEAL_REPEAT_MS`).
5. **Timing validation** (before any CV): `gaze_timing_rejection` returns `invalid_timing`, a counted failure (§8.5).
6. **Judgement**: `cv_engine.gaze_check_detail`, with the pre-target baseline and closed-eye drop (§8.2). The reaction onset must be within 120–1000 ms (§8.3).
7. **Join only**: per step, MediaPipe face count on every frame. Any frame with ≥ 2 faces fails, and ≥ 80 % must have exactly 1 face. 3 evenly spaced frontal frames (+ jump neighbours) are dlib-encoded in the background against the template and against the other steps (`_gaze_step_face_check`, `_run_gaze_identity_job`, `store_gaze_step_encoding`).
8. **Outcomes**: pass → next dot; counted fail → sequence ends and restarts from dot 1 with new targets, or the session dies `attempts_exhausted` after the last sequence (join 2, enrollment 3); `face_the_camera` (|yaw| > 0.2) is not counted and shows the same dot again with a new target (§8.4).

```mermaid
sequenceDiagram
  participant B as Browser (GazeChallenge)
  participant A as FastAPI
  participant S as sessions.reveal_gaze
  participant W as dlib worker (join only)
  B->>A: GET /enroll/gaze-challenge?dot_count=3
  loop each dot i
    B->>A: GET /enroll/gaze-reveal?index=i
    A->>S: pick target (no repeat, no single-direction run)
    A-->>B: {x, y, revealed_at, sequence}
    B->>B: 500 ms centre dot, 2000 ms target, frame every 90 ms
    B->>A: POST /enroll/gaze-verify {frames, timestamps, target_shown_at}
    A->>A: gaze_timing_rejection (invalid_timing?)
    A->>A: gaze_check_detail (baseline, closed eyes, yaw, dx, reaction)
    A-->>W: background face check (join)
    alt pass
      A-->>B: ok, next_index i+1
    else counted fail
      A-->>B: sequence_failed, next_index 0 or session_dead
    else face_the_camera
      A-->>B: not counted, same index
    end
  end
```

### 7d. Joining a call

1. The client completes a 3-dot join gaze session (no enrollment link → `GAZE_JOIN_MAX_SEQUENCES` = 2) (`frontend/src/pages/CallJoinPage.jsx`).
2. `POST /call/join-verify {gaze_session_id, frames}` (≤ 8 frames). The server waits up to 60 s for the background gaze face checks (`GAZE_IDENTITY_WAIT_SECONDS`), then claims the session once (`claim_gaze_session_for_join`; `join_consumed`).
3. It requires a user with `face_encoding` (else 404 `not_enrolled`) and `call_eligible`. Every join frame must have exactly 1 face. 3 frontal frames are encoded; the mean must be < `JOIN_FACE_MATCH_THRESHOLD` (0.6) from the template; `_join_identity_chain_failure` re-checks steps vs template, steps vs each other, join frames vs template and join mean vs steps. A `JOIN_VERIFY` line is logged.
4. A call token is issued (uuid4 hex, TTL 3600 s) with `trust_evidence` (join distance, liveness outcomes `[1.0]`).
5. `POST /call/rooms` (create, 6 characters from `ABCDEFGHJKLMNPQRSTUVWXYZ23456789`) or `POST /call/rooms/{id}/join`. Each logs `ROOM_EVENT event=create|join|join_not_found` with `rooms_in_process`, `process_started` and `pid` (`_log_room_event`). The in-call check schedule is reset.
6. `POST /call/rooms/{id}/livekit-token` checks membership, starts the room monitor (hidden bot token, `can_publish=False`, `hidden=True`, 3600 s TTL), and returns a participant token. The token has identity = `member_id`, TTL 300 s, `can_publish_sources=["camera","microphone"]`, `can_subscribe`, and no admin, data publish or metadata rights (`create_livekit_room_token`, `LiveKitMonitoringService.worker_token`).
7. The browser connects to LiveKit and opens `/call/monitor?token=`.

```mermaid
sequenceDiagram
  participant B as Browser (CallJoinPage / CallRoomPage)
  participant A as FastAPI
  participant M as MongoDB
  participant L as LiveKit Cloud
  participant H as Hidden monitor
  B->>A: gaze-challenge / reveal / verify x3 (join session)
  B->>A: POST /call/join-verify {gaze_session_id, frames}
  A->>A: await background face checks, claim session once
  A->>M: find user (face_encoding)
  A->>A: join frames: 1 face each, mean distance < 0.6, chain check
  A-->>B: {call_token (1 h)}
  B->>A: POST /call/rooms (or /join)
  Note over A: ROOM_EVENT create/join
  B->>A: POST /call/rooms/{id}/livekit-token
  A->>H: ensure_room_started (hidden, subscribe-only)
  H->>L: join room
  A-->>B: {server_url, token (300 s), expires_in}
  B->>L: connect, publish camera + mic
  B->>A: WS /call/monitor?token=
  A-->>B: room_snapshot, monitoring_snapshot, status
```

### 7e. In-call periodic liveness checks

1. **Scheduling**: `next_challenge_at = now + CHALLENGE_INTERVAL_SECONDS × U(0.75, 1.25)` (120 s ±25 %) after a room join or the previous resolution (`_next_challenge_delay`, `_challenge_due`). No new check while one is pending.
2. **Prompt choice**: every 3rd opportunity is an occlusion prompt (6 hand/face actions, never the same one twice in a row). Otherwise a random facial prompt from `IN_CALL_FACIAL_PROMPTS` (all `sessions.PROMPTS` except `continuous_blink_5sec` and `move_closer`) (`_select_live_challenge_prompt`).
3. **Issue**: `challenge` / `occlusion_challenge` with `check_id`, `attempt`, `max_attempts:2`, `timeout_seconds` (20), `duration_seconds` (4.0, or the prompt's own duration; occlusion 8), `remaining_seconds` (`challenge_message`, `occlusion_challenge_message`). The check is mirrored to the room member and `CHECK_STARTED` is logged (`_sync_check_state`).
4. **Freeze / self-preview**: the checked client replaces its published LiveKit video track with a canvas of the last frame at 10 fps, redrawn every 100 ms. The check is answered from a clone of the raw camera, also shown as a live self-preview. The camera is restored on end, on deadline + 2 s, on tab hidden, on error and on dispose (`frontend/src/utils/checkFreeze.js`).
5. **Server hold**: while the check is active, the monitor skips that participant's frames (no behaviour, GenConViT or face re-check). It returns the held fused result and pauses staleness clocks; the 15 s window keeps running (`livekit_monitoring.py` `verification`, `track_check_pause`).
6. **Two attempts**: a failed, timed-out or insufficient first attempt immediately triggers a second attempt from a different action family (`_resolve_check_attempt` → `CHECK_RETRY`, `_select_retry_prompt`).
7. **Final outcome**: pass → liveness outcome 1.0; fail or timeout → 0.0 and the badge goes red until a later pass; `insufficient` (occlusion `insufficient_camera_quality`) → nothing recorded, but `liveness_inconclusive` makes the result unverified with a **yellow** badge. **No outcome revokes the call token.** `CHECK_ENDED outcome=…` is logged (`_resolve_check_attempt`, `badge_for`).
8. **What others see**: nothing announces the check. `room_snapshot` and `monitoring_update` carry no check fields, so others see only the held frame (`docs/ws-protocol.md` "Checks in progress"; `verification_fusion.public_dashboard` comment).

```mermaid
sequenceDiagram
  participant C as Checked browser
  participant A as /call/monitor (FastAPI)
  participant H as LiveKit monitor
  participant O as Other participants
  A->>A: challenge due (120 s +/-25%)
  A->>C: challenge {check_id, attempt 1, prompt, 20 s, 4 s}
  A->>H: rooms.start_check (CHECK_STARTED)
  C->>C: hold published video (canvas), self-preview from raw camera
  H->>H: skip frames, hold last result
  O-->>O: see frozen frame only
  C->>A: challenge_response {frames}
  A->>A: cv_engine.validate_prompt
  alt fail on attempt 1
    A->>C: challenge {attempt 2, different family}
    C->>A: challenge_response {frames}
  end
  A->>A: final: pass 1.0 / fail 0.0 / insufficient -> yellow
  A->>H: rooms.end_check (CHECK_ENDED)
  A->>C: status {liveness_status}
  C->>C: restore live camera
  H->>O: monitoring_update (recomputed badge)
```

### 7f. Fused verification score and dashboard badge

1. **Inputs** (per participant, `livekit_monitoring.py:ParticipantPipeline._fuse`):
   - `face_match = face_match_score(d, JOIN_FACE_MATCH_THRESHOLD)`: a logistic in d centred at 0.8 × threshold, width threshold / 12, rescaled to 1 at d = 0 and 0 at d ≥ threshold (0.30 → 0.97, 0.40 → 0.82, 0.51 → 0.30). d is the median of the join distance and the last `DEEPSHIELD_FACE_RECHECK_MEDIAN_SAMPLES` (3) measured in-call samples, one taken every `DEEPSHIELD_FACE_RECHECK_SECONDS` (10) from the LiveKit track (`recheck_face`), one at a time across the server; unusable frames are skipped, not scored.
   - `behavioral = 1 − risk`, only if the baseline is `established` and the assessment is ≤ 5 s old.
   - `genconvit = advisory_consistency`, or None.
   - `liveness = mean(last 3 outcomes)`.
   - `appearance`, weight 0 by default.
2. **Weights**: face_match 0.30, behavioral 0.35, genconvit 0.15, liveness 0.20, appearance 0.0, renormalised over the available signals (`verification_fusion.FUSION_WEIGHTS`).
3. **Gates in order**: identity not verified → unverified; join face mismatch → unverified; latest liveness 0 → unverified; liveness inconclusive → unverified (yellow); window < 15 s → checking; no usable baseline (ID_MISMATCH / NO_BASELINE / BASELINE_PROVISIONAL) → unverified; available weight < 0.55 → checking; else score ≥ 0.5 → verified (`fuse_verification`).
4. **Smoothing and hysteresis** (`ScoreStabilizer.apply`, commit `e0e9e1b`): an EMA with τ = 10 s on score results. The state becomes verified at ≥ 0.55 (0.5 + 0.05) and unverified at ≤ 0.45; inside the band the previous state is held, and a first verdict must clear the upper edge. Non-score results pass through and reset the state, except `insufficient_signals`, which keeps it.
5. **Badge** (`badge_for`): checking → grey; unverified with `liveness_check_inconclusive` → yellow; other unverified → red; verified → green if smoothed score ≥ 0.65, else yellow. Labels: Verified, Uncertain, High risk, Checking.
6. **Frontend override**: reasons `insufficient_signals`, `BASELINE_PROVISIONAL` and `NO_BASELINE` display as grey "Not enough data yet" although the server badge is red for the last two (`frontend/src/utils/verificationStatus.js` `NOT_ENOUGH_DATA_REASONS`, commit `fccae4b`).
7. **Publishing**: the dashboard is recomputed at most once per second per participant and sent to every room member (`TRUST_DASHBOARD_MIN_INTERVAL_SECONDS = 1.0`; `docs/ws-protocol.md`). Weights are hidden in the UI since `51927a0`. Every fused result is written to `backend/logs/verification_results.csv` (`verification_log.py`).

```mermaid
sequenceDiagram
  participant L as LiveKit track
  participant P as ParticipantPipeline
  participant F as verification_fusion
  participant R as Room members
  L->>P: video frame (analysed every 0.2 s)
  P->>P: behavioural window (7 s) -> risk
  P->>P: face re-check every 10 s -> distance
  P->>F: fuse_verification(identity, signals, window, overrides)
  F-->>P: status, reason, raw score
  P->>F: ScoreStabilizer.apply (EMA 10 s, +/-0.05 band)
  P->>F: badge_for -> green/yellow/red/grey
  P->>R: monitoring_update.trust_dashboard (<= 1/s)
```

---

## 8. Algorithms (pseudocode faithful to the code)

### 8.1 Identity frame filtering and median face distance — `api/main.py:_identity_frame_quality`, `_enrollment_identity_positions`, `_step_identity_distances`

```text
for each frame f in step:
    if no single face box: reject "no_single_face"
    yaw, pitch = head_pose_proxies(f)                 # cv_engine
    motion = max centre shift to neighbour frames / box width
    reasons = []
    if |yaw| > 0.12                       -> "turned"        # ENROLL_IDENTITY_MAX_ABS_YAW
    if |pitch - median(step pitches)| > 0.10 -> "pitched"    # ENROLL_IDENTITY_MAX_PITCH_DEVIATION
    if motion > 0.03                      -> "moving"        # ENROLL_IDENTITY_MAX_MOTION
    if eye_openness < 0.14                -> "eyes_closed"   # GAZE_CLOSED_EYE_RATIO
    if mouth_opening > 0.025              -> "mouth_open"    # ENROLL_IDENTITY_MAX_MOUTH_OPENING
    ok = reasons empty
positions = 3 evenly spaced ok frames + nearest ok frame each side of face-box jumps
            (cap IDENTITY_MAX_SAMPLES_PER_STEP = 6)
if len(positions) < 2: identity = insufficient_frames (no mismatch counted)
encodings = dlib at MediaPipe box for each position (face worker)
for each sample s:
    t = L2(stored_template, s)                if re-enrolling
    r = median(L2(ref, s) for ref in session refs)   if refs exist
    c = L2(s, elementwise_median(samples))    if neither
parts = {template: median(t), references: median(r), self: median(c),
         continuity: max median L2 across each jump's before/after samples}
step_distance = max(non-null parts)
face_match = step_distance < FACE_MATCH_THRESHOLD (0.6)
staged encoding = mean(samples whose own distance < 0.6)
```

### 8.2 Gaze direction judgement — `cv_engine.py:_eye_metrics`, `estimate_gaze`, `is_closed_eye_gaze`, `gaze_check_detail`, `_gaze_check_from_gazes`

```text
per eye: gx = ((iris_x - left_corner_x)/(right_x - left_x) - 0.5)*2      # -1..1
         gy = iris offset from corner-to-corner line / eye width          # +down
         openness = lid gap / eye width (pixel units)
gaze = mean of both eyes, clamped to [-1, 1]
closed(frame) = |gx| >= 0.999 or openness < GAZE_CLOSED_EYE_RATIO (0.14)
drop closed-eye frames
if median |yaw| over capture > GAZE_MAX_ABS_YAW (0.2):
    return fail "face_not_frontal", counted=False          # -> face_the_camera
timed capture: baseline = open-eye frames with ts < target_shown_at; target = rest
legacy: baseline = first GAZE_BASELINE_FRAMES (3)
drop outliers > 0.3 from their phase median on either axis
need >= 2 baseline frames and >= 3 target frames
baseline = per-axis median
x_required = |target_x| > 0.5 ; has_y = |target_y| > 0.5
mode off:    y not judged; target with no x part -> "unsupported_target"
mode shadow: straight up/down -> pass "shadow_vertical_only" (not judged)
mode on:     y_required = has_y; dy >= GAZE_MOVEMENT_MIN_Y (0.03) else drift <= 0.35
dx = max((gx - base_x) * sign(target_x)) ; x_ok = dx >= GAZE_MOVEMENT_MIN_X (0.04)
(no x part: x_ok = |drift_x| <= GAZE_OFF_AXIS_MAX_DRIFT 0.35)
passed = x_ok and y_ok and reaction within window (8.3)
```

### 8.3 Reaction onset and limits — `cv_engine.py:gaze_reaction_onset`, `_gaze_check_from_gazes`

```text
values  = post-target gaze on the judged axis (x if target has x part, else y)
elapsed = ms since target_shown_at for each value
disp = [(v - baseline) * sign for v in values]
peak = max(disp)
if peak <= 0 or no timing: reaction_ms = None
else onset = first i with disp[i] >= GAZE_REACTION_ONSET_FRACTION (0.5) * peak
     reaction_ms = elapsed[onset]
too_fast = reaction_ms is not None and reaction_ms < GAZE_MIN_REACTION_MS (120)
too_slow = reaction_ms is not None and reaction_ms > GAZE_MAX_REACTION_MS (1000)
startup: GAZE_MAX_REACTION_MS must be > GAZE_MIN_REACTION_MS (RuntimeError)
reason precedence: no_x_movement > no_y_movement > reaction_too_fast > reaction_too_slow
untimed capture: reaction_ms None -> never rejected for reaction
```

### 8.4 Gaze sequence/retry state machine — `sessions.py:reveal_gaze`, `begin_gaze_verify`, `record_gaze_result`, `_end_gaze_sequence_locked`, `gaze_sequence_limit`

```text
limit = None if calibration
        else GAZE_ENROLL_MAX_SEQUENCES (3) if linked to enrollment
        else GAZE_JOIN_MAX_SEQUENCES (2)
reveal(i):
    dead -> error gaze_session_dead
    earlier dots not passed -> challenge_order_required
    already passed -> same target
    awaiting verify and <= 5000 ms -> same target (repeat)
    awaiting verify and > 5000 ms  -> end_sequence("reveal_abandoned")
    else tries[i]++, awaiting=True, target=_pick_gaze_target (no repeat;
         last dot avoids the single direction of all earlier dots)
verify(i): consume the one verify for that reveal (else not_revealed)
record(i, passed, counted):
    counted False (face turned)   -> nothing recorded; dot stays open, new target next
    passed                        -> results[i]=True, store step encoding
    counted fail (miss, invalid_timing, second face, ...) -> end_sequence(reason)
end_sequence:
    if sequence >= limit: dead_reason = attempts_exhausted (EXHAUSTED)
    else sequence += 1; reset all per-dot results/timers (RESTARTED, from dot 1)
    log GAZE_SEQUENCE
join gate: all dots True, dot_count >= 3, targets in pool, reveal<=verify<=now, not consumed
```

### 8.5 Server-side timing plausibility — `api/main.py:gaze_timing_rejection`

```text
skew = GAZE_CLOCK_SKEW_MS (3000)
if target_shown_at missing                        -> missing_target_shown_at
if timestamps empty or len != frames              -> missing_frame_timestamps
if any ts[k+1] <= ts[k]                           -> non_monotonic_frame_timestamps
if not ts[0] <= target_shown_at <= ts[-1]         -> target_shown_outside_capture
if server revealed_at missing                     -> target_never_revealed
if target_shown_at < revealed_at - skew           -> target_shown_before_reveal
if ts[0] < revealed_at - skew                     -> capture_started_before_reveal
if target_shown_at or ts[-1] > now + skew         -> timestamp_in_future
if now - ts[-1] > GAZE_MAX_UPLOAD_DELAY_MS(15000)+skew -> stale_upload
if ts[-1] - ts[0] > GAZE_MAX_CAPTURE_MS (10000)   -> capture_too_long
else None
non-None -> attempt fails as "invalid_timing" (counted), GAZE_TIMING logged
```

### 8.6 In-call check state machine and freeze — `api/main.py:_challenge_due`, `_issue_live_challenge`, `_resolve_check_attempt`, `_sync_check_state`; `frontend/src/utils/checkFreeze.js:createCheckFreeze`

```text
loop on /call/monitor:
  _sync_check_state()          # mirror check to room member; CHECK_STARTED/ENDED logs
  if retry_due and check: issue attempt 2 (different prompt family)
  elif now >= next_challenge_at (120 s * U(0.75,1.25)): new check
       prompt = occlusion every 3rd opportunity, else random facial prompt
       check = {check_id, kind, attempt=1, deadline=now+20 s}
  wait for message with timeout = remaining deadline
  on response/timeout: outcome in {passed, failed, timed_out, insufficient}
resolve(outcome):
  if outcome != passed and attempt < 2: retry_due = True -> RETRY
  passed: outcomes.append(1.0)
  failed/timed_out: outcomes.append(0.0)          # badge red
  insufficient: liveness_inconclusive = True      # badge yellow
  clear check; next_challenge_at = now + delay; never revoke token
client freeze:
  begin(check_id): if camera live and tab visible:
      draw last frame to canvas; captureStream(10 fps); redraw every 100 ms
      track.replaceTrack(frozen, true); preview <- clone of raw camera
  same check_id again: keep frame, re-arm deadline
  end on: final result | deadline + 2000 ms | tab hidden | error | dispose
      replaceTrack(original) -> restartTrack() -> mute() as fallbacks
monitor: while check active, skip frames, return held fused result;
         past deadline without end -> counted as liveness failure
```

### 8.7 Deepfake scoring (GenConViT) into fusion — `deepfake/preprocessing.py:preprocess_face_crop`, `deepfake/service.py:DeepfakeInferenceService.infer`, `deepfake/worker.py:advisory_consistency`

```text
enabled only if DEEPSHIELD_GENCONVIT_ENABLED == "true"; model loaded lazily
on first room monitor; source commit and checkpoint SHA-256 verified
device auto|cpu|cuda; CPU refused under auto unless ALLOW_CPU=true
per participant, every SAMPLE_INTERVAL (3 s, 2..4):
    quality-approved single-face crop from the LiveKit frame
    enqueue (capacity 8; max 4 inferences/s globally; job max age 12 s)
infer: resize 224x224 (INTER_AREA), /255, ImageNet mean/std, NCHW
       raw_logits = (fake_logit, real_logit); non-finite -> error
observations: rolling window 5, max age 30 s
advisory_consistency:
    if model not ready or < MIN_OBSERVATIONS (3) fresh: None
    share_k = softmax(real) = e^real / (e^fake + e^real)   (stable, minus peak)
    return mean(share_k)
fusion: signal "genconvit" (shown as "deepfake"), weight 0.15; None -> excluded
never published raw; dashboard shows rounded score only
```

### 8.8 Behavioural baseline building and risk — `validators/behavioralProfile.py:_session_is_eligible`, `_feature_consistency`, `evaluate_behavioral_baseline`, `build_behavioral_profile`; `validators/behavioralRisk.py:assess_live_behaviour`

```text
BUILD (on each committed enrollment):
  append session summary (features: EAR, MAR, blink duration/interval/frequency,
                          yaw/pitch proxies, roll degrees; quality counts)
  eligible session: duration >= 1000 ms, invalid <= 25%, duplicate <= 25%,
                    valid > 0, has usable feature values, unique session_id
  if previously established: drop sessions deviating > 0.50 relative from it
  per feature with >= min sessions (3) each with >= min observations (2; freq 1):
      yaw/pitch: population std <= 0.25 ; roll: circular std <= 0.35 rad
      others: coefficient of variation <= 0.50
      consistent -> baseline feature = summary(values)
  coverage = consistent features / 5   (8 features minus 3 blink features)
  established = eligible >= 3 and coverage >= 0.60 and consistent >= 2
  once established: frozen (features kept; later sessions are history only)
RISK (live, 7 s window, frames every 0.2 s):
  gate: duration >= 1000 ms, valid >= 5, invalid/duplicate <= 25%
  EAR, MAR: |live_mean - base_mean| / max(0.25*|base_mean|, base_std), cap 1
  yaw, pitch: z = |diff| / max(0.05, base_std); dev = z / 2.5, cap 1
  roll: circular distance degrees / 15, cap 1
  blink features excluded on live path
  coverage = usable / 5 ; need >= 0.60 and >= 2 usable, else insufficient
  risk = mean(deviations); if >= 2 deviations >= 0.65: elevated, risk >= 0.65
fusion: behavioral = 1 - risk, if established and assessment <= 5 s old
```

### 8.9 Fused score formula — `verification_fusion.py:fuse_verification`, `ScoreStabilizer.apply`, `badge_for`

```text
S = {s : value_s in [0,1] and w_s > 0}              # available signals
W = sum_{s in S} w_s
gates (no score): identity!=verified | join_face_mismatch | last liveness == 0
                  | liveness_inconclusive | window < 15 s | no usable baseline
if W < 0.55: CHECKING (insufficient_signals)
score = sum_{s in S} w_s * value_s / W
  w = {face_match .30, behavioral .35, genconvit .15, liveness .20, appearance 0}
EMA:  alpha = 1 - exp(-dt / 10 s);  m = m + alpha * (score - m)
state: m >= 0.55 -> VERIFIED ; m <= 0.45 -> UNVERIFIED ; else hold (initial UNVERIFIED)
badge: CHECKING grey; UNVERIFIED red (yellow if inconclusive);
       VERIFIED green if m >= 0.65 else yellow
face_match = logistic(d; mid 0.48, width 0.05) rescaled to [1 at 0, 0 at 0.6]; d = median of recent samples; liveness = mean(last 3 outcomes)
```

### 8.10 State diagrams

Gaze sequence (`sessions.py`):

```mermaid
stateDiagram-v2
  [*] --> Revealing: create_gaze_session (sequence 1)
  Revealing --> AwaitVerify: reveal_gaze(i) new target
  AwaitVerify --> AwaitVerify: repeat reveal within 5 s
  AwaitVerify --> SequenceFailed: reveal again after 5 s (reveal_abandoned)
  AwaitVerify --> Revealing: verify pass (i+1)
  AwaitVerify --> Revealing: not counted (face_the_camera), same dot, new target
  AwaitVerify --> SequenceFailed: counted fail (miss, invalid_timing, faces)
  Revealing --> Passed: all dots passed
  SequenceFailed --> Revealing: sequence < limit, restart dot 1
  SequenceFailed --> Dead: sequence == limit (attempts_exhausted)
  Revealing --> Dead: face check fails (join)
  Passed --> Consumed: claim_gaze_session_for_join
  Dead --> [*]
  Consumed --> [*]
```

In-call check (`api/main.py`):

```mermaid
stateDiagram-v2
  [*] --> Idle: room joined, schedule 120 s +/-25%
  Idle --> Attempt1: challenge due (occlusion every 3rd)
  Attempt1 --> Passed: response passes
  Attempt1 --> Attempt2: fail / timeout / insufficient
  Attempt2 --> Passed: response passes
  Attempt2 --> Failed: fail / timeout
  Attempt2 --> Inconclusive: insufficient camera quality
  Attempt1 --> Cancelled: leave / move room
  Attempt2 --> Cancelled: leave / move room
  Passed --> Idle: outcome 1.0, reschedule
  Failed --> Idle: outcome 0.0, badge red, reschedule
  Inconclusive --> Idle: yellow until a later pass, reschedule
  Cancelled --> Idle
  note right of Attempt1: published video held, monitor holds result
```

---

## 9. Configuration

### 9.1 Environment variables (backend; frontend reads none — `README.md` §4)

| Name | Default | Allowed / validation | Effect | File |
|---|---|---|---|---|
| `APP_ENV` | `production` | development \| test \| production | Gates dev OTP, dev JWT fallback, skip, partial enrollment, debug, in-memory DB | `config.py:load_settings` |
| `JWT_SECRET` | built-in dev secret only in development | outside dev: ≥ 32 chars, ≥ 8 distinct, no placeholder markers | Signs JWTs | `config.py` |
| `JWT_ALGORITHM` | `HS256` | must be HS256 | — | `config.py` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | 60 | positive int | JWT lifetime | `config.py` |
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | none | all three together; ws:// or wss://; production requires wss:// | Token signing, monitor | `config.py` |
| `MONGO_URI` | none | — | MongoDB connection | `database/mongo.py` |
| `MONGO_ALLOW_IN_MEMORY_FALLBACK` | false | 1/true/yes/on; dev only | Non-persistent store | `database/mongo.py` |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | CSV | CORS | `api/main.py` |
| `LIVENESS_TEST_MODE` | false | dev only (startup fails otherwise) | Relaxes action thresholds; TEST MODE banner | `validators/thresholds.py`; `.env.example` |
| `DEBUG_METRICS` | on in development | — | Per-frame metric logs; honours `passed` | `api/main.py:_debug_metrics_enabled` |
| `DEEPSHIELD_VERIFICATION_DEBUG` | unset = on only in development | 1/true/yes/on | Sends `verification_debug` | `verification_fusion.py:debug_enabled` |
| `PROVISIONAL_EVIDENCE_TTL_SECONDS` | 2592000 (30 d) | ≤ 365 d | Evidence retention | `security_limits.py` |
| `ROOM_TTL_SECONDS` / `MEMBER_STALE_SECONDS` | 7200 / 30 | float | Room eviction / stale member | `rooms.py` |
| `FACE_MATCH_THRESHOLD` | 0.6 | finite > 0 | Enrollment, gaze steps, monitor samples | `sessions.py:IDENTITY_MAX_DISTANCE` |
| `JOIN_FACE_MATCH_THRESHOLD` | = `FACE_MATCH_THRESHOLD` | finite > 0 | Join, re-check, dashboard | `api/main.py` |
| `CHALLENGE_INTERVAL_SECONDS` | 120 | float (±25 % jitter) | In-call check interval | `api/main.py` |
| `CHALLENGE_TIMEOUT_SECONDS` | 20 | float | Check deadline | `api/main.py` |
| `CHALLENGE_CAPTURE_SECONDS` | 4 | > 0 | Facial capture duration default | `api/main.py` |
| `OCCLUSION_CAPTURE_SECONDS` | 8 | > 0 | Occlusion capture | `api/main.py` |
| `OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES` / `OCCLUSION_RELEASE_CONSECUTIVE_FRAMES` | 3 / 2 | ≥ 1 | Occlusion evaluator | `api/main.py` |
| `ACTION_RESPONSE_WINDOW_MS` / `ACTION_NETWORK_GRACE_MS` | 4000 / 1500 | > 0 | Enrollment response window | `sessions.py` |
| `HEAD_MOVE_FACE_LOSS_MAX_MS` | 1000 | > 0 | Excused face loss on turn/nod | `sessions.py` |
| `ENROLLMENT_OCCLUSION_REQUIRED_MS` | 3000 | > 0 | Enrollment occlusion hold | `sessions.py` |
| `ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS` | 15 | > 0 | Cumulative loss before session ends | `sessions.py` |
| `CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES` | 2 | ≥ 1 | Second-face heartbeats before step fails | `sessions.py` |
| `ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO` | 0.5 | (0, 1] | Second face counts above this area ratio | `api/main.py:_second_face_ratio_env` |
| `IDENTITY_MAX_SAMPLES_PER_STEP` | 6 | ≥ 1 | dlib samples per step | `api/main.py` |
| `IDENTITY_MAX_ABS_YAW` / `IDENTITY_MAX_ABS_PITCH` | 0.25 / 0.30 | > 0 | Frontal test (gaze/join samples) | `cv_engine.py` |
| `ENROLL_IDENTITY_MAX_ABS_YAW` | 0.12 | float | Enrollment identity frames | `api/main.py` |
| `ENROLL_IDENTITY_MAX_PITCH_DEVIATION` | 0.10 | float | vs step median pitch | `api/main.py` |
| `ENROLL_IDENTITY_MAX_MOTION` | 0.03 | float | box widths per frame | `api/main.py` |
| `ENROLL_IDENTITY_MAX_MOUTH_OPENING` | 0.025 | float | lips gap (normalised y) | `api/main.py` |
| `GAZE_VERTICAL_MODE` | off | off \| shadow (dev only) \| on | Vertical judging | `gaze_config.py` |
| `GAZE_VERTICAL_ENABLED` | — | **setting it is a startup error** | replaced | `gaze_config.py` |
| `GAZE_MOVEMENT_MIN_X` / `GAZE_MOVEMENT_MIN_Y` | 0.04 / 0.03 | > 0 | Required displacement | `cv_engine.py` |
| `GAZE_OFF_AXIS_MAX_DRIFT` | 0.35 | > 0 | Off-axis drift cap | `cv_engine.py` |
| `GAZE_TARGET_AXIS_EPS` | 0.5 | > 0 | Axis "called for" | `cv_engine.py` |
| `GAZE_BASELINE_FRAMES` | 3 | ≥ 1 | Legacy baseline | `cv_engine.py` |
| `GAZE_MIN_BASELINE_FRAMES` | 2 | ≥ 1 | Timed baseline minimum | `cv_engine.py` |
| `GAZE_OUTLIER_MAX_DEVIATION` | 0.3 | > 0 | Outlier drop | `cv_engine.py` |
| `MIN_FRAMES_FOR_GAZE_CHECK` | 3 | ≥ 1 | Target frames minimum | `cv_engine.py` |
| `GAZE_MIN_REACTION_MS` / `GAZE_MAX_REACTION_MS` | 120 / 1000 | max > min | Reaction window | `cv_engine.py` |
| `GAZE_REACTION_ONSET_FRACTION` | 0.5 | > 0 | Onset fraction of peak | `cv_engine.py` |
| `GAZE_MAX_ABS_YAW` | 0.2 | > 0 | face_the_camera | `cv_engine.py` |
| `GAZE_CLOSED_EYE_RATIO` | 0.14 | > 0 | Closed eye | `cv_engine.py` |
| `GAZE_CLOCK_SKEW_MS` / `GAZE_MAX_UPLOAD_DELAY_MS` / `GAZE_MAX_CAPTURE_MS` | 3000 / 15000 / 10000 | float | Timing check | `api/main.py` |
| `GAZE_JOIN_MAX_SEQUENCES` / `GAZE_ENROLL_MAX_SEQUENCES` | 2 / 3 | ≥ 1 | Sequences per session | `sessions.py` |
| `GAZE_JOIN_MAX_ATTEMPTS_PER_STEP` | — | **setting it is a startup error** | removed | `sessions.py` |
| `DEEPSHIELD_FUSION_WEIGHT_FACE_MATCH` / `_BEHAVIORAL` / `_GENCONVIT` / `_LIVENESS` / `_APPEARANCE` | 0.30 / 0.35 / 0.15 / 0.20 / 0.0 | 0..1 | Fusion weights | `verification_fusion.py` |
| `DEEPSHIELD_APPEARANCE_WEIGHT_<NAME>` | 0 | — | Per-check share | `appearance/scoring.py`; `docs/CONTRACTS.md` |
| `DEEPSHIELD_FUSION_MIN_AVAILABLE_WEIGHT` | 0.55 | 0..1 | Minimum evidence | `verification_fusion.py` |
| `DEEPSHIELD_BADGE_YELLOW_MIN` (old name `DEEPSHIELD_FUSION_VERIFIED_MIN_SCORE`) | 0.50 | 0..1 | Verified threshold | `verification_fusion.py` |
| `DEEPSHIELD_BADGE_GREEN_MIN` | 0.65 | ≥ yellow min | Green threshold | `verification_fusion.py` |
| `DEEPSHIELD_FUSION_HYSTERESIS_MARGIN` | 0.05 | 0..0.5, threshold ± margin within 0..1 | Hysteresis band | `verification_fusion.py` |
| `DEEPSHIELD_FUSION_SMOOTHING_SECONDS` | 10 | 0..120 (0 = off) | EMA τ | `verification_fusion.py` |
| `DEEPSHIELD_LIVENESS_HISTORY` | 3 | 1..50 | Liveness mean length | `verification_fusion.py` |
| `DEEPSHIELD_VERIFICATION_WINDOW_SECONDS` | 15 | 1..600 | Checking window | `verification_fusion.py` |
| `DEEPSHIELD_FUSION_BEHAVIORAL_MAX_AGE_SECONDS` | 5 | 0.5..60 | Behavioural freshness | `verification_fusion.py` |
| `DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS` (older name `DEEPSHIELD_FACE_RECHECK_SECONDS`) | 2.5 | ≥ 0 (0 = keep join distance) | In-call face re-check interval; identity cues re-check at once | `livekit_monitoring.py:_recheck_seconds` |
| `DEEPSHIELD_VERIFICATION_CSV` / `_CSV_PATH` / `_TRIAL_LABEL` | true / `backend/logs/verification_results.csv` / empty | — | Result CSV | `verification_log.py` |
| `DEEPSHIELD_DLIB_SUBPROCESS` | true | true/1/… | dlib in worker process | `ml_signals.py` |
| `DEEPSHIELD_GENCONVIT_ENABLED` | false | exactly `true`/`false` | Worker on/off | `deepfake/worker.py` |
| `DEEPSHIELD_GENCONVIT_SOURCE_PATH` / `_ED_CHECKPOINT_PATH` | none / `<source>/weight/genconvit_ed_inference.pth` | paths | Model files | `deepfake/config.py` |
| `DEEPSHIELD_GENCONVIT_DEVICE` / `_PRECISION` / `_ALLOW_CPU` | auto / fp32 / false | auto\|cpu\|cuda; fp32\|fp16 | Execution | `deepfake/config.py`, `worker.py` |
| `DEEPSHIELD_GENCONVIT_SAMPLE_INTERVAL_SECONDS` | 3 | 2–4 | Sampling | `deepfake/worker.py` |
| `DEEPSHIELD_GENCONVIT_QUEUE_CAPACITY` | 8 | 1–32 | Queue | `deepfake/worker.py` |
| `DEEPSHIELD_GENCONVIT_MAX_INFERENCES_PER_SECOND` | 4 | 1–8 | Rate | `deepfake/worker.py` |
| `DEEPSHIELD_GENCONVIT_OBSERVATION_WINDOW_SIZE` / `_MIN_OBSERVATIONS` | 5 / 3 | 1–16 / ≤ window | Window | `deepfake/worker.py` |
| `DEEPSHIELD_GENCONVIT_MAX_OBSERVATION_AGE_SECONDS` / `_MAX_JOB_AGE_SECONDS` | 30 / 12 | 10–120 / 1–60 | Staleness | `deepfake/worker.py` |
| `BEHAVIORAL_CLOSED_EAR_THRESHOLD` / `_OPEN_EAR_THRESHOLD` | 0.12 / 0.20 | float | Blink feature extraction | `validators/behavioralFeatures.py` |
| `BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS` | 1000 | float | Blink frequency window | `validators/behavioralFeatures.py` |
| `BEHAVIORAL_MIN_BASELINE_SESSIONS` | 3 | ≥ 2 | Sessions to establish | `validators/behavioralProfile.py` |
| `BEHAVIORAL_MIN_SESSION_OBSERVATION_MS`, `_MAX_INVALID_FRAME_RATIO`, `_MAX_DUPLICATE_FRAME_RATIO`, `_MAX_CROSS_SESSION_CV`, `_MAX_YAW_PITCH_STD`, `_MAX_ROLL_CIRCULAR_STD_RAD` | 1000, 0.25, 0.25, 0.50, 0.25, 0.35 | — | Eligibility/consistency | `validators/behavioralProfile.py` |
| `BEHAVIORAL_MIN_<FEATURE>_SESSIONS` / `_OBSERVATIONS` (EAR, MAR, BLINK_DURATION, BLINK_INTERVAL, BLINK_FREQUENCY, YAW, PITCH, ROLL) | sessions = min baseline sessions; observations 2 (frequency 1) | — | Per feature | `validators/behavioralProfile.py` |
| `BEHAVIORAL_RISK_MIN_OBSERVATION_MS`, `_MIN_VALID_FRAMES`, `_MAX_INVALID_RATIO`, `_MAX_DUPLICATE_RATIO`, `_MIN_COVERAGE`, `_ELEVATED_THRESHOLD`, `_MIN_DEVIATING_FEATURES` | 1000, 5, 0.25, 0.25, 0.60, 0.65, 2 | — | Live risk | `validators/behavioralRisk.py` |
| `BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION`, `BEHAVIORAL_YAW_PITCH_Z_THRESHOLD`, `BEHAVIORAL_YAW_PITCH_FLOOR_STD`, `BEHAVIORAL_ROLL_ANGLE_THRESHOLD_DEGREES` | 0.25, 2.5, 0.05, 15.0 | — | Live risk scaling | `validators/behavioralRisk.py` |
| `LIVE_BEHAVIORAL_WINDOW_MS` / `_MAX_FRAME_GAP_MS` / `_MAX_SEEN_ENTRIES` | 7000 / 1500 / 10000 | > 0 | Live window | `validators/liveBehavioralAccumulator.py` |
| `MAX_ENCODED_FRAME_BYTES`, `MAX_FRAME_WIDTH`, `MAX_FRAME_HEIGHT`, `MAX_FRAME_PIXELS` | 2000000, 1920, 1080, 2073600 | ≥ 1 | Frame limits | `security_limits.py` |
| `MAX_HTTP_BODY_BYTES`, `MAX_WS_MESSAGE_BYTES` | 10000000, 4000000 | ≥ 1 | Body/message limits | `security_limits.py` |
| `MAX_FRAMES_PER_REQUEST`, `MAX_FRAMES_PER_TOKEN_PER_MINUTE`, `MAX_MESSAGES_PER_TOKEN_PER_MINUTE` | 120, 600, 1200 | ≥ 1 | Rate limits | `security_limits.py` |
| `MAX_CONCURRENT_FRAME_WORK`, `MAX_CONCURRENT_HEARTBEATS` | 4, 2 | ≥ 1 | Concurrency | `security_limits.py` |
| `BASE_URL`, `WS_URL` | `http://127.0.0.1:8000`, — | — | Smoke test only | `scripts/smoke_test.py` |

### 9.2 Hard-coded tunable constants (not env)

| Constant | Value | File |
|---|---|---|
| `OTP_TTL_SECONDS`, `OTP_COOLDOWN_SECONDS`, `OTP_MAX_ATTEMPTS` | 300, 30, 3 | `api/auth.py` |
| `CALL_TOKEN_TTL_SECONDS`, `LIVEKIT_TOKEN_TTL_SECONDS`, `JOIN_VERIFY_MAX_FRAMES` | 3600, 300, 8 | `api/main.py` |
| `CHECK_MAX_ATTEMPTS` | 2 | `api/main.py` |
| `DEFAULT_PROMPT_COUNT` | 3 | `api/main.py` |
| `SESSION_TIMEOUT_SECONDS` | 600 | `sessions.py` |
| `ACTION_COUNTDOWN_SECONDS`, `ACTION_CAPTURE_TOLERANCE_MS`, `ACTION_SUBMISSION_GAP_CAP_MS` | 3, 250, 10000 | `sessions.py` |
| `CONTINUITY_GAP_MS`, `CONTINUITY_MAX_CONSECUTIVE_NO_FACE` | 4000, 5 | `sessions.py` |
| `ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES`, `ENROLLMENT_MIN_FACE_EVIDENCE_STEPS` | 3, 2 | `sessions.py` |
| `ENROLL_IDENTITY_MIN_FRAMES`, `ENROLLMENT_IDENTITY_SAMPLE_FRAMES`, `ENROLLMENT_MIN_SINGLE_FACE_FRACTION` | 2, 3, 0.8 | `api/main.py` |
| `MONITOR_IDENTITY_SAMPLE_INTERVAL_MS` | 5000 | `api/main.py` |
| `GAZE_ENROLL_DOT_COUNT`, `GAZE_JOIN_DOT_COUNT`, `GAZE_REVEAL_REPEAT_MS` | 3, 3, 5000 | `sessions.py` |
| `GAZE_CALIBRATION_DOTS_PER_DIRECTION` | 8 (× 4 = 32) | `sessions.py` |
| `GAZE_IDENTITY_SAMPLE_FRAMES`, `JOIN_IDENTITY_SAMPLE_FRAMES`, `GAZE_MIN_SINGLE_FACE_FRACTION`, `GAZE_IDENTITY_WAIT_SECONDS` | 3, 3, 0.8, 60 | `api/main.py` |
| `GAZE_CLOSED_EYE_SENTINEL`, `DEFAULT_FRAME_ASPECT` | 0.999, 4/3 | `cv_engine.py` |
| `FACE_JUMP_MAX_CENTRE_SHIFT`, `FACE_JUMP_MAX_AREA_CHANGE` | 0.25, 0.40 | `cv_engine.py` |
| `MAX_MONITORED_PARTICIPANTS_PER_ROOM`, `ANALYSIS_INTERVAL_SECONDS`, `TRACK_FRAME_TIMEOUT_SECONDS`, `MAX_ANALYSIS_WIDTH` | 8, 0.2, 5.0, 640 | `livekit_monitoring.py` |
| `DEVIATION_STALE_AFTER_SECONDS`, `TRUST_DASHBOARD_MIN_INTERVAL_SECONDS` | 3.0, 1.0 | `livekit_monitoring.py` |
| `APPEARANCE_SAMPLE_SECONDS`, `APPEARANCE_LIVE_FRAMES` | 2.0, 5 | `livekit_monitoring.py` |
| `HIGH_THRESHOLD`, `LOW_THRESHOLD` (escalation, unused live) | 0.85, 0.60 | `escalation.py` |
| GenConViT input | 224×224, ImageNet mean/std | `deepfake/preprocessing.py` |
| Frontend gaze timing: `GAZE_FIXATION_MS`, `GAZE_DOT_VISIBLE_MS`, `GAZE_CAPTURE_INTERVAL_MS` | 500, 2000, 90 | `frontend/src/components/GazeChallenge.jsx` |
| Enrollment heartbeat interval | 1000 ms | `frontend/src/pages/VerificationPage.jsx` (`setInterval`) |
| `GAZE_DOT_COUNT`, `MAX_ACTION_FRAMES_PER_REQUEST`, `CAPTURE_MARGIN_MS` | 3, 96, 150 | `frontend/src/pages/VerificationPage.jsx` |
| `CHALLENGE_FPS_MS`, `FRAME_WIDTH`, `DEFAULT_CHALLENGE_TIMEOUT`, `RECONNECT_DELAYS_MS` | 100 (~10 fps), 320, 20 s, [1000, 2000, 4000] | `frontend/src/pages/CallRoomPage.jsx` |
| `FREEZE_FPS`, `FREEZE_REDRAW_MS`, `FREEZE_DEADLINE_GRACE_MS`, fallback deadline | 10, 100, 2000, 20000 ms | `frontend/src/utils/checkFreeze.js` |
| `SCORE_GREEN_MIN`, `SCORE_YELLOW_MIN` (UI score bars) | 0.65, 0.5 | `frontend/src/utils/verificationStatus.js` |

Capture durations per prompt (`docs/ws-protocol.md` §7, from `validators/thresholds.py` `THRESHOLDS[...]["duration"]`): `smile_hold_2sec` 2.0 s, `blink_hold_3sec` 3.0 s, `move_closer` 5.0 s, `continuous_blink_5sec` 5.0 s, `slow_smile` 4.0 s, others 4.0 s.

---

## 10. Logging and observability

Loggers: `deepshield.gaze`, `deepshield.enrollment`, `deepshield.liveness_action`, and `deepshield.rooms` (all stderr, `sessions.stderr_logger`); plus `deepshield` / module loggers. Session ids are truncated to 8 characters (`gaze_session_tag`).

| Line type | Fields | Source |
|---|---|---|
| `GAZE_REVEAL` | `session, index, sequence, dot_try, target, judged_direction, calibration`; variants `result=REPEATED`, `result=REFUSED error=gaze_session_dead\|gaze_sequence_failed reason=reveal_abandoned next=` | `sessions.py:reveal_gaze` |
| `GAZE_ATTEMPT` | `session, index, sequence, dot_try, result, detail, target, gaze_passed, gaze_reason, dx, dy, dy_signed, dy_peak_up, dy_peak_down, x_required, y_required, reaction_ms, reaction_axis, min_reaction_ms, max_reaction_ms, frames, baseline_frame_count, target_frame_count, single_face_frames, sampled, face_jumps, identity, test_mode, x_min, y_min, off_axis_max, axis_eps, baseline_frames, min_frames, closed_eye_frames, eye_openness_min/median/max, closed_eye_ratio, outlier_frames, baseline, baseline_source, vertical_mode, median_abs_yaw, counted, sequence_result (CONTINUES\|FAILED_RESTARTED\|FAILED_EXHAUSTED), next_sequence, calibration, dead_reason` | `api/main.py:_log_gaze_attempt` |
| `GAZE_SEQUENCE` | `session, sequence=N/M, result=FAILED, reason, next (RESTARTED\|EXHAUSTED\|DEAD), dead_reason` | `sessions.py:_end_gaze_sequence_locked` |
| `GAZE_TIMING` | `session, index, attempt, result (OK\|REJECTED), reason, frames, shown_after_reveal_ms, capture_start_after_reveal_ms, upload_lag_ms, capture_ms, skew_ms, calibration` | `api/main.py:_log_gaze_timing` |
| `GAZE_IDENTITY` | `session, index, sequence, attempt_passed, status, sampled, face_jumps, max_enrolled_distance, max_step_distance, threshold, template_encoder/verified_at/provenance, duration_ms, dead_reason` | `api/main.py:_run_gaze_identity_job` |
| `GAZE_CALIBRATION_START` | `session, dots, up, down, left, right, vertical_mode, calibration=true` | `api/main.py:enroll_gaze_calibration` |
| `JOIN_VERIFY` | `session, result, detail, join_distance, max_enrolled_distance, threshold, template_encoder, template_verified_at, template_provenance, test_mode` | `api/main.py:_log_join_verify` |
| `ACTION_REVEAL` | `session, index, attempt, action, window_ms`; or `result=REFUSED` | `sessions.py:reveal` |
| `ACTION_ATTEMPT` | `session, index, attempt, action, result, detail, elapsed_ms, window_ms, frames, dead_reason`; or `detail=abandoned_unanswered_reveal` | `api/main.py:_log_action_attempt`; `sessions.py:reveal` |
| `ACTION_SKIP` | `session, index, action, result=FAIL, commit_blocked` | `api/main.py:_do_skip_prompt` |
| `ENROLL_MONITOR` | `session, gap_ms, faces, second_face_ratio, face_present, no_face_streak, continuity_lost_ms, lock_wait_ms, processing_ms, identity_sample, continuity_ok, continuity_reason, dead_reason`; skip variant `skipped=…, counted_as=arrival_only` | `api/main.py:_do_enrollment_monitor_frame`, `_log_monitor_skip` |
| `ENROLL_MONITOR_SAMPLE` | `session, status` (`face_mismatch` adds `distance, threshold, stored=False`) | `api/main.py:_monitor_identity_sample` |
| `ENROLL_FACE_SAMPLES` | `session, index, attempt, frames, single_face_frames, frontal_frames, qualifying_frames, rejected (turned/pitched/moving/eyes_closed/mouth_open counts), excused_face_loss, ignored_second_faces, max_second_face_ratio, sampled, face_jumps, max_samples, dlib_ms, status` | `api/main.py:_process_verify_prompt` |
| `ENROLL_FACE_MATCH` | `session, index, attempt, source, result (match\|mismatch\|skipped), distance, threshold, consecutive_mismatches, session_ended` + `identity=checked qualifying_frames, rejected, template_median, reference_median, self_median, continuity_median, samples, worst_sample` | `sessions.py:record_step_face_match`; `api/main.py:_identity_log_detail` |
| `ENROLL_MULTIPLE_FACES` | `session, index, attempt, frames_with_second_face, max_second_face_ratio, min_ratio` | `api/main.py:_process_verify_prompt` |
| `ENROLL_STEP_CONTINUITY` | `session, index, attempt, reason, frames_result, result=FAIL, retry=new_action` | `api/main.py:_continuity_lost_result` |
| `ENROLL_CONTINUITY_STEP_FAIL` | `session, reason, failed_steps, cumulative_lost_ms, max_ms` | `sessions.py:_break_step_continuity` |
| `ROOM_EVENT` | `event (create\|join\|join_not_found), room (sanitised), member, rooms_in_process, process_started, pid` | `api/main.py:_log_room_event` |
| `CHECK_STARTED` / `CHECK_ENDED` | `room, member, check, kind, attempt` / `room, member, check, kind, outcome (passed\|failed\|insufficient\|timed_out\|cancelled)` | `api/main.py:_sync_check_state` |
| `FACE_RECHECK` | `room, participant, status (measured, not_frontal, no_box, occluded, …), distance, threshold, face_match_score, frame, face_box, yaw, pitch, hand_overlap, trigger (interval, face_jump, reappeared, face_count, geometry)` | `livekit_monitoring.py:ParticipantPipeline.recheck_face` |
| `TRACK_RESOLUTION` | `room, participant, track, width, height, previous` | `livekit_monitoring.py:_consume_track` |
| `TRACK_LAYER_REQUEST` | `room, participant, track, delivered, best, requested, sent` (HIGH layer asked again after a drop) | `livekit_monitoring.py:ParticipantPipeline.note_delivered_size` |
| `GENCONVIT_FALLBACK` | `room, participant, state (on/off), stage (1 = 64 px, 2 = 32 px floor), waited_s, reason, frame, face, sharpness, min_face_px, upscale_to` | `livekit_monitoring.py:ParticipantPipeline.genconvit_judge` |
| `OCCLUSION_ATTEMPT` | `member, check, attempt, prompt, result, reason, timed_out, elapsed_ms, frames, valid, invalid, face_visible, hand_frames, covered, covered_face_lost, max_run, required, release, threshold, initial_clear, busy_frames, codes, overlaps` | `api/main.py:_log_occlusion_attempt` |
| "Verification result" (warning) | `room, participant, status, previous, reason, raw_score, smoothed_score, available_weight, signals` on status change | `livekit_monitoring.py:_fuse` |
| Enrollment request/stage lines | `id (X-Request-ID), method, path, status, duration_ms`; `stage, duration_ms, reason` | `api/main.py:log_enrollment_request_lifecycle`, `_enrollment_stage` |
| `GAZE index=… / GAZE[i] frame=…` debug lines | per-frame gaze, lid gap, openness, yaw/pitch (only with `DEBUG_METRICS`) | `api/main.py:_do_gaze_verify`, `_log_gaze_debug_metrics` |
| Verification CSV | `timestamp_utc, trial_label, room_id, member_id, status, badge, reason, fused_score, smoothed_score, verified_min_score, available_weight, window_elapsed_s, identity_status, baseline_status`, and `<signal>_value/_weight/_contribution` for appearance, behavioral, face_match, genconvit, liveness | `verification_log.py:FIELDS` |

Log filters: Windows `ConnectionResetError [WinError 10054]` tracebacks dropped; successful `/enroll/monitor` access lines dropped (`log_hygiene.py`). Metrics/APM dashboards: NOT FOUND.

---

## 11. Testing

All runs on 2026-12-02, this machine (Windows 11), branch `updatebranch` at `51927a0`.

### 11.1 Backend (pytest)

Command (from `backend/`): `..\.venv\Scripts\python.exe -m pytest tests/ -q -p no:cacheprovider -rs`. The committed `venv310` could not run, because its base interpreter `C:\Program Files\Python310` does not exist on this machine. The root `.venv` (Python 3.10.11) was used instead.

**Result: 1016 passed, 0 failed, 1 skipped, 7 warnings in 76.25 s** (wall clock 1 min 20.5 s). Collected: 1017.
- Skipped: `tests/test_cv_engine.py:121`, which needs a real face photo at `tests/fixtures/face.jpg` (not bundled).
- Warnings: FastAPI `on_event` deprecation (`api/main.py:164,169,174`) and others.

Tests per file, grouped by area:

| Area | Files (tests) | Total |
|---|---|---|
| Auth, account, config | test_otp (10), test_auth_jwt (9), test_config (21), test_phone_numbers (20), test_member_ids (5), test_name_locked (4), test_user_name_persistence (4), test_session_ownership (2), test_mongo (7) | 82 |
| Enrollment and action prompts | test_action_prompt_rules (22), test_enrollment_aspect (12), test_enrollment_commit (25), test_enrollment_continuity (12), test_enrollment_face_sampling (30), test_enrollment_monitor (7), test_occlusion_challenges (25), test_prompt_label_consistency (2), test_liveness_test_mode (4), test_provisional_evidence (5), test_sessions (41) | 185 |
| Face identity | test_face_encoding (23), test_face_location_encoding (16), test_face_template_provenance (7), test_face_threshold_config (2), test_face_trackers (3), test_calibrate_face_threshold (12), test_join_face_verification (28) | 91 |
| Gaze | test_gaze (53), test_gaze_step5 (50), test_gaze_calibration (7), test_gaze_join_identity (42), test_join_verify_gaze_gate (14), test_gaze_dx_distribution (6), test_analyze_gaze_vertical (7) | 179 |
| Behavioural | test_behavioral_baseline_loader (35), test_behavioral_features (15), test_behavioral_profile (19), test_behavioral_risk (22), test_live_behavioral_accumulator (17), test_deviation_reasons (18), test_reevaluate_baselines (3) | 129 |
| Deepfake (GenConViT) | test_deepfake_inference (14), test_deepfake_worker (17), test_monitoring_snapshot_deepfake (4) | 35 |
| Fusion, dashboard, appearance | test_verification_fusion (63), test_trust_dashboard (66), test_verification_log (6), test_escalation (5), test_appearance (13) | 153 |
| Calls, rooms, WebSockets, in-call checks | test_call_me_and_leave (8), test_challenge_response_trust (5), test_challenge_timing (7), test_check_in_progress (22), test_livekit_monitoring (17), test_livekit_tokens (7), test_monitor_reconnect (2), test_monitor_ws (4), test_red_revocation (5), test_room_routes (6), test_rooms (11), test_signal_relay (9), test_ws_protocol_doc (14) | 117 |
| Security, infra, CV engine | test_frame_security (17), test_security_event (10), test_log_hygiene (4), test_cv_engine (15, 1 skipped) | 46 |
| **Total** | 66 test files (+ `conftest.py`, `test_support.py` helpers with 0 tests) | **1017** |

`tests/conftest.py` forces development mode, the in-memory store and in-process dlib stubs, so no MongoDB, LiveKit or camera is needed (`README.md` "Running tests").

### 11.2 Frontend (Vitest)

Command (from `frontend/`): `npx vitest run --maxWorkers=4 --reporter=verbose`. **Result: 16 files passed, 83 tests passed, 0 failed, 42.27 s.**

| File | Tests |
|---|---|
| src/components/GazeChallenge.test.jsx | 8 |
| src/components/LiveKitCallMedia.test.jsx | 5 |
| src/components/ParticipantMonitoringPanel.test.jsx | 8 |
| src/components/SessionExpiryRedirect.test.jsx | 2 |
| src/components/TestModeBanner.test.jsx | 3 |
| src/components/TrustDashboard.test.jsx | 9 |
| src/pages/CallRoomPage.checks.test.jsx | 6 |
| src/pages/CallRoomPage.test.jsx | 4 |
| src/pages/ProfilePage.test.jsx | 2 |
| src/pages/VerificationPage.session.test.jsx | 4 |
| src/pages/VerificationPage.test.jsx | 2 |
| src/utils/checkFreeze.test.js | 13 |
| src/utils/enrollmentCapture.test.js | 3 |
| src/utils/memberRoster.test.js | 2 |
| src/utils/promptLabels.test.js | 2 |
| src/utils/verificationStatus.test.js | 10 |

### 11.3 Coverage

NOT FOUND. `coverage` and `pytest-cov` are not installed in `.venv` (`ModuleNotFoundError`), and no `@vitest/coverage-*` package is in `frontend/node_modules/@vitest` (only `mocker`, `spy`). No coverage was measured.

### 11.4 Representative test cases (all from the 2026-12-02 runs above)

| ID | Feature | Test (file::name) | Input / condition | Expected | Actual |
|---|---|---|---|---|---|
| T01 | OTP expiry | backend/tests/test_otp.py::test_expired_otp_fails | OTP verified after its 300 s TTL | rejected | PASS |
| T02 | OTP attempt limit | backend/tests/test_otp.py::test_fourth_attempt_fails_even_with_correct_otp | 3 wrong codes, then the correct one | 4th attempt fails | PASS |
| T03 | OTP cooldown | backend/tests/test_otp.py::test_send_otp_cooldown_returns_429 | second send-otp within 30 s | HTTP 429 | PASS |
| T04 | E.164 phone | backend/tests/test_phone_numbers.py::test_every_form_normalises_to_e164 | 10-digit, +91, 0-prefixed, spaced forms | all → `+91XXXXXXXXXX` | PASS |
| T05 | Secure defaults | backend/tests/test_config.py::test_missing_environment_defaults_to_secure_production_and_requires_secret | no APP_ENV, no JWT_SECRET | production; startup error | PASS |
| T06 | LiveKit grants | backend/tests/test_livekit_tokens.py::test_token_uses_server_member_identity_and_restrictive_room_grants | member requests room token | identity = member_id, camera/mic only, no admin | PASS |
| T07 | Second-face rule | backend/tests/test_enrollment_face_sampling.py::test_enrollment_counts_a_second_face_only_from_half_the_primary_area[0.49-1] | second face at 0.49 of primary area | counted as 1 face | PASS |
| T08 | Identity frames | backend/tests/test_enrollment_face_sampling.py::test_an_extreme_yaw_frame_is_never_sampled_for_identity | step with a strongly turned frame | frame not encoded | PASS |
| T09 | Join gaze retries | backend/tests/test_gaze.py::test_join_gaze_allows_two_sequences_then_dies | 2 failed join sequences | session dead (`attempts_exhausted`) | PASS |
| T10 | Enrollment gaze retries | backend/tests/test_gaze.py::test_enrollment_gaze_allows_three_sequences_then_dies | 3 failed enrollment sequences | session dead | PASS |
| T11 | Uncounted try | backend/tests/test_gaze.py::test_an_uncounted_attempt_keeps_the_sequence_and_rerolls_the_same_dot | counted=False attempt | same sequence, same dot, new target | PASS |
| T12 | No single direction | backend/tests/test_gaze.py::test_no_full_sequence_is_judged_in_one_direction | many generated sequences | never all one judged direction | PASS |
| T13 | Min reaction | backend/tests/test_gaze_step5.py::test_a_movement_sooner_than_the_minimum_reaction_fails | onset < 120 ms | `reaction_too_fast` | PASS |
| T14 | Max reaction | backend/tests/test_gaze_step5.py::test_a_movement_later_than_the_maximum_reaction_fails | onset > 1000 ms | `reaction_too_slow` | PASS |
| T15 | Timing check | backend/tests/test_gaze_step5.py::test_an_upload_long_after_its_capture_is_stale | upload long after last frame | `invalid_timing` (stale_upload), logged | PASS |
| T16 | Face the camera | backend/tests/test_gaze_step5.py::test_a_turned_face_is_not_a_counted_attempt | median \|yaw\| > 0.2 | not counted | PASS |
| T17 | Join face match | backend/tests/test_join_face_verification.py::test_join_rejects_mismatching_embedding_without_issuing_token | join embedding ≥ threshold from template | `face_mismatch`, no token | PASS |
| T18 | Inconclusive check | backend/tests/test_check_in_progress.py::test_an_insufficient_last_attempt_ends_the_hold_and_shows_unverified_yellow | last attempt insufficient | hold ends; unverified, yellow | PASS |
| T19 | Hysteresis | backend/tests/test_verification_fusion.py::test_oscillation_around_the_threshold_does_not_flip_the_state | raw scores hover 0.46–0.55 after settling at 0.7 | status stays verified | PASS |
| T20 | Freeze safety | frontend/src/utils/checkFreeze.test.js::createCheckFreeze > never stays frozen past the check's deadline | check deadline passes without end | live camera restored | PASS |

---

## 12. Scripts and tooling (`backend/scripts/`; no top-level `scripts/` directory exists)

| Script | What it does (docstring) |
|---|---|
| `analyze_gaze_vertical.py` | Reads `GAZE_ATTEMPT` lines and reports whether the corner-based vertical measure (`dy_signed`, `dy_peak_up/down`) is reliable enough to set `GAZE_VERTICAL_MODE=on`; `--calibration-only` for the 32-dot run |
| `calibrate_face_threshold.py` | Read-only FAR/FRR report for the face threshold. Genuine samples come from `verification_results.csv` and `JOIN_VERIFY`/`GAZE_IDENTITY` log distances; impostor pairs are template vs template. Writes `docs/metrics/face_threshold_calibration.{md,json,png}` |
| `migrate_phone_e164.py` | One-off: rewrites `users.phone` to E.164. Dry run by default; `--apply` backs up first and uses compare-and-swap; `--keep MEMBER_ID` resolves collisions |
| `reevaluate_behavioral_baselines.py` | One-off: re-evaluates provisional baselines under the current rule; dry run by default; CAS writes |
| `gaze_dx_distribution.py` | Summarises gaze dx/dy pass/fail distributions from a server log |
| `bench_join_latency.py` | In-process benchmark of 3-dot gaze + join-verify with real dlib, stubbed MediaPipe/decision |
| `bench_enroll_step_latency.py` | In-process benchmark of one enrollment action step with real dlib |
| `genconvit_smoke_test.py` | Loads GenConViT ED as the backend does; reports device, load time, median/p95 latency, raw logits, GPU memory |
| `smoke_test.py` | Manual happy-path test against a live server (send-otp → … → `/call/monitor`); its docstring still describes a 2-dot gaze session |

Calibration outputs recorded in `docs/metrics/face_threshold_calibration.md` (generated 2026-12-01T11:31:26Z, report only):
- **Verdict: "too small to trust".** 12 genuine samples (10 `GAZE_IDENTITY`, 2 `JOIN_VERIFY`) from 2 templates; 3 impostor pairs from 3 users; 12 impostor pairs excluded (legacy/unknown templates).
- FAR/FRR at thresholds 0.40–0.70: FRR 0 % throughout. FAR 0 % at ≤ 0.50, 33.3 % at 0.55 (95 % upper bound 74.6 %), 100 % at ≥ 0.60.
- Highest zero-false-accept threshold: 0.5113. EER ≈ 0 % at 0.376.
- The threshold stays 0.6 (`docs/HANDOFF-2026-12-01.md` §6).

Other recorded numbers:
- Face distance for the same person rose from 0.15 to 0.48 when the face was small in frame (`docs/HANDOFF-2026-12-01.md` §6).
- Hysteresis defaults replayed against a real two-laptop call: "0 flips, against ~25 per participant with neither" (`verification_fusion.py`, comment above `FUSION_HYSTERESIS_MARGIN`).
- Live gaze ranges (left/right dx ~0.11–0.14; up dy ~0.02–0.05) come from code comments in `cv_engine.py`. The underlying data: NOT FOUND.

Latency benchmark results: NOT FOUND (scripts exist, no stored outputs). CI: `.github/workflows/ci.yml` (see §3).

---

## 13. Security and privacy

- **Auth flow**: phone + simulated OTP (6 digits, 300 s, 3 attempts, single use, 30 s cooldown, in memory) → HS256 JWT `{phone, name, iat, exp}`, default 60 min (`api/auth.py`, `auth_jwt.py`).
- **JWT storage**: the JWT is stored in browser localStorage (`ds_token`). The call token is in sessionStorage (one tab) (`frontend/src/utils/callApi.js`).
- **401 handling**: a 401 clears the session and redirects to `/login` (`frontend/src/utils/session.js`, commit `5e5f784`).
- **JWT handling**: production refuses to start with a missing, weak, placeholder or dev JWT secret (`config.py:load_settings`). Only HS256 is accepted. Tokens issued before phone normalisation are canonicalised in `require_auth`.
- **Call tokens**: random uuid4, in memory, TTL 3600 s. Bound to one member; sessions are owner-checked (`assert_owner` → 403 `session_not_owned`).
- **LiveKit**: the API secret never leaves the backend. Participant tokens are room-scoped: 300 s, camera/mic publish, no data publish, no admin. The monitor bot is hidden and subscribe-only (`create_livekit_room_token`, `worker_token`).
- **HTTPS / mkcert**:
  - The Vite dev server must serve HTTPS (getUserMedia needs a secure origin). It refuses to start without `certs/deepshield.pem` and `certs/deepshield-key.pem`, which each machine generates with mkcert (`frontend/vite.config.js:devCertificate`; `README.md` §4).
  - Uvicorn serves plain HTTP on loopback, and the Vite proxy speaks HTTP/WS to it. TLS for deployment must terminate in front of Uvicorn (`README.md` "Deployment").
  - An untracked `mkcert.exe` sits in the repo root (git status).
- **Removed dev certificate**: the dev TLS private key and certificate were committed (first in `4fe5dfa`, 2026-11-29) and untracked in `17496b9` and `0e8278d` (2026-12-01). They remain in git history; "treat it as public" (`docs/HANDOFF-2026-12-01.md` §1; `README.md` §4).
- **Biometric data stored** (MongoDB `users`): `face_encoding` (128 floats), `face_encoding_provenance`, `behavioral_profile` (aggregate landmark feature summaries per session), `appearance_features` (optional; none produced by default), `identity_verification`, `enrollment_consent`. No frames or landmarks are stored. `provisional_verification_evidence` holds attempt metadata and an optional match distance only.
- **Retention**:
  - Provisional evidence: TTL index on `expires_at` (default 30 days, max 365) plus explicit cleanup on read and write (`README.md` "Enrollment evidence and retention").
  - User biometric fields: no retention period or deletion endpoint (NOT FOUND).
  - In-memory state is lost on restart.
  - Handoff §7 notes migration backups outside git that contain face encodings, "Delete them once testing is finished".
- **Consent**: an explicit consent record (`deepshield-enrollment-v1`) is required before enrollment camera processing and before commit (`_do_enrollment_consent`, `_commit_enrollment_face_encoding`).
- **Rate and size limits**:
  - HTTP body ≤ 10 MB (`RequestBodyLimitMiddleware`); WS message ≤ 4 MB; frame ≤ 2 MB and ≤ 1920×1080; ≤ 120 frames per request.
  - ≤ 600 frames and ≤ 1200 messages per token per minute (sliding window; 429 `frame_rate_limit_exceeded`); ≤ 4 concurrent frame jobs, ≤ 2 heartbeats (`security_limits.py`).
  - OTP cooldown 30 s. JPEG/PNG only, with dimensions checked before decoding (`_encoded_image_dimensions`, `_decode_frame`).
- **Replay defences**: late reveal and one verify per reveal; server-clock response windows; gaze timing plausibility; random gaze targets per reveal; one-shot join gaze session; unique occlusion frame ids, hashes and increasing sequences; client `passed` ignored outside debug (`README.md` "Replay and injection defenses"; code above).
- **Privacy on the wire**: the dashboard sends only rounded scores, badge and reason, never distances, encodings, landmarks, logits or phone numbers. `phone_masked` = `******` + last 4 (`verification_fusion.public_dashboard`, `rooms.mask_phone`).
- **Log hygiene**: room ids are sanitised in `ROOM_EVENT`. Logs hold room and member ids, and `backend/logs/` is gitignored (`README.md`).
- **Known weaknesses mentioned in docs**:
  - OTP not delivered (no SMS), so production login cannot work.
  - One person with two phone numbers can enroll twice.
  - The gaze try limit resets with a new gaze session; there is no per-user cap.
  - The old dev key is still in history.
  - `APP_ENV` unset means production, so a deployment must never use development.
  - CORS `allow_credentials=True` with an env allow-list.
  - The backend binds HTTP only.
  - All thresholds are uncalibrated.
  - The audit asks whether a real-time face swap passes the gaze test and action prompts: "untested" (`docs/AUDIT-2026-11.md` §10 Q9).
  - The verified party supplies its own frames for checks (`docs/AUDIT-2026-11.md` §10 Q10; `checkFreeze.js` comment calls the raw-camera answer "the deliberate exception").
  - A committed `venv310/` (4215 files) is in the repo.

---

## 14. Known limitations and open work

From `docs/HANDOFF-2026-12-01.md` (§2, §6, §8), `README.md` "Current status / Future work", `docs/DIAGNOSIS-2026-11-29.md` "Still open", `docs/AUDIT-2026-11.md` §10, and code comments:

- **Not yet tested on a real camera**: the new enrollment identity frame rules (yaw 0.12, pitch 0.10, motion 0.03, mouth, ≥ 2 frames: "first guesses"); the gaze retry/reaction changes (1000 ms upper limit, per-sequence retries, left/right mix); the in-call freeze (needs the two-laptop test).
- Vertical gaze off by default (live up/down readings inconsistent); `on` "is not ready".
- Head pose not compensated beyond the yaw limit.
- Face distance depends on face size in frame (0.15 → 0.48 for the same person).
- Face threshold 0.60 uncalibrated ("too small to trust").
- No FAR/FRR, accuracy or latency measurements; GenConViT load time and CPU latency not measured; GenConViT off by default.
- Rooms, OTPs, sessions and call tokens in memory only; single process; no `--reload` for demos.
- OTP simulated; SMS provider needed.
- Duplicate account in the data (same number, two records) left for a decision.
- Two phone numbers → two enrollments possible.
- Gaze sequence limit is per gaze session; no per-user cap ("Not built").
- Behavioural baseline needs 3 eligible enrollment sessions; it is frozen once established. Until then the badge is "Not enough data yet".
- Blink features excluded on the live path (5 fps analysis rate). Raising the rate is "Future work".
- `escalation.py` GREEN/YELLOW/RED tracker (0.85/0.60) not fed; state stays `unknown`.
- Appearance checks (hairline, face–neck boundary, shoulder-to-face ratio) to be built; currently no-op stubs at weight 0 (`docs/CONTRACTS.md`).
- rPPG, lip-sync and the Chrome extension / Meet overlay: not implemented (only `cv/extractors/rppg_extractor.py` prototype with a `TODO`, `ml/inference/baseline_builder.py` with a `TODO`, `extension_message_schema.md`).
- No deployment configuration (Vercel/Render/Docker planned, not done); a production build has no API proxy.
- **Flaky tests**:
  - `test_concurrent_processing_is_serialized` failed 2 of 6 runs on 2026-12-01. Commit `37a48b6` (2026-12-02) "make concurrency test deterministic"; passed in this run.
  - `test_face_threshold_config.py` was order-dependent; `37a48b6` "isolate face-threshold config from backend/.env"; passed in this run.
- Frontend tests on Windows need `--maxWorkers=4` and a capital drive letter path (`docs/HANDOFF-2026-12-01.md` §3).
- Shared tracking-mode Face Mesh suspected of intermittent face rejections. Commit "Give each monitored participant stream its own Face Mesh" (2026-11-29) followed (`docs/DIAGNOSIS-2026-11-29.md`).
- **Fused-score badge flicker around 0.5**: raw scores around the 0.5 threshold flipped the status in a real call ("0.47..0.55 every second", ~25 flips per participant). Fixed in `e0e9e1b` (2026-12-02) by EMA smoothing (τ = 10 s) and a ±0.05 hysteresis band (`verification_fusion.py:ScoreStabilizer`; `tests/test_verification_fusion.py::test_oscillation_around_the_threshold_does_not_flip_the_state`). Not documented as tested on a real call after the fix.
- TODO/FIXME comments in source: only `cv/extractors/rppg_extractor.py:74` ("Replace with MediaPipe landmark-guided crop") and `ml/inference/baseline_builder.py:71` ("integrate MediaPipe Face Mesh landmark extraction"), both in unused prototypes.
- Open questions from the audit (2026-11-15): intended in-call delivery; whether a face swap passes; CI never run on this work (triggers only on `main`/`develop`); origin of the "measured live" gaze ranges (`docs/AUDIT-2026-11.md` §10).

---

## 15. Project history (`git log`)

- Commits: **120** (2 merges).
- First commit: **2026-04-05 16:43:46 +0000** ("feat: initial DeepShield repository scaffold"). Last: **2026-12-02 19:24:18 +0530** (`51927a0`).
- Author names in git log: **4**. DeepShield Team (93 commits), VandanaVerma14 (19), Ananya Gupta (7), Nehal Malhotra (1). `README.md` "Team contributions" lists Nehal (backend), Vandana Verma (CV/ML), Ananya Gupta (video-call app).
- Commits per active day: 04-05 1, 04-18 1, 04-22 1, 04-25 2, 04-29 1; 08-10 1, 08-15 1, 08-16 1; 09-18 25; 11-05 2, 11-26 1, 11-29 45, 11-30 3; 12-01 32, 12-02 3.

| Month | Commits | What was built |
|---|---|---|
| 2026-04 | 6 | Repository scaffold; Phase 1 prompts; UI enhancements; gitignore/venv cleanup; first deepfake-detection updates |
| 2026-05 – 2026-07 | 0 | — |
| 2026-08 | 3 | Application update; enrollment gaze tracking and random prompts; README venv notes |
| 2026-09 | 25 (all 09-18) | Aadhaar → phone identity; removed legacy `/register`; session ownership; OTP expiry/attempts/cooldown; env config; eviction; periodic in-call challenges; room store + REST routes; member broadcast; stable member ids; name lock; escalation (red revoked the token then); ws-protocol doc; server-decided challenges; signalling relay |
| 2026-10 | 0 | — |
| 2026-11 | 51 | 11-05 call functionality and gaze challenges. 11-26/29: behavioural monitoring, baseline, GenConViT integration; diagnosis doc; hidden monitor bot; deviation reason codes; one fused status per participant; baseline on consistent-feature coverage; per-participant Face Mesh; aspect rescale; verification CSV; join gaze steps bound to enrolled face; late-revealed action prompts; enrollment face path via dlib sampling; UI redesign (design tokens, call, verify, join, profile, login, home, content pages); four-signal fusion; trust dashboard shared with room + UI. 11-30: GPU docs and smoke test; signal renames |
| 2026-12 | 35 | 12-01: dev cert untracked; second-face rule; template provenance; threshold calibration report; ROOM_EVENT logs; check-in-progress state; two attempts, no revocation, 4 s capture; camera hold + self-preview; `FACE_MATCH_THRESHOLD`; inconclusive → yellow; gaze pre-target baseline, scale-free closed eyes, centre fixation, vertical mode, timing check, calibration run, reaction onset, 1 s upper limit, per-sequence retries, no single direction; appearance plug-in point; grey "Not enough data yet"; E.164 phones; median identity frames; FACE_RECHECK/TRACK_RESOLUTION logs; 401 redirect; handoff doc. 12-02: score smoothing + hysteresis; test isolation; hide dashboard weights |

---

## 16. UI screens (`frontend/src/App.jsx` routes)

| Route | File | What it shows |
|---|---|---|
| `/` | `pages/Homepage.jsx` | Landing: "Know who is really on the call.", "How it works", "What we check" |
| `/about` | `pages/AboutPage.jsx` | About: "Defending truth in a synthetic age", core values |
| `/how-it-works` | `pages/HowItWorks.jsx` | "How DeepShield works", detection pipeline |
| `/login` | `pages/LoginPage.jsx` | Name + phone (+91 placeholder), 6-box OTP, resend countdown, session-expired notice |
| `/verify` | `pages/VerificationPage.jsx` | Enrollment: stepper, consent card, gaze check, 3 action steps (camera left, instruction panel right), 3 s "Get ready", Skip (dev), "Only you should be in view", Start over |
| (inside `/verify`, `/call/join`) | `components/GazeChallenge.jsx` | Follow-the-dot: centre fixation dot, target dot, Ready/Retry, sequence messages |
| `/profile` | `pages/ProfilePage.jsx` | Header card (avatar, name, masked phone, actions), three status cards: identity, gaze, behavioural baseline |
| `/call/join` | `pages/CallJoinPage.jsx` | Two screens: VERIFY (3-dot gaze → join-verify), ROOM (create room or enter 6-char code) |
| `/call/room/:roomId` | `pages/CallRoomPage.jsx` | Zoom-style call screen; participants list; check overlay with prompt, countdown and live self-preview; reconnect handling |
| (inside call room) | `components/LiveKitCallMedia.jsx` | Video grid (1, 2, 2×2, then 3–4 across), one badge pill per remote tile, media controls; hides monitor bot |
| (inside call room) | `components/TrustDashboard.jsx` | One card per member (you first): overall score, badge, Face match / Behavioural match / Deepfake-free score / Liveness; weights hidden |
| (call room, `?debug=1`) | `components/ParticipantMonitoringPanel.jsx` | Debug panel: per-signal measurements, fused score, contributions, baseline detail |
| `/dev/gaze-calibration` (dev build only) | `pages/GazeCalibrationPage.jsx` | "Gaze calibration (development)": 32 straight dots |
| every page | `components/TestModeBanner.jsx` | Sticky "TEST MODE" strip when `liveness_test_mode` |
| every page | `components/NavBar.jsx` | Navigation, login state |
| global | `components/SessionExpiryRedirect.jsx` | Redirect to `/login` on 401 with notice |

Presentation-only: `components/Stepper.jsx`, `Container.jsx`, `HomePage1.jsx`, `icons.jsx`.

---

## 17. Further diagrams

### 17a. Use-case diagram

```mermaid
flowchart LR
  U(("User / participant"))
  P(("Other participant"))
  D(("Developer / admin"))
  subgraph DeepShield
    UC1["Log in with phone OTP"]
    UC2["Give biometric consent"]
    UC3["Enroll: gaze + 3 actions"]
    UC4["View profile status"]
    UC5["Pass join gaze + face check"]
    UC6["Create / join room by code"]
    UC7["Video call (LiveKit)"]
    UC8["Answer in-call liveness check"]
    UC9["See Trust Dashboard badges"]
    UC10["Run gaze calibration (dev)"]
    UC11["Skip prompt / dev OTP (dev)"]
    UC12["Run scripts: calibrate, migrate, analyse logs"]
    UC13["View ?debug=1 panel"]
  end
  U --> UC1 --> UC2 --> UC3
  U --> UC4
  U --> UC5 --> UC6 --> UC7
  U --> UC8
  U --> UC9
  P --> UC7
  P --> UC9
  D --> UC10
  D --> UC11
  D --> UC12
  D --> UC13
```

### 17b. Deployment diagram (as documented for development; no production deployment exists)

```mermaid
flowchart TB
  subgraph LaptopA["Laptop A (Windows)"]
    VITE["Vite dev server\nHTTPS :5173 (0.0.0.0)\nmkcert certs/"]
    UV["Uvicorn: api.main:app\nHTTP 127.0.0.1:8000\nsingle process"]
    DLIB["dlib encoder subprocess"]
    GCV["GenConViT thread (optional, CUDA/CPU)"]
    LOGS[("backend/logs/\nserver.log, verification_results.csv")]
    BA["Browser A"]
  end
  subgraph LaptopB["Laptop B"]
    BB["Browser B"]
  end
  MDB[("MongoDB\nlocal mongod :27017 or Atlas")]
  LK["LiveKit Cloud\nwss://<project>.livekit.cloud"]
  BA -->|HTTPS/WSS| VITE
  BB -->|"HTTPS/WSS LAN :5173"| VITE
  VITE -->|HTTP/WS localhost:8000| UV
  UV --> DLIB
  UV --> GCV
  UV --> LOGS
  UV -->|PyMongo| MDB
  UV -->|rtc SDK, hidden monitor| LK
  BA -->|WebRTC| LK
  BB -->|WebRTC| LK
```

Sources: `README.md` §3–§6 and "Deployment"; `frontend/vite.config.js`. The local MongoDB port 27017 is from the `.env.example` example URI.

### 17c. Class / module diagram (main backend modules)

```mermaid
classDiagram
  class api_main {
    +auth_send_otp()
    +auth_verify_otp()
    +get_profile()
    +enroll_*()
    +call_join_verify()
    +create_livekit_room_token()
    +call_monitor() WS
    +call_signal() WS
    -_process_verify_prompt()
    -_do_gaze_verify()
    -gaze_timing_rejection()
    -_do_join_verify()
    -_resolve_check_attempt()
    CALL_TOKENS
  }
  class sessions {
    SESSIONS
    +create_session()
    +reveal()
    +create_gaze_session()
    +reveal_gaze()
    +record_gaze_result()
    +claim_gaze_session_for_join()
    +check_monitor_continuity()
  }
  class cv_engine {
    +extract_primary_face()
    +validate_prompt()
    +estimate_gaze()
    +gaze_check_detail()
    +face_box()
    +head_pose_proxies()
  }
  class ml_signals {
    +compute_encoding_at()
    +warm_up()
  }
  class rooms {
    ROOMS
    +create_room()
    +join_room()
    +start_check()
    +end_check()
  }
  class livekit_monitoring {
    +ensure_room_started()
    +worker_token()
  }
  class ParticipantPipeline {
    +verification()
    -_fuse()
    +recheck_face()
    score_stabilizer
  }
  class verification_fusion {
    FUSION_WEIGHTS
    +fuse_verification()
    +badge_for()
    +public_dashboard()
  }
  class ScoreStabilizer {
    +apply()
    +reset()
  }
  class behavioralProfile {
    +build_behavioral_profile()
    +evaluate_behavioral_baseline()
  }
  class behavioralRisk {
    +assess_live_behaviour()
  }
  class GenConViTWorker {
    +advisory_consistency()
  }
  class mongo {
    users_collection
    provisional_evidence_collection
  }
  class auth {
    otp_store
    +generate_otp()
    +verify_otp()
  }
  class auth_jwt {
    +issue_token()
    +decode_token()
  }
  api_main --> sessions
  api_main --> cv_engine
  api_main --> ml_signals
  api_main --> rooms
  api_main --> livekit_monitoring
  api_main --> mongo
  api_main --> auth
  api_main --> auth_jwt
  api_main --> behavioralProfile
  livekit_monitoring --> ParticipantPipeline
  ParticipantPipeline --> verification_fusion
  ParticipantPipeline --> ScoreStabilizer
  ParticipantPipeline --> behavioralRisk
  ParticipantPipeline --> GenConViTWorker
  ParticipantPipeline --> cv_engine
  ParticipantPipeline --> rooms
```

---

## 18. Discrepancies between sources (code taken as current)

| Topic | Stale source says | Code says |
|---|---|---|
| Architecture | `docs/ARCHITECTURE.md`: PostgreSQL, Aadhaar OTP via UIDAI, rPPG/lip-sync, 0.3/0.6 bands | MongoDB; phone OTP simulated; no rPPG/lip-sync; fusion per §7f (`README.md` itself calls ARCHITECTURE.md out of date) |
| Fusion weights | `README.md` "How the per-participant result is decided": behavioral 0.8, GenConViT 0.2, ≥ 0.5 weight | 4 signals 0.30/0.35/0.15/0.20, min weight 0.55 (`verification_fusion.py`) |
| In-call failure | `README.md` step 6 and "Current status": a failed action challenge revokes the call token | 2 attempts; no outcome revokes (`_resolve_check_attempt`; `docs/ws-protocol.md` §1) |
| Join gaze | `README.md` "Detection signals": 2 dots at join; `ws-protocol.md`: "Join verification requires at least two dots"; `smoke_test.py`: 2-dot | `GAZE_JOIN_DOT_COUNT = 3` (`sessions.py`) |
| Gaze retries | `ws-protocol.md` route notes: "each dot index allows 2 attempts" | Per 3-dot sequence: join 2, enrollment 3 (`sessions.py`) |
| Enrollment action attempts | `ws-protocol.md`: "Each step allows 2 attempts; failing the second kills the session" | No per-step cap in `sessions.reveal`; `README.md` "Unlimited step retries within the session timeout" |
| Continuity | `README.md`: > 3 consecutive face-less heartbeats ends the session | 5 consecutive (`CONTINUITY_MAX_CONSECUTIVE_NO_FACE`), fails the step only; session ends after 15 s cumulative |
| README test counts | 731 passed, 1 skipped; frontend 33 tests in 11 files | This run: 1016 passed, 1 skipped; frontend 83 in 16 files (handoff: 996 + 1 skipped, 83) |
| CI Node | `ci.yml`: Node 18 | `README.md`: Vite 8 / Vitest 5 need ≥ 22.12 |

---

## 19. Could not determine

- LiveKit server version (LiveKit Cloud; not in repo).
- MongoDB server version used by the team.
- Measured accuracy, FAR/FRR on adequate data, end-to-end latency, GenConViT load time and CPU/GPU latency (no stored benchmark output).
- Code coverage (no coverage tooling installed).
- Whether CI has ever run on this work (GitHub Actions history not checked; workflow triggers only on `main`/`develop`).
- Whether the 2026-12-01/02 changes (identity frame limits, gaze reaction limits, freeze, hysteresis) were validated on a real camera / two-laptop call. The handoff lists them as not yet tested; nothing later records a test.
- Behaviour against a real-time face swap (untested per `docs/AUDIT-2026-11.md`).
- Retention or deletion policy for `users` biometric fields (none in code or docs).
- Where `python-multipart`, `python-jose`, `passlib`, `scikit-learn` and `pydantic-settings` are used (no imports found).
- Contents of the empty `backend/database/schemas/models/user_model.py` (0 bytes) and `cv/extractors/head_pose.py` (0 bytes).
- Source data behind the "measured live" gaze ranges in `cv_engine.py` comments.
- Exact per-month authorship beyond author names (git log shows "DeepShield Team" as a shared author name; the individuals behind it are not recorded).
