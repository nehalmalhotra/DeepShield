# DeepShield — Architecture Overview

## System Flow

```
User (Browser)
     │
     │  getUserMedia() → webcam frames
     ▼
Frontend (React.js / Vite)
     │
     │  WebSocket: base64 frames every ~200ms
     ▼
Backend (FastAPI)
     │
     ├──▶ CV Pipeline
     │         ├── MediaPipe Face Mesh (landmark detection)
     │         ├── rPPG Extractor (blood-flow signal)
     │         ├── Blink Detector (eye-aspect ratio)
     │         ├── Head Motion Tracker (rotation vectors)
     │         └── Lip-Sync Analyzer (audio-visual alignment)
     │
     ├──▶ ML Pipeline
     │         ├── GenConViT (deepfake classification)
     │         └── AnomalyScorer (cosine similarity vs. baseline)
     │
     ├──▶ Database (PostgreSQL)
     │         ├── baselines (per-user embeddings)
     │         └── participant_scores (real-time log)
     │
     └──▶ WebSocket response: suspicion_score + badge_status
              │
              ▼
         Frontend renders badge overlay on participant video tile
```

## Enrollment Flow

```
1. User visits /enroll
2. Frontend requests Aadhaar OTP → Backend calls UIDAI Sandbox API
3. OTP verified → Frontend begins liveness challenges
   (blink on cue, turn head left/right, say a passphrase)
4. 10–30 seconds of enrollment frames captured
5. Backend builds UserBaseline (rPPG + blink + head + lip-sync + geometry)
6. Baseline encrypted and stored in PostgreSQL
7. User receives "Enrolled" confirmation
```

## Inference Flow (per frame, every ~200ms)

```
Frame arrives via WebSocket
  → MediaPipe extracts 468 face landmarks
  → CV modules extract live signals
  → AnomalyScorer computes cosine deviation from baseline
  → GenConViT scores raw deepfake probability
  → Combined suspicion score = weighted(anomaly_score, deepfake_prob)
  → Badge status:
      0.0–0.3  → ✅ Certified
      0.3–0.6  → ⚠️  Suspicious
      0.6–1.0  → 🚨 Likely Deepfake
      No baseline → 🔘 Not Certified
```

## Badge Status Logic

| Score Range | Badge | Meaning |
|-------------|-------|---------|
| 0.0 – 0.30 | ✅ Certified | Matches baseline within threshold |
| 0.30 – 0.60 | ⚠️ Suspicious | Partial deviation — monitor |
| 0.60 – 1.0 | 🚨 Likely Deepfake | Strong anomaly — alert triggered |
| No baseline | 🔘 Not Certified | User not enrolled |

## Key Design Decisions

- **Per-user baseline** (not generic classifier): Defeats novel deepfake variants that fool population-level models.
- **Aadhaar-locked enrollment**: Ties the baseline to a government-verified identity.
- **Continuous monitoring**: Not a one-time check — scores every frame throughout the call.
- **< 200ms latency target**: Achieved via async FastAPI + batched MediaPipe inference.
