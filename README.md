# DeepShield 🛡️

**Real-time deepfake detection for live video conferencing**

DeepShield is a browser-based security layer that continuously verifies meeting participants against their trusted identity baseline during live video calls — displaying live certification badges to flag anomalies in real time.

---

## 🚨 The Problem

Deepfake video calls are rising exponentially as generative AI becomes more accessible. Generic classifiers fail against novel variants that emerge daily. A real-world example: in March 2025, a finance director in Singapore was deceived into transferring ~$499,000 after a fake video conference with "senior executives."

DeepShield closes this gap.

---

## ✨ How It Works

| Phase | Description |
|-------|-------------|
| **Enrollment** | One-time Aadhaar OTP verification + liveness challenges. Encrypted behavioral baseline stored securely. |
| **Monitoring** | Live frame capture → physiological & behavioral signal extraction → comparison against personal baseline. |
| **Inference** | Real-time suspicion scores for all participants with anomaly alerts and live certification badges. |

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
├── backend/         # FastAPI — REST/WebSocket API, Aadhaar integration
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
**Identity:** UIDAI Aadhaar Sandbox API · PostgreSQL / Firebase  
**Deployment:** Vercel (frontend) · Render (backend)

---

## ⚙️ Constraints

- Minimum 720p webcam
- Web browser environment (Chrome / Firefox / Edge)
- Inference latency target: **< 200ms**
- Sandbox Aadhaar API (production requires licensing)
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
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # fill in your credentials
uvicorn api.main:app --reload
```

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

| Month | Milestone |
|-------|-----------|
| 1 | Literature review, environment setup, Aadhaar sandbox registration |
| 2 | rPPG extraction, blink detection, head motion tracking, lip-sync analysis, baseline builder |
| 3 | FastAPI backend, REST/WebSocket endpoints, PostgreSQL schema, getUserMedia capture |
| 4 | Registration UI, badge overlay, integration testing, spoof attack simulations |
| 5 | Performance optimisation, benchmarking, final demo video, cloud deployment |

---

## 👥 Team Contributions

| Area | Responsibilities |
|------|-----------------|
| **ML** | rPPG signal extraction, anomaly detection engine, behavioral baseline modeling, model optimization |
| **Computer Vision** | Blink pattern recognition, head motion dynamics, lip-sync coordination, frame processing pipeline |
| **Backend** | Aadhaar API integration, PostgreSQL schema, FastAPI REST endpoints |
| **Frontend** | Chrome extension, registration UI, dashboard interface, badge rendering |
| **QA** | Integration testing, spoof attack simulations, performance benchmarking, demo preparation |

---

## 📄 License

This project is developed as a capstone project. See [LICENSE](LICENSE) for details.
