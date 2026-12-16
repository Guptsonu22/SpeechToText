# Board Meeting Transcription & MoM Architecture
### High-Precision Multi-Speaker Audio Pipeline (Sarvam Saaras v3 + Pyannote Audio 3.1)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Motor%20%2B%20PyMongo-47A248.svg)](https://www.mongodb.com/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)]()

---

## 📌 Executive Architecture & System Flow

```
[Boardroom Mic (16kHz Mono PCM)]
       │
       ├──► (1) Audio Recorder ──► Saves `meeting_<id>.wav` (Local Encrypted Temp Disk)
       │
       └──► (2) Modular STT Gateway (Configurable via `.env`: Mock / AWS / GCP / Azure)
                  │
                  ├──► FastAPI WebSocket ──► Live Subtitles on Boardroom Screen
                  └──► MongoDB (`meetings.raw_words`) ──► Word-Level Timestamps
                                                               │
[Meeting Ends (`POST /meeting/stop`)] ─────────────────────────┤
       │                                                       ▼
       └──► (3) Pyannote GPU Worker Container ──► (4) Merger & MoM Engine
             • Speaker Diarization 3.1             • Word + Speaker Timestamp Overlap
             • Vector Cosine Match vs MongoDB      • Banking/Corporate Glossary Fix
               (`directors.voice_embedding`)       • Exports `.docx` & `.pdf`
                                                   • Securely Wipes `.wav` File
```

---

## 🗂️ Project Skeleton (Clean Modular Architecture)

```
board-meeting-stt/
├── docker-compose.yml          # Orchestrates API, Diarization Worker, MongoDB
├── .env.example                # Config switches (STT_PROVIDER, MONGO_URI, HF_TOKEN)
├── .env                        # Local active configuration
├── requirements.txt            # Root Python dependencies
├── shared/
│   ├── config.py               # Central environment configuration & storage paths
│   ├── db.py                   # MongoDB dual-connection manager (Motor async + PyMongo sync)
│   └── schemas.py              # Pydantic models (WordTimestamp, SpeakerSegment, MoMBlock, etc.)
├── services/
│   ├── api_orchestrator/       # FastAPI server + Audio Recorder + WebSockets + UI
│   │   ├── main.py             # App lifecycle, routers, CORS & WebSocket foundation
│   │   ├── Dockerfile          # Containerized API Orchestrator image
│   │   ├── requirements.txt    # Service dependencies
│   │   └── routers/            # Health, Directors, Meetings, Glossary endpoints
│   ├── stt_gateway/            # Modular Sarvam Adapters
│   │   ├── base.py             # BaseSTTProvider abstract base interface
│   │   ├── mock_provider.py    # Local simulated streaming provider with timestamps
│   │   ├── aws_provider.py     # AWS SageMaker Bidirectional HTTP/2 streaming client
│   │   ├── ws_provider.py      # Generic WebSocket adapter (GCP/Azure/On-Prem)
│   │   └── factory.py          # Provider factory (switched via .env)
│   ├── diarization_worker/     # GPU Docker for Pyannote 3.1 + Speaker Enrollment
│   │   ├── Dockerfile          # Offline-ready GPU CUDA base image
│   │   ├── worker.py           # Background diarization consumer
│   │   └── enrollment.py       # 512-dim voice vector cosine similarity matcher (>0.75)
│   └── mom_engine/             # Timestamp Merger + Glossary + Exporter
│       ├── merger.py           # Word + Speaker temporal overlap alignment algorithm
│       ├── glossary.py         # Corporate (EBITDA, CAPEX) & Banking (NPA, CASA, CRAR) fixer
│       └── exporter.py         # Formatted .docx and archival .pdf exporter
├── storage/
│   ├── temp_audio/             # Encrypted temporary WAV storage (Auto-wiped for data privacy)
│   └── exports/                # Final generated MoM .docx and .pdf files
├── scripts/
│   ├── mongo-init.js           # Automated MongoDB seed & index creation script
│   ├── init_db.py              # Python MongoDB initializer & seeder
│   └── verify_gate0.py         # Automated Gate 0 verification & contract check script
└── tests/
    └── test_gate0.py           # Comprehensive pytest suite for Phase 0 verification
```

---

## 🗄️ MongoDB Collections Schema

### 1. `directors`
Stores director profiles and their 512-dimensional voice embeddings extracted during enrollment:
```json
{
  "_id": ObjectId("..."),
  "name": "Mr. Rajesh Deshmukh",
  "designation": "Managing Director & CEO",
  "voice_embedding": [0.0124, -0.0451, ..., 0.0892], // 512 floats
  "is_active": true,
  "created_at": ISODate("2026-11-19T10:00:00Z")
}
```

### 2. `meetings`
Tracks the complete meeting lifecycle, real-time raw word stream, and post-processed MoM:
```json
{
  "_id": "meeting_20261119_103000_a1b2c3",
  "title": "Q3 FY26 Board of Directors Meeting",
  "status": "completed", // scheduled | recording | processing | completed | failed
  "stt_provider": "mock", // mock | sarvam_aws | sarvam_ws
  "raw_words": [
    { "word": "Namaskar", "start": 0.6, "end": 1.1, "confidence": 0.98, "speaker": "Mr. Rajesh Deshmukh (MD)" }
  ],
  "diarized_transcript": [
    {
      "speaker_name": "Mr. Rajesh Deshmukh",
      "designation": "Managing Director & CEO",
      "start_time": "00:00",
      "end_time": "01:15",
      "text": "Namaskar directors, aaj cha meeting madhe financial year 2026 performance review karaycha aahe."
    }
  ],
  "exported_files": {
    "docx": "storage/exports/meeting_20261119_103000.docx",
    "pdf": "storage/exports/meeting_20261119_103000.pdf"
  },
  "created_at": ISODate("2026-11-19T10:30:00Z"),
  "ended_at": ISODate("2026-11-19T11:45:00Z")
}
```

### 3. `glossary`
Phonetic spelling fixes and banking terms mapping:
```json
{
  "_id": ObjectId("..."),
  "wrong_phrase": "ebita",
  "correct_term": "EBITDA",
  "category": "banking",
  "created_at": ISODate("2026-11-19T10:00:00Z")
}
```

---

## 🚀 Quick Start & Testing

### Option A: 100% Dockerized Deployment (Recommended for Production)

1. **Configure Environment:**
   ```bash
   cp .env.example .env
   # Update STT_PROVIDER, HF_TOKEN, etc. if required
   ```

2. **Start MongoDB and API Orchestrator:**
   ```bash
   docker-compose up -d mongodb api_orchestrator
   ```

3. **Verify Gate 0 Health:**
   ```bash
   curl -f http://localhost:8000/health
   # Returns: {"status": "ok", "db": "connected"}
   ```

4. **Interactive Swagger Docs:**
   Open browser at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

### Option B: Local Development Setup (Without Docker)

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Gate 0 Unit Tests:**
   ```bash
   python -m pytest tests/test_gate0.py -v
   ```

3. **Run Gate 0 System Verification Script:**
   ```bash
   python scripts/verify_gate0.py
   ```

4. **Start API Orchestrator Locally:**
   ```bash
   uvicorn services.api_orchestrator.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## 🗺️ Engineering Roadmap (Phase 0 to Phase 6)

| Phase | Module / Goal | Status | Assigned Focus |
|:---:|:---|:---:|:---|
| **Phase 0** | **Skeleton, MongoDB Schemas & Docker Foundation** | **✅ COMPLETED** | Architecture, Schemas, Gate 0 Tests |
| **Phase 1** | **Audio Capture, 100Hz Filter & Local WAV Recorder** | ⏳ Next | WebRTC VAD, Dual-path buffer (Disk + Memory) |
| **Phase 2** | **Modular STT Gateway (Sarvam Adapters + Keep-Alive)** | ⏳ Queued | 5s dummy bytes pulse, MongoDB $push stream |
| **Phase 3** | **Pyannote 3.1 GPU Diarization & Voice Enrollment** | ⏳ Queued | HuggingFace 512-dim embedding, Cosine similarity |
| **Phase 4** | **Timestamp Merger & MoM Exporter (.docx/.pdf)** | ⏳ Queued | Overlap alignment algorithm, Banking Glossary |
| **Phase 5** | **FastAPI Orchestrator, Live UI & Auto-Wipe Cleanup** | ⏳ Queued | Zero-retention auto wipe, Live Subtitles WebSocket |
| **Phase 6** | **Cloud Deployment (AWS/GCP/Azure) & Boardroom UAT** | ⏳ Queued | On-prem / SageMaker plug-in, 30-min dry run |

---

## 👥 Team Collaboration Guidelines

1. **Branching Model:**
   - `main`: Production-ready stable releases.
   - `feature/phase-1-audio-recorder`: Audio capture, filtering, and WAV storage.
   - `feature/phase-2-stt-gateway`: Sarvam AWS/WS streaming adapters.
   - `feature/phase-3-diarization-worker`: Pyannote model inference and enrollment.
   - `feature/phase-4-mom-engine`: Merger algorithm and document generators.
   - `feature/phase-5-orchestrator-ui`: Boardroom dashboard and zero-retention wipe.

2. **Config Switching Rule:**
   Never hardcode cloud URLs or credentials. Always add switches to `shared/config.py` and document them in `.env.example`.
