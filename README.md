# BoardMeet STT — Board Meeting Transcription, Diarization & MoM Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docs.docker.com/compose/)
[![MongoDB 6+](https://img.shields.io/badge/MongoDB-Motor%20%2B%20PyMongo-47A248.svg)](https://www.mongodb.com/)
[![Pyannote 3.1](https://img.shields.io/badge/Diarization-Pyannote%203.1%20%2B%20WeSpeaker-orange.svg)](https://huggingface.co/pyannote/speaker-diarization-3.1)

**BoardMeet STT** (`boardmeet-stt`) is a multi-tenant FastAPI microservice for real-time multilingual boardroom transcription (**English, Hindi, and Marathi code-mixed**), neural speaker diarization against enrolled director voiceprints, corporate/banking glossary normalization, and automated Minutes of Meeting (`.docx` & `.pdf`) generation.

> 📄 **Shareable Handover PDF:** See [BoardMeet_STT_Project_Documentation.pdf](./BoardMeet_STT_Project_Documentation.pdf) for a printable 4-page architecture, pipeline, API, and deployment reference.

---

## Table of Contents

- [Architecture & Signal Flow](#-architecture--signal-flow)
- [Key Capabilities](#-key-capabilities)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
  - [Option A: Docker Compose (Recommended)](#option-a-docker-compose-recommended)
  - [Option B: Native Python Setup](#option-b-native-python-setup)
- [End-to-End Meeting Workflow](#-end-to-end-meeting-workflow)
- [REST API & WebSocket Reference](#-rest-api--websocket-reference)
- [Environment Configuration](#%EF%B8%8F-environment-configuration)
- [Security & Multi-Tenancy](#-security--multi-tenancy)
- [Database Collections](#-database-collections)
- [Testing & Utility Scripts](#-testing--utility-scripts)

---

## 🧭 Architecture & Signal Flow

```text
[Client / Browser / Gateway] ──(WS /ws/meeting/{id} · PCM + JSON control)──► [FastAPI Orchestrator :8001]
                                                                                     │
         ┌───────────────────────────────────────────────────────────────────────────┘
         ▼
  1. Audio Normalizer (16 kHz, 1-ch Mono, 16-bit pcm_s16le)
  2. HighPassFilter (4th-order 100 Hz Butterworth SOS, stateful sosfilt_zi)
         │
         ├──► Path A (Disk): AsyncWAVRecorder ──► storage/temp_audio/meeting_<id>.wav
         │
         └──► Path B (Live): VoiceActivityDetector (30 ms WebRTC VAD + 300 ms hangover)
                                   │
                                   ▼
                             stt_queue ──► STT Provider (sarvam_ws | sarvam_aws | mock)
                                   │
                                   ├──► WebSocket broadcast (live_transcript + audio_metrics)
                                   └──► AsyncWordPersistenceBuffer (15 words / 1.5s + circuit breaker)
                                              │
                                              ▼
                                        MongoDB (directors · meetings · glossary)
                                              │
[POST /api/meetings/{id}/diarize] ◄───────────┘
         │
         ├──► 5-Stage Pyannote 3.1 + WeSpeaker 256-dim Biometric Matching
         ├──► Word-Speaker Temporal Alignment (MoMBlock turns)
         └──► [POST /api/meetings/{id}/export]
                    ├──► Unicode/Devanagari-Safe Glossary Standardization
                    ├──► Atomic .docx (python-docx) & .pdf (fpdf2 + Noto/DejaVu)
                    └──► Auto-wipe temporary WAV (CLEANUP_AUTO_WIPE=true)
```

---

## ✨ Key Capabilities

| Layer | Implementation Details |
| :--- | :--- |
| **Audio DSP & Recording** | Normalizes 8–96 kHz mono/stereo input to `16000 Hz`, 1-ch, `pcm_s16le` (`960` bytes / 30 ms frame). Stateful 100 Hz Butterworth HPF suppresses 50–80 Hz HVAC hum. Dual-path fan-out records a continuous master WAV on disk while WebRTC VAD gates silence and tracks long recesses/tea breaks. |
| **Streaming STT Gateway** | Modular provider factory (`sarvam_ws`, `sarvam_aws`, `mock`). `SarvamGenericWSProvider` (`saaras:v4`, `codemix`, `hi-IN`) handles 5s silent keep-alives, automatic reconnects with chunk buffering, utterance sealing on pauses, and parser time-offset synchronization across VAD-skipped silence. |
| **Non-Blocking DB Buffer** | `AsyncWordPersistenceBuffer` batches finalized word timestamps (every `15` words or `1.5s`) into MongoDB `meetings.raw_words`, protected by a 3-state circuit breaker (`closed` / `open` / `half_open`) and a bounded `5,000`-word FIFO fallback queue. |
| **5-Stage Speaker Diarization** | (1) Codec-free in-memory `AudioTensorLoader`; (2) `pyannote/speaker-diarization-3.1` acoustic clustering; (3) overlap exclusion & 3-pass clean turn pooling; (4) `pyannote/wespeaker-voxceleb-resnet34-LM` 256-dim biometric director matching, cluster merging, and mixed-cluster solo-turn refinement; (5) pause-gap smoothing & artifact filtering. |
| **Voice Enrollment** | Accepts `.wav`, `.webm`, `.ogg`, `.opus`, `.mp3`, `.m4a`, `.mp4`, `.aac`, `.flac` (up to `15 MB`, processed strictly in RAM via `ffmpeg` with zero disk retention). Supports incremental centroid blending (`blend_existing=true`) and voice verification with ambiguity detection. |
| **Glossary & MoM Export** | Single-pass, longest-phrase-first, Devanagari-safe regex normalizes banking/corporate acronyms (`EBITDA`, `CASA`, `CAPEX`, `NPA`, `CRAR`, etc.). Exports formatted `.docx` and Unicode `.pdf` atomically via `python-docx` and `fpdf2` + `uharfbuzz`. |

---

## 📂 Project Structure

```text
speechToText/
├── docker-compose.yml                        # Orchestrates MongoDB (:27018), API (:8001), and optional worker
├── pyproject.toml                            # Package metadata, dependencies, extras & pytest config
├── .env.example                              # Environment variable template (safe to commit)
├── .env                                      # Local secrets & active config (gitignored — never commit)
├── BoardMeet_STT_Project_Documentation.pdf   # Shareable 4-page technical handover document
├── docker/
│   ├── Dockerfile.api                        # Python 3.12 slim + ffmpeg + Noto/DejaVu + PyTorch CPU + API
│   └── Dockerfile.worker                     # Standalone Pyannote diarization polling worker image
├── scripts/
│   ├── mongo-init.js                         # MongoDB entrypoint seed (indexes, 4 directors, 12 glossary terms)
│   ├── init_db.py                            # Python MongoDB index & seed initializer
│   ├── verify_gate0.py                       # Gate 0 config, DB, and /health verification script
│   ├── demo_vad_test.py                      # Local VAD verification demo
│   └── demo_wav_recorder.py                  # Local async WAV recorder demo
├── storage/
│   ├── temp_audio/                           # Temporary master WAV files (auto-wiped after MoM export)
│   └── exports/                              # Exported .docx and .pdf Minutes of Meeting files
├── tests/
│   ├── unit/                                 # Gate 0 & mic bench tests
│   ├── test_audio/                           # Normalizer, 100 Hz HPF, VAD, WAV recorder, stream pipeline tests
│   ├── test_stt/                             # Parser, persistence circuit-breaker, WS provider, live caption tests
│   ├── test_diarization/                     # Enrollment, worker 5-stage diarization & API integration tests
│   ├── test_mom/                             # Temporal merger, glossary, DOCX/PDF exporter & API tests
│   └── test_security/                        # JWT, HMAC, tenant isolation, WS ticket & CSWSH origin tests
└── src/boardmeet_stt/
    ├── core/                                 # config.py, db.py, security.py
    ├── schemas/                              # schemas.py (Pydantic v2 contracts & enums)
    ├── api/
    │   ├── main.py                           # FastAPI app, lifespan, security headers, /test-mic, /ws/meeting/{id}
    │   ├── templates/mic_test.html           # Built-in Microphone & Pipeline Test Bench UI
    │   └── routers/                          # health.py, directors.py, meetings.py, glossary.py
    ├── audio/                                # normalizer.py, noise_filter.py, vad.py, wav_recorder.py, stream_pipeline.py
    ├── stt/                                  # factory.py, base.py, ws_provider.py, aws_provider.py, mock_provider.py, parser.py, persistence.py
    ├── diarization/                          # embedder.py, enrollment.py, worker.py
    └── mom/                                  # merger.py, glossary.py, exporter.py
```

---

## 🚀 Quick Start

### Option A: Docker Compose (Recommended)

Everything (`Python 3.12`, `ffmpeg`, `libsndfile1`, Noto/DejaVu Unicode fonts, CPU PyTorch, and Pyannote) is pre-configured inside non-root containers (`appuser`).

1. **Create `.env` from the template and add your credentials:**

   ```bash
   cp .env.example .env
   ```

   Open `.env` and configure at minimum `HF_TOKEN`, `SARVAM_API_KEY` (when using `STT_PROVIDER=sarvam_ws`), and auth secrets for non-dev environments.

2. **Build and start the API Orchestrator + MongoDB:**

   ```bash
   docker compose up -d --build
   ```

   - **API Base URL:** `http://localhost:8001` (mapped `8001:8000` so it does not conflict with a main BoardMeet backend on `8000`)
   - **MongoDB Host Port:** `127.0.0.1:27018` (mapped `27018:27017` to avoid conflicts with local MongoDB on `27017`)
   - **Optional Standalone Polling Worker:** `docker compose --profile worker up -d` *(not required for `POST /api/meetings/{id}/diarize`, which already runs inside `api_orchestrator`)*

3. **Verify the service is healthy:**

   ```bash
   curl http://localhost:8001/health
   # Expected output: {"status":"ok","db":"connected"}
   ```

4. **Explore interactive tools (in `development` mode):**
   - **Swagger API Docs:** `http://localhost:8001/docs`
   - **Live Microphone Test Bench:** `http://localhost:8001/test-mic`
   - **Detailed Diagnostics:** `http://localhost:8001/api/health`

> **Note on `MONGO_URI` in Docker Compose:** [docker-compose.yml](./docker-compose.yml) sets `MONGO_URI=mongodb://mongodb:27017` in the container `environment:` block, which overrides `MONGO_URI` in `.env` so the stack works self-contained against `board_stt_mongo`. To connect the Dockerized API to an external MongoDB Atlas cluster instead, remove or update that `MONGO_URI` override in `docker-compose.yml` and recreate `api_orchestrator`.

---

### Option B: Native Python Setup

**System Requirements:** Python `3.12+`, `ffmpeg`, `libsndfile1`, a reachable MongoDB instance, and system Noto/DejaVu Unicode fonts (for Hindi/Marathi PDF export).

1. **Install the package and optional dependency groups:**

   ```bash
   pip install -e ".[stt-aws,mom,worker]"
   # Or include pytest/mongomock dev tools:
   pip install -e ".[all]"
   ```

2. **Start the FastAPI server:**

   ```bash
   uvicorn boardmeet_stt.api.main:app --host 0.0.0.0 --port 8001 --workers 1
   ```

   > ⚠️ **Important (`--workers 1`):** Always run with `--workers 1` because live WebSocket pipeline state and the single-use WebSocket ticket replay store (`_TicketReplayStore`) are held in process memory.

3. **(Optional) Run the standalone diarization polling worker:**

   ```bash
   python -m boardmeet_stt.diarization.worker
   ```

---

## 🔄 End-to-End Meeting Workflow

1. **Enroll Directors:**
   - Create director records via `POST /api/directors`.
   - Upload clean speech clips (`>= 2s` required, `>= 5s` recommended) to `POST /api/directors/{director_id}/enroll-voice` to store L2-normalized 256-dim WeSpeaker voiceprints.
2. **Initialize Meeting & Issue WS Ticket:**
   - Create a meeting via `POST /api/meetings` (returns meeting ID and configured `stt_provider`).
   - When gateway/ticket auth is active, request a single-use `60s` ticket via `POST /api/meetings/{meeting_id}/ws-ticket`.
3. **Stream Live Audio (`WS /ws/meeting/{meeting_id}`):**
   - Stream raw PCM audio frames as binary WebSocket messages (max `262,144` bytes/frame).
   - Receive real-time `live_transcript` captions (interim & final) and `audio_metrics` JSON events.
   - Send `{"type": "stop"}` to drain the audio/STT queues, flush remaining words to MongoDB, finalize the master WAV file, and receive `meeting_stopped` telemetry.
4. **Run Speaker Diarization:**
   - Trigger `POST /api/meetings/{meeting_id}/diarize` (supports optional `num_speakers`, `min_speakers`, `max_speakers` hints).
   - Inspect aligned speaker dialogue blocks and speaking-time statistics via `GET /api/meetings/{meeting_id}/transcript`.
5. **Standardize Glossary & Export MoM:**
   - Generate `.docx` and/or `.pdf` exports via `POST /api/meetings/{meeting_id}/export?format=both&apply_glossary=true`.
   - Download files via `GET /api/meetings/{meeting_id}/export/docx` and `GET /api/meetings/{meeting_id}/export/pdf`. If `CLEANUP_AUTO_WIPE=true`, the raw WAV file is securely deleted once export succeeds.

---

## 📡 REST API & WebSocket Reference

| Category | Method & Path | Description |
| :--- | :--- | :--- |
| **Health & Bench** | `GET /`, `GET /health`, `GET /api/health` | Service metadata, Gate 0 DB connectivity check, and tenant-scoped counts. |
| | `GET /docs`, `GET /test-mic` | Swagger UI and HTML/JS live mic test bench *(returns `404` when `APP_ENV=production`)*. |
| | `POST /api/test-bench/dsp-check` | Synthesizes a 48 kHz stereo test signal (60 Hz hum + 440 Hz tone) to validate normalizer & 100 Hz HPF. |
| | `GET /audio/recording/{filename}` | Streams recorded WAV files from `AUDIO_TEMP_DIR` with path-traversal and tenant checks. |
| **WebSocket** | `WS /ws/meeting/{meeting_id}` | Live audio ingestion & caption stream. JSON commands: `stop`, `get_telemetry`, `flush_db`, `set_config`, `ping`. |
| **Directors** | `GET /api/directors`, `POST /api/directors` | List active directors (exposes `has_voice_embedding`, never raw vectors) or create a director. |
| | `GET/PATCH/DELETE /api/directors/{director_id}` | Fetch, update, or delete a director profile. |
| | `DELETE /api/directors/{director_id}/voice` | Clear a director's stored voice embedding while keeping profile metadata. |
| | `POST /api/directors/{director_id}/enroll-voice` | Extract and store (or blend via `blend_existing=true`) a 256-dim voiceprint in RAM. |
| | `POST /api/directors/{director_id}/verify-voice` | Score an audio sample against a director's profile and detect ambiguous matches across active directors. |
| **Meetings** | `GET /api/meetings`, `POST /api/meetings` | List meeting summaries or schedule/initialize a new meeting. |
| | `GET /api/meetings/{meeting_id}` | Retrieve full meeting document (`raw_words`, `speaker_segments`, `diarized_transcript`). |
| | `POST /api/meetings/{meeting_id}/ws-ticket` | Issue an ephemeral single-use HMAC ticket for `/ws/meeting/{meeting_id}`. |
| | `POST /api/meetings/{meeting_id}/diarize` | Run the 5-stage Pyannote + WeSpeaker diarization pipeline and align words into `MoMBlock`s. |
| | `GET /api/meetings/{meeting_id}/transcript` | Retrieve speaker summary stats and diarized transcript blocks. |
| | `POST /api/meetings/{meeting_id}/clear`, `DELETE /api/meetings/{meeting_id}/transcript` | Reset transcript/diarization state (pass `delete_files=true` to also delete WAV/export artifacts). |
| | `POST /api/meetings/{meeting_id}/export` | Apply glossary standardization, render `.docx`/`.pdf`, and optionally auto-wipe raw WAV. |
| | `GET /api/meetings/{meeting_id}/export/{file_format}` | Download exported `docx` or `pdf` document with path-confinement checks. |
| **Glossary** | `GET/POST /api/glossary`, `PATCH/DELETE /api/glossary/{item_id}`, `POST /api/glossary/seed` | Manage tenant-scoped phonetic/corporate replacement rules (max `500` rules/org) or seed 12 banking defaults. |

---

## ⚙️ Environment Configuration

See [.env.example](./.env.example) for the full template. Never commit `.env` or real credentials.

| Variable | Default / Example | Purpose |
| :--- | :--- | :--- |
| `APP_ENV`, `DEBUG` | `development`, `True` | Controls production lockdown checks and availability of `/docs` & `/test-mic`. |
| `API_HOST`, `API_PORT`, `STT_HOST_PORT` | `0.0.0.0`, `8001`, `8001` | FastAPI listen port and Docker host port mapping. |
| `MONGO_URI`, `MONGO_DB_NAME`, `MONGO_HOST_PORT` | `mongodb://mongodb:27017`, `board_meeting_stt_db`, `27018` | MongoDB connection URI (`mongodb+srv://` supported), database name, and host port. |
| `STT_PROVIDER` | `mock` \| `sarvam_ws` \| `sarvam_aws` | Selects the active speech-to-text gateway adapter. |
| `SARVAM_ENDPOINT_URL`, `SARVAM_API_KEY` | `wss://api.sarvam.ai/speech-to-text-realtime/ws` | Sarvam Realtime endpoint and API key (required for `sarvam_ws`). |
| `SARVAM_MODEL`, `SARVAM_MODE`, `SARVAM_LANGUAGE_CODE` | `saaras:v4`, `codemix`, `hi-IN` | Sarvam transcription model, code-mix mode, and primary language hint. |
| `HF_TOKEN`, `EMBEDDING_MODEL` | `<HF_TOKEN>`, `pyannote/wespeaker-voxceleb-resnet34-LM` | HuggingFace token for gated Pyannote 3.1 weights and speaker embedding model ID. |
| `PYANNOTE_SIMILARITY_THRESHOLD` | `0.52` | Cosine similarity threshold for 256-dim WeSpeaker verification (`0.45–0.48` noisy rooms; `0.58+` strict). |
| `DIARIZATION_CLUSTERING_THRESHOLD`, `DIARIZATION_MIN_DURATION_OFF` | `0.74`, `0.25` | Acoustic clustering sensitivity and minimum silence gap in Pyannote 3.1. |
| `CLUSTER_MERGE_SIMILARITY_THRESHOLD`, `MIN_TURN_REFINE_SEC`, `MERGE_GAP_THRESHOLD_SEC` | `0.70`, `0.60`, `0.75` | Controls same-director cluster consolidation, mixed-cluster solo-turn refinement, and pause merging. |
| `REQUIRE_SERVICE_AUTH`, `SERVICE_AUTH_SECRET`, `JWT_SECRET_KEY`, `WS_TICKET_SECRET` | `false` (dev) / `true` (prod) | Gateway auth enforcement and HMAC/JWT signing secrets (`>= 16` chars in production). |
| `ENFORCE_WS_ORIGIN`, `ALLOW_OVERWRITE_COMPLETED` | `false`, `false` | WebSocket anti-CSWSH origin check and completed-meeting overwrite protection. |
| `CLEANUP_AUTO_WIPE` | `true` | Deletes temporary WAV audio from `storage/temp_audio/` after successful MoM export. |

---

## 🔒 Security & Multi-Tenancy

- **Gateway Authentication:** Supports `Authorization: Bearer <HS256 JWT>` (rejects `alg=none`, verifies `exp`/`nbf` and optional `iss`/`aud`), `X-Service-Token`, and replay-protected HMAC signatures (`X-Service-Timestamp` + `X-Service-Signature` within a 300s skew window).
- **Multi-Tenant Isolation:** Resolves `TenantContext(org_id, user_id, role)` from JWT claims or `X-Org-Id` / `X-User-Id` / `X-User-Role` headers and applies `org_filter()` across MongoDB queries and media/export endpoints.
- **WebSocket & Path Guards:** Enforces single-use HMAC WS tickets bound to `meeting_id` and `org_id`, strict regex validation on `meeting_id` and `org_id` (blocking `..`, `/`, `\`, NUL bytes), frame size caps (`262,144` bytes), and idle timeouts (`300s`).
- **Production Fail-Fast:** When `APP_ENV=production`, startup aborts if `CORS_ORIGINS` contains `*`, `REQUIRE_SERVICE_AUTH` is `false`, or neither `SERVICE_AUTH_SECRET` nor `JWT_SECRET_KEY` is at least 16 characters.

---

## 🗄️ Database Collections

Initialized automatically in Docker Compose via [scripts/mongo-init.js](./scripts/mongo-init.js) (or manually via `python scripts/init_db.py`):

- **`directors`** — `org_id`, `name`, `designation`, `voice_embedding` (256-dim or legacy 512-dim float array / `null`), `is_active`, `created_at`, `updated_at`. Indexes: `(org_id, is_active)`, `name`, `is_active`.
- **`meetings`** — `_id`, `org_id`, `title`, `status` (`scheduled` | `recording` | `processing` | `completed` | `failed`), `stt_provider`, `raw_words[]`, `speaker_segments[]`, `diarized_transcript[]`, `exported_files`, `audio_path`, `audio_wiped_at`, `diarization_locked_at`, `created_at`, `ended_at`, `diarized_at`, `exported_at`. Indexes: `(org_id, status, created_at)`, `status`, `created_at`.
- **`glossary`** — `org_id`, `wrong_phrase`, `correct_term`, `category` (`banking` | `corporate` | `marathi_phonetic` | `general`), `created_at`. Indexes: `(org_id, wrong_phrase)`, `wrong_phrase`, `category`.

---

## 🧪 Testing & Utility Scripts

```bash
# Run full automated test suite (with dev extras installed)
pytest -v

# Run a specific test suite
pytest tests/test_security/test_microservice_security.py -v

# Initialize MongoDB indexes & sample seed data
python scripts/init_db.py

# Run Gate 0 configuration, MongoDB, and /health diagnostics
python scripts/verify_gate0.py
```
