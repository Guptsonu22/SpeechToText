from copy import deepcopy
from datetime import datetime, timezone
import base64
import hashlib
import hmac
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bson import ObjectId
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from boardmeet_stt.api.main import app
from boardmeet_stt.audio.stream_pipeline import AudioStreamPipeline
from boardmeet_stt.audio.wav_recorder import AsyncWAVRecorder
from boardmeet_stt.core.config import Settings, settings
from boardmeet_stt.core.db import MongoDBManager, db_manager
from boardmeet_stt.core.security import clear_ws_ticket_replay_cache
from boardmeet_stt.diarization.embedder import EMBEDDING_DIMENSION
from boardmeet_stt.diarization.worker import DiarizationWorker
from boardmeet_stt.mom.glossary import load_glossary_corrector

client = TestClient(app)


class _FakeAsyncCursor:
    def __init__(self, docs):
        self._docs = docs
        self._idx = 0

    def sort(self, field, direction=-1):
        self._docs.sort(
            key=lambda d: str(d.get(field) or ""),
            reverse=(direction < 0),
        )
        return self

    def limit(self, n):
        self._docs = self._docs[:n]
        return self

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self):
        if self._idx >= len(self._docs):
            raise StopAsyncIteration
        item = deepcopy(self._docs[self._idx])
        self._idx += 1
        return item


class _InsertResult:
    def __init__(self, inserted_id):
        self.inserted_id = inserted_id


class _FakeCollection:
    def __init__(self):
        self.docs = []

    def _matches(self, doc, query):
        for k, v in query.items():
            if isinstance(v, dict):
                if "$ne" in v and doc.get(k) == v["$ne"]:
                    return False
                if "$exists" in v and (k in doc) != bool(v["$exists"]):
                    return False
            elif doc.get(k) != v:
                return False
        return True

    def find(self, query=None, projection=None):
        query = query or {}
        matched = []
        for doc in self.docs:
            if not self._matches(doc, query):
                continue
            item = deepcopy(doc)
            if projection:
                for field, include in projection.items():
                    if not include:
                        item.pop(field, None)
            matched.append(item)
        return _FakeAsyncCursor(matched)

    async def find_one(self, query):
        for doc in self.docs:
            if self._matches(doc, query):
                return deepcopy(doc)
        return None

    async def count_documents(self, query=None):
        query = query or {}
        return sum(1 for d in self.docs if self._matches(d, query))

    async def insert_one(self, doc):
        stored = deepcopy(doc)
        if "_id" not in stored:
            stored["_id"] = ObjectId()
        self.docs.append(stored)
        return _InsertResult(stored["_id"])

    async def update_one(self, query, update, upsert=False):
        for doc in self.docs:
            if self._matches(doc, query):
                for k, v in update.get("$set", {}).items():
                    doc[k] = deepcopy(v)
                for k in update.get("$unset", {}).keys():
                    doc.pop(k, None)
                return
        if upsert:
            created = {"_id": query.get("_id", ObjectId())}
            created.update(deepcopy(update.get("$setOnInsert", {})))
            created.update(deepcopy(update.get("$set", {})))
            self.docs.append(created)

    async def find_one_and_update(self, query, update):
        for doc in self.docs:
            if self._matches(doc, query):
                for k, v in update.get("$set", {}).items():
                    doc[k] = deepcopy(v)
                for k in update.get("$unset", {}).keys():
                    doc.pop(k, None)
                return deepcopy(doc)
        return None

    async def delete_one(self, query):
        for i, doc in enumerate(self.docs):
            if self._matches(doc, query):
                self.docs.pop(i)
                return


class _FakeDB:
    def __init__(self):
        self.collections = {
            "meetings": _FakeCollection(),
            "directors": _FakeCollection(),
            "glossary": _FakeCollection(),
        }

    def __getitem__(self, name):
        return self.collections[name]


def _make_hs256_jwt(payload: dict, secret: str, alg: str = "HS256") -> str:
    def b64url(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    h = b64url(json.dumps({"alg": alg, "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    p = b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest()
    return f"{h}.{p}.{b64url(sig)}"


def test_port_isolation_defaults_and_production_fail_fast(tmp_path):
    """Verify isolated port defaults (8001), explicit CORS list, and strict production validation."""
    dev_cfg = Settings(
        _env_file=None,
        AUDIO_TEMP_DIR=tmp_path / "a",
        EXPORTS_DIR=tmp_path / "e",
    )
    assert dev_cfg.API_PORT == 8001
    assert "*" not in dev_cfg.CORS_ORIGINS
    assert "http://localhost:8000" in dev_cfg.CORS_ORIGINS
    assert "http://localhost:8001" in dev_cfg.CORS_ORIGINS

    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(
            _env_file=None,
            APP_ENV="production",
            CORS_ORIGINS=["*"],
            REQUIRE_SERVICE_AUTH=True,
            SERVICE_AUTH_SECRET="0123456789abcdef_secret",
            AUDIO_TEMP_DIR=tmp_path / "a",
            EXPORTS_DIR=tmp_path / "e",
        )

    with pytest.raises(ValueError, match="REQUIRE_SERVICE_AUTH"):
        Settings(
            _env_file=None,
            APP_ENV="production",
            CORS_ORIGINS=["https://app.boardmeet.in"],
            REQUIRE_SERVICE_AUTH=False,
            AUDIO_TEMP_DIR=tmp_path / "a",
            EXPORTS_DIR=tmp_path / "e",
        )

    with pytest.raises(ValueError, match="SERVICE_AUTH_SECRET or JWT_SECRET_KEY"):
        Settings(
            _env_file=None,
            APP_ENV="production",
            CORS_ORIGINS=["https://app.boardmeet.in"],
            REQUIRE_SERVICE_AUTH=True,
            AUDIO_TEMP_DIR=tmp_path / "a",
            EXPORTS_DIR=tmp_path / "e",
        )

    prod_cfg = Settings(
        _env_file=None,
        APP_ENV="production",
        CORS_ORIGINS=["https://app.boardmeet.in"],
        REQUIRE_SERVICE_AUTH=True,
        SERVICE_AUTH_SECRET="prod-gateway-secret-min-16-chars",
        AUDIO_TEMP_DIR=tmp_path / "a",
        EXPORTS_DIR=tmp_path / "e",
    )
    assert prod_cfg.REQUIRE_SERVICE_AUTH is True


def test_gateway_auth_token_hmac_jwt_and_fail_closed(monkeypatch):
    """Verify X-Service-Token, HMAC signatures, HS256 JWT verification, spoofing rejection, and 503 fail-closed."""
    fake_db = _FakeDB()
    jwt_secret = "jwt-signing-secret-at-least-24-chars"
    svc_secret = "gateway-hmac-secret-24-chars"

    monkeypatch.setattr(db_manager, "get_async_db", lambda: fake_db)
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", True)
    monkeypatch.setattr(settings, "SERVICE_AUTH_SECRET", None)
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", None)

    # /health stays open for container probes even when service auth fails closed
    assert client.get("/health").status_code == 200
    assert client.get("/api/meetings").status_code == 503

    monkeypatch.setattr(settings, "SERVICE_AUTH_SECRET", svc_secret)
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", jwt_secret)

    # Missing or wrong credentials return 401 across protected routes
    for path in ("/api/meetings", "/api/directors", "/api/glossary", "/api/health"):
        assert client.get(path).status_code == 401
    assert client.post("/api/meetings/mtg_auth_01/ws-ticket").status_code == 401
    assert client.get("/api/meetings", headers={"X-Service-Token": "wrong"}).status_code == 401

    # Valid gateway token passes
    r_ok = client.get(
        "/api/meetings",
        headers={"X-Service-Token": svc_secret, "X-Org-Id": "org_alpha"},
    )
    assert r_ok.status_code == 200

    # Valid replay-protected HMAC signature passes; stale timestamp rejects 401
    ts = str(int(time.time()))
    sig = hmac.new(
        svc_secret.encode("utf-8"),
        f"{ts}.GET./api/meetings.org_alpha".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert (
        client.get(
            "/api/meetings",
            headers={
                "X-Org-Id": "org_alpha",
                "X-Service-Timestamp": ts,
                "X-Service-Signature": f"sha256={sig}",
            },
        ).status_code
        == 200
    )

    stale_ts = str(int(time.time()) - 900)
    stale_sig = hmac.new(
        svc_secret.encode("utf-8"),
        f"{stale_ts}.GET./api/meetings.org_alpha".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert (
        client.get(
            "/api/meetings",
            headers={
                "X-Org-Id": "org_alpha",
                "X-Service-Timestamp": stale_ts,
                "X-Service-Signature": f"sha256={stale_sig}",
            },
        ).status_code
        == 401
    )

    # JWT checks: valid HS256 passes; alg=none, expired, and X-Org-Id header spoof reject
    good_jwt = _make_hs256_jwt(
        {"sub": "u1", "org_id": "org_alpha", "role": "admin", "exp": time.time() + 120},
        jwt_secret,
    )
    assert client.get("/api/meetings", headers={"Authorization": f"Bearer {good_jwt}"}).status_code == 200
    assert (
        client.get(
            "/api/meetings",
            headers={"Authorization": f"Bearer {good_jwt}", "X-Org-Id": "org_beta"},
        ).status_code
        == 403
    )

    expired_jwt = _make_hs256_jwt(
        {"sub": "u1", "org_id": "org_alpha", "exp": time.time() - 120},
        jwt_secret,
    )
    assert client.get("/api/meetings", headers={"Authorization": f"Bearer {expired_jwt}"}).status_code == 401

    none_alg_jwt = _make_hs256_jwt(
        {"sub": "u1", "org_id": "org_alpha", "exp": time.time() + 120},
        jwt_secret,
        alg="none",
    )
    assert client.get("/api/meetings", headers={"Authorization": f"Bearer {none_alg_jwt}"}).status_code == 401


@pytest.mark.asyncio
async def test_multi_tenant_org_id_isolation_across_endpoints_and_diarization(monkeypatch, tmp_path):
    """Verify strict org_id isolation across meetings, directors, glossary, diarization matching, and pagination caps."""
    fake_db = _FakeDB()
    svc_secret = "tenant-test-secret-key-1234"
    monkeypatch.setattr(db_manager, "get_async_db", lambda: fake_db)
    monkeypatch.setattr(db_manager, "db", fake_db)
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", True)
    monkeypatch.setattr(settings, "SERVICE_AUTH_SECRET", svc_secret)
    monkeypatch.setattr(settings, "EXPORTS_DIR", tmp_path / "exports")

    h_alpha = {"X-Service-Token": svc_secret, "X-Org-Id": "org_alpha"}
    h_beta = {"X-Service-Token": svc_secret, "X-Org-Id": "org_beta"}

    # Org Alpha creates a meeting, a director (with embedding), and a glossary rule
    m_res = client.post("/api/meetings", json={"title": "Alpha Q4 Board"}, headers=h_alpha)
    assert m_res.status_code == 201
    mid_alpha = m_res.json()["_id"]
    fake_db["meetings"].docs[0]["raw_words"] = [
        {"word": "alphaterm", "start": 0.1, "end": 0.5, "confidence": 0.99}
    ]

    d_alpha_res = client.post(
        "/api/directors",
        json={"name": "Alpha MD", "designation": "MD", "voice_embedding": [0.1] * EMBEDDING_DIMENSION},
        headers=h_alpha,
    )
    assert d_alpha_res.status_code == 201
    did_alpha = d_alpha_res.json()["_id"]
    assert "voice_embedding" not in d_alpha_res.json()
    assert d_alpha_res.json()["has_voice_embedding"] is True

    g_alpha_res = client.post(
        "/api/glossary",
        json={"wrong_phrase": "alphaterm", "correct_term": "ALPHA-CORP", "category": "corporate"},
        headers=h_alpha,
    )
    assert g_alpha_res.status_code == 201
    gid_alpha = g_alpha_res.json()["_id"]

    # Org Beta cannot see, modify, diarize, export, or delete Org Alpha's resources
    assert client.get("/api/meetings", headers=h_beta).json() == []
    assert client.get(f"/api/meetings/{mid_alpha}", headers=h_beta).status_code == 404
    assert client.post(f"/api/meetings/{mid_alpha}/diarize", headers=h_beta).status_code == 404
    assert client.post(f"/api/meetings/{mid_alpha}/export", headers=h_beta).status_code == 404
    assert client.post(f"/api/meetings/{mid_alpha}/clear", headers=h_beta).status_code == 404
    assert client.post(f"/api/meetings/{mid_alpha}/ws-ticket", headers=h_beta).status_code == 404

    assert client.get("/api/directors", headers=h_beta).json() == []
    assert client.get(f"/api/directors/{did_alpha}", headers=h_beta).status_code == 404
    assert client.delete(f"/api/directors/{did_alpha}", headers=h_beta).status_code == 404

    assert client.get("/api/glossary", headers=h_beta).json() == []
    assert client.delete(f"/api/glossary/{gid_alpha}", headers=h_beta).status_code == 404

    # Pagination limit cap & lightweight projection (raw_words omitted on list)
    assert client.get("/api/meetings?limit=201", headers=h_alpha).status_code == 422
    alpha_list = client.get("/api/meetings?limit=50", headers=h_alpha).json()
    assert len(alpha_list) == 1
    assert alpha_list[0]["raw_words"] == []

    # Worker _load_directors_from_db and glossary corrector respect tenant boundaries
    await fake_db["directors"].insert_one(
        {"_id": ObjectId(), "org_id": "org_beta", "name": "Beta CFO", "is_active": True, "voice_embedding": [0.2] * EMBEDDING_DIMENSION}
    )
    worker = DiarizationWorker()
    beta_directors = await worker._load_directors_from_db(org_id="org_beta")
    assert [d["name"] for d in beta_directors] == ["Beta CFO"]

    corrector_beta = await load_glossary_corrector(fake_db, include_defaults=False, org_id="org_beta")
    assert corrector_beta.correct_text("alphaterm metric") == "alphaterm metric"
    corrector_alpha = await load_glossary_corrector(fake_db, include_defaults=False, org_id="org_alpha")
    assert corrector_alpha.correct_text("alphaterm metric") == "ALPHA-CORP metric"


def test_ws_ticket_cswsh_origin_meeting_id_regex_and_completed_overwrite_guard(monkeypatch, tmp_path):
    """Verify ephemeral WS tickets, replay lock, Origin validation, strict meeting_id, WAV path check, and finalized guard."""
    clear_ws_ticket_replay_cache()
    fake_db = _FakeDB()
    svc_secret = "ws-ticket-gateway-secret-32c"
    monkeypatch.setattr(db_manager, "get_async_db", lambda: fake_db)
    monkeypatch.setattr(db_manager, "db", fake_db)
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", True)
    monkeypatch.setattr(settings, "SERVICE_AUTH_SECRET", svc_secret)
    monkeypatch.setattr(settings, "AUDIO_TEMP_DIR", tmp_path)

    headers_alpha = {"X-Service-Token": svc_secret, "X-Org-Id": "org_alpha"}

    # 1. Path traversal / invalid meeting_id rejected strictly on WS, ticket issuance, REST, and WAV recorder
    with pytest.raises(ValueError, match="forbidden path"):
        AsyncWAVRecorder("..\\evil", output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Invalid meeting_id"):
        AsyncWAVRecorder("Board Q4 2026", output_dir=str(tmp_path))

    assert client.post("/api/meetings/bad%20id/ws-ticket", headers=headers_alpha).status_code == 400
    assert client.post("/api/meetings/ab/ws-ticket", headers=headers_alpha).status_code == 400
    assert client.get("/api/meetings/..secret", headers=headers_alpha).status_code == 400

    # 2. Without ticket/creds when REQUIRE_SERVICE_AUTH=True -> WS rejected before accept
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/meeting/mtg_ticket_01?provider=mock"):
            pass

    # 3. Mint ticket for mtg_ticket_01; mismatched meeting_id or untrusted CSWSH Origin rejects
    ticket_res = client.post("/api/meetings/mtg_ticket_01/ws-ticket", headers=headers_alpha)
    assert ticket_res.status_code == 200
    ticket = ticket_res.json()["ticket"]

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/meeting/other_meeting?ticket={ticket}&provider=mock"):
            pass

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/ws/meeting/mtg_ticket_01?ticket={ticket}&provider=mock",
            headers={"Origin": "https://evil-site.example"},
        ):
            pass

    # 4. Valid first ticket use + allowed Origin succeeds
    with client.websocket_connect(
        f"/ws/meeting/mtg_ticket_01?ticket={ticket}&provider=mock",
        headers={"Origin": "http://localhost:3000"},
    ) as ws:
        ws.send_text(json.dumps({"type": "ping", "ts": 123}))
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        ws.send_text(json.dumps({"type": "stop"}))
        stopped = ws.receive_json()
        assert stopped["type"] == "meeting_stopped"

    # 5. Replay attack with the same single-use ticket MUST fail
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/ws/meeting/mtg_ticket_01?ticket={ticket}&provider=mock",
            headers={"Origin": "http://localhost:3000"},
        ):
            pass

    # 6. Completed meeting overwrite block (`mtg_ticket_01` is now completed in fake_db!)
    completed_doc = next(d for d in fake_db["meetings"].docs if d["_id"] == "mtg_ticket_01")
    completed_doc["raw_words"] = [{"word": "FinalizedRecord", "start": 0.0, "end": 0.5}]
    assert client.post("/api/meetings/mtg_ticket_01/ws-ticket", headers=headers_alpha).status_code == 409

    # Even with backend service token directly, reset_transcript=True is refused on completed meetings
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/meeting/mtg_ticket_01?provider=mock&reset_transcript=true",
            headers=headers_alpha,
        ):
            pass
    assert completed_doc["raw_words"][0]["word"] == "FinalizedRecord"


@pytest.mark.asyncio
async def test_dos_bounds_ws_frame_timeout_bounded_queues_and_prod_lockdown(monkeypatch, tmp_path):
    """Verify WS frame limit, idle timeout, bounded pipeline queue, masked 500 errors, and prod route blocking."""
    fake_db = _FakeDB()
    svc_secret = "dos-prod-gateway-secret-16c"
    monkeypatch.setattr(db_manager, "get_async_db", lambda: fake_db)
    monkeypatch.setattr(db_manager, "db", fake_db)
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", False)
    monkeypatch.setattr(settings, "AUDIO_TEMP_DIR", tmp_path)

    # 1. Bounded stt_queue (500) handles overrun + enqueue_stt_stop without blocking
    pipeline = AudioStreamPipeline()
    await pipeline.initialize(meeting_id="mtg_queue_cap", output_dir=str(tmp_path))
    tone = (b"\x10\x20" * 480)  # 30ms @ 16kHz mono
    for _ in range(550):
        pipeline._enqueue_stt_bounded(tone)
    await pipeline.enqueue_stt_stop()
    assert pipeline.stt_queue.qsize() == 500
    await pipeline.stop()

    # 2. Oversized WebSocket binary frame triggers close (1009) + error message
    monkeypatch.setattr(settings, "MAX_WS_FRAME_BYTES", 1024)
    with client.websocket_connect("/ws/meeting/mtg_bigframe?provider=mock") as ws:
        ws.send_bytes(b"\x01" * 2048)
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1009

    # 3. WebSocket idle timeout cleanly closes stale connection (1001)
    monkeypatch.setattr(settings, "MAX_WS_FRAME_BYTES", 262144)
    monkeypatch.setattr(settings, "WS_IDLE_TIMEOUT_SEC", 0.05)
    with client.websocket_connect("/ws/meeting/mtg_idle?provider=mock") as ws:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1001

    # 4. Masked unexpected 500 error in /diarize (no raw secret/path leakage)
    wav_file = tmp_path / "meeting_mtg_crash.wav"
    wav_file.write_bytes(b"RIFF")
    await fake_db["meetings"].insert_one({"_id": "mtg_crash", "audio_path": str(wav_file), "raw_words": []})
    fake_worker = SimpleNamespace(
        diarize_audio=AsyncMock(side_effect=RuntimeError("/secret/internal/path leaked")),
        _last_init_error=None,
    )
    with patch("boardmeet_stt.api.routers.meetings.get_diarization_worker", return_value=fake_worker):
        r_500 = client.post("/api/meetings/mtg_crash/diarize")
    assert r_500.status_code == 500
    assert "/secret/internal/path" not in r_500.json()["detail"]
    assert "ref:" in r_500.json()["detail"]

    # 5. Production mode locks down Swagger docs & dev test bench while keeping /health 200
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", True)
    monkeypatch.setattr(settings, "SERVICE_AUTH_SECRET", svc_secret)
    monkeypatch.setattr(settings, "APP_ENV", "production")
    assert client.get("/health").status_code == 200
    for hidden_path in ("/docs", "/redoc", "/openapi.json", "/test-mic"):
        assert client.get(hidden_path).status_code == 404
    assert client.post("/api/test-bench/dsp-check").status_code == 404


@pytest.mark.asyncio
async def test_diarize_semaphore_limits_concurrent_executions(monkeypatch, tmp_path):
    """Verify /diarize enforces MAX_CONCURRENT_DIARIZATIONS=1 so Pyannote jobs cannot OOM host RAM."""
    import asyncio
    import boardmeet_stt.api.routers.meetings as meetings_router

    fake_db = _FakeDB()
    monkeypatch.setattr(db_manager, "get_async_db", lambda: fake_db)
    monkeypatch.setattr(settings, "REQUIRE_SERVICE_AUTH", False)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_DIARIZATIONS", 1)
    monkeypatch.setattr(meetings_router, "_DIARIZE_SEMAPHORE", None)

    wav1 = tmp_path / "meeting_mtg_sem_01.wav"
    wav2 = tmp_path / "meeting_mtg_sem_02.wav"
    wav1.write_bytes(b"RIFF")
    wav2.write_bytes(b"RIFF")
    await fake_db["meetings"].insert_one({"_id": "mtg_sem_01", "audio_path": str(wav1), "raw_words": []})
    await fake_db["meetings"].insert_one({"_id": "mtg_sem_02", "audio_path": str(wav2), "raw_words": []})

    active = 0
    max_active = 0

    async def slow_diarize(**kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return []

    fake_worker = SimpleNamespace(diarize_audio=slow_diarize, _last_init_error=None)
    with patch("boardmeet_stt.api.routers.meetings.get_diarization_worker", return_value=fake_worker):
        r1, r2 = await asyncio.gather(
            meetings_router.diarize_meeting(
                "mtg_sem_01",
                num_speakers=None,
                ctx=SimpleNamespace(org_id="default", explicit_org=False),
            ),
            meetings_router.diarize_meeting(
                "mtg_sem_02",
                num_speakers=None,
                ctx=SimpleNamespace(org_id="default", explicit_org=False),
            ),
        )

    assert r1["status"] == "completed"
    assert r2["status"] == "completed"
    assert max_active == 1


def test_optional_torch_fallback_allows_api_boot_and_mock_embedder_without_pytorch(monkeypatch):
    """Verify slim deployments without torch do not crash import/MockSpeakerEmbedder/worker init."""
    import numpy as np
    import boardmeet_stt.diarization.embedder as emb_mod
    import boardmeet_stt.diarization.worker as worker_mod

    monkeypatch.setattr(emb_mod, "torch", None)
    monkeypatch.setattr(worker_mod, "torch", None)

    t = np.linspace(0, 0.5, 8000, endpoint=False)
    pcm = (10000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16).tobytes()

    embedder = emb_mod.MockSpeakerEmbedder()
    vec = embedder.extract_from_pcm(pcm)
    assert len(vec) == EMBEDDING_DIMENSION

    with pytest.raises(RuntimeError, match="PyTorch"):
        emb_mod.get_speaker_embedder(provider="pyannote", hf_token="hf_dummy")

    worker = worker_mod.DiarizationWorker()
    worker.initialize_pipeline()
    assert worker._is_ready is False
    assert "PyTorch" in (worker._last_init_error or "")
