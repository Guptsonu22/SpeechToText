from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from boardmeet_stt.api.main import app
from boardmeet_stt.core.config import settings

client = TestClient(app)


class _AsyncCursor:
    def __init__(self, docs):
        self._docs = docs
        self._idx = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx >= len(self._docs):
            raise StopAsyncIteration
        item = deepcopy(self._docs[self._idx])
        self._idx += 1
        return item


class _InMemoryCollection:
    def __init__(self):
        self.docs = []

    def _matches(self, doc, query):
        for k, v in query.items():
            if doc.get(k) != v:
                return False
        return True

    def find(self, query=None):
        query = query or {}
        matched = [d for d in self.docs if self._matches(d, query)]
        return _AsyncCursor(matched)

    async def find_one(self, query):
        for d in self.docs:
            if self._matches(d, query):
                return deepcopy(d)
        return None

    async def find_one_and_update(self, query, update, return_document=None):
        for d in self.docs:
            if self._matches(d, query):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        d[k] = deepcopy(v)
                return deepcopy(d)
        return None


class _FakeAsyncDB:
    def __init__(self):
        self.collections = {
            "meetings": _InMemoryCollection(),
            "directors": _InMemoryCollection(),
            "glossary": _InMemoryCollection(),
        }

    def __getitem__(self, name):
        return self.collections[name]


def test_mom_export_end_to_end_glossary_and_downloads(tmp_path):
    """
    Verify POST /export builds MoM blocks from raw_words + speaker_segments,
    applies DB + default glossary non-destructively, persists exported_files,
    and serves real .docx (PK) and .pdf (%PDF-) downloads via GET /export/{format}.
    """
    fake_db = _FakeAsyncDB()
    fake_db["directors"].docs.append({
        "_id": "dir_1",
        "name": "Mr. Rajesh Deshmukh",
        "designation": "Managing Director",
        "is_active": True,
    })
    fake_db["glossary"].docs.append({
        "_id": "gl_1",
        "wrong_phrase": "blue bricks",
        "correct_term": "BlueBricks",
        "category": "corporate",
    })
    fake_db["meetings"].docs.append({
        "_id": "mtg_export_01",
        "title": "Q4 Board Financial Review",
        "status": "completed",
        "stt_provider": "mock",
        "raw_words": [
            {"word": "Our", "start": 0.2, "end": 0.4, "confidence": 0.98, "speaker": None},
            {"word": "ebita", "start": 0.5, "end": 0.9, "confidence": 0.95, "speaker": None},
            {"word": "at", "start": 1.0, "end": 1.1, "confidence": 0.99, "speaker": None},
            {"word": "blue", "start": 1.2, "end": 1.4, "confidence": 0.97, "speaker": None},
            {"word": "bricks", "start": 1.5, "end": 1.8, "confidence": 0.96, "speaker": None},
            {"word": "grew", "start": 1.9, "end": 2.3, "confidence": 0.98, "speaker": None},
        ],
        "speaker_segments": [
            {"speaker_id": "Mr. Rajesh Deshmukh", "start": 0.0, "end": 2.5, "confidence": 0.91},
        ],
        "diarized_transcript": [],
        "exported_files": {},
        "created_at": datetime(2026, 12, 3, 9, 30, tzinfo=timezone.utc),
    })

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch.object(settings, "EXPORTS_DIR", tmp_path),
    ):
        res = client.post("/api/meetings/mtg_export_01/export")
        assert res.status_code == 200
        body = res.json()
        assert body["meeting_id"] == "mtg_export_01"
        assert body["status"] == "completed"
        assert body["blocks_count"] == 1
        assert body["glossary_replacements"] == 2
        assert "docx" in body["exported_files"]
        assert "pdf" in body["exported_files"]
        assert body["download_urls"]["docx"] == "/api/meetings/mtg_export_01/export/docx"
        assert body["download_urls"]["pdf"] == "/api/meetings/mtg_export_01/export/pdf"

        stored = fake_db["meetings"].docs[0]
        assert stored["glossary_applied"] is True
        assert stored["exported_at"] is not None
        assert stored["diarized_transcript"][0]["text"] == "Our EBITDA at BlueBricks grew"
        assert stored["diarized_transcript"][0]["designation"] == "Managing Director"
        # raw_words must remain intact (non-destructive glossary)
        assert stored["raw_words"][1]["word"] == "ebita"

        # Download DOCX & verify PK zip header + security/no-store headers
        docx_res = client.get("/api/meetings/mtg_export_01/export/docx")
        assert docx_res.status_code == 200
        assert docx_res.content[:2] == b"PK"
        assert "officedocument.wordprocessingml.document" in docx_res.headers["content-type"]
        assert docx_res.headers.get("x-content-type-options") == "nosniff"
        assert docx_res.headers.get("x-frame-options") == "DENY"
        assert docx_res.headers.get("referrer-policy") == "no-referrer"
        assert "no-store" in docx_res.headers.get("cache-control", "")

        # Download PDF & verify %PDF- header + security/no-store headers
        pdf_res = client.get("/api/meetings/mtg_export_01/export/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.content[:5] == b"%PDF-"
        assert "application/pdf" in pdf_res.headers["content-type"]
        assert "no-store" in pdf_res.headers.get("cache-control", "")


def test_mom_export_edge_cases_and_security_guards(tmp_path):
    """Verify 503, 404, 400 empty transcript, 409 lock, 400 bad format, and 403 path-traversal guard."""
    # 503 when DB is disconnected
    with patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=None):
        assert client.post("/api/meetings/any_id/export").status_code == 503
        assert client.get("/api/meetings/any_id/export/pdf").status_code == 503

    outside_file = tmp_path / "outside_secret.pdf"
    outside_file.write_bytes(b"%PDF-1.4\nsecret")
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir()

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.extend([
        {
            "_id": "mtg_empty",
            "title": "Empty Meeting",
            "status": "completed",
            "raw_words": [],
            "speaker_segments": [],
            "diarized_transcript": [],
            "exported_files": {},
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "mtg_locked",
            "title": "Locked Meeting",
            "status": "processing",
            "diarization_locked_at": datetime.now(timezone.utc),
            "raw_words": [],
            "diarized_transcript": [],
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "mtg_traversal",
            "title": "Traversal Test",
            "status": "completed",
            "exported_files": {"pdf": str(outside_file)},
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "mtg_docx_only",
            "title": "Docx Only",
            "status": "completed",
            "diarized_transcript": [
                {
                    "speaker_name": "Mr. A",
                    "designation": "CFO",
                    "start_time": "00:00",
                    "end_time": "00:05",
                    "text": "ebita looks strong",
                    "words": [],
                }
            ],
            "exported_files": {},
            "created_at": datetime.now(timezone.utc),
        },
    ])

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch.object(settings, "EXPORTS_DIR", exports_dir),
    ):
        # 404 missing meeting
        assert client.post("/api/meetings/does_not_exist/export").status_code == 404
        assert client.get("/api/meetings/does_not_exist/export/pdf").status_code == 404

        # 400 unsupported format
        assert client.post("/api/meetings/mtg_docx_only/export?format=txt").status_code == 400
        assert client.get("/api/meetings/mtg_docx_only/export/txt").status_code == 400

        # 400 empty transcript
        r_empty = client.post("/api/meetings/mtg_empty/export")
        assert r_empty.status_code == 400
        assert "No transcript available" in r_empty.json()["detail"]

        # 409 active diarization lock
        assert client.post("/api/meetings/mtg_locked/export").status_code == 409

        # 403 path traversal guard on GET download
        assert client.get("/api/meetings/mtg_traversal/export/pdf").status_code == 403

        # Export docx only, then GET pdf returns 404
        r_docx_only = client.post("/api/meetings/mtg_docx_only/export?format=docx&apply_glossary=false")
        assert r_docx_only.status_code == 200
        assert "docx" in r_docx_only.json()["exported_files"]
        assert "pdf" not in r_docx_only.json()["exported_files"]
        assert fake_db["meetings"].docs[3]["diarized_transcript"][0]["text"] == "ebita looks strong"
        assert client.get("/api/meetings/mtg_docx_only/export/pdf").status_code == 404


def test_mic_test_ui_contains_phase_4_glossary_and_mom_export_controls():
    """Verify /test-mic serves Phase 4 Glossary CRUD and MoM Export/Download UI controls."""
    res = client.get("/test-mic")
    assert res.status_code == 200
    html = res.text
    assert "Phase 4: Corporate &amp; Banking Glossary" in html
    assert "seedGlossaryRules()" in html
    assert "addGlossaryRule()" in html
    assert "deleteGlossaryRule(" in html
    assert "Phase 4: MoM Export &amp; Download" in html
    assert "exportMeetingMoM()" in html
    assert "Apply Glossary &amp; Export MoM (.DOCX + .PDF)" in html
    assert "Download Word (.DOCX)" in html
    assert "Download PDF (.PDF)" in html


def test_mom_export_auto_wipe_deletes_temp_wav_and_sets_wiped_at(tmp_path):
    """Verify CLEANUP_AUTO_WIPE=True deletes temp WAV inside AUDIO_TEMP_DIR after export."""
    temp_audio_dir = tmp_path / "temp_audio"
    temp_audio_dir.mkdir()
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir()
    temp_wav = temp_audio_dir / "mtg_wipe_01.wav"
    temp_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_wipe_01",
        "title": "Auto Wipe Test",
        "status": "completed",
        "audio_path": str(temp_wav),
        "diarized_transcript": [
            {
                "speaker_name": "Mr. Rajesh",
                "designation": "MD",
                "start_time": "00:00",
                "end_time": "00:04",
                "text": "ebita is healthy",
                "words": [],
            }
        ],
        "exported_files": {},
        "created_at": datetime.now(timezone.utc),
    })

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch.object(settings, "EXPORTS_DIR", exports_dir),
        patch.object(settings, "AUDIO_TEMP_DIR", temp_audio_dir),
        patch.object(settings, "CLEANUP_AUTO_WIPE", True),
    ):
        res = client.post("/api/meetings/mtg_wipe_01/export?format=docx")
        assert res.status_code == 200
        assert res.json()["audio_wiped"] is True
        assert not temp_wav.exists()
        stored = fake_db["meetings"].docs[0]
        assert stored["audio_path"] is None
        assert stored["audio_wiped_at"] is not None
    assert "fonts-noto-core" in Path("docker/Dockerfile.api").read_text(encoding="utf-8")


def test_mom_export_post_diarize_enrichment_raw_fallback_and_disk_404(tmp_path):
    """
    Verify post-diarize block designation normalization, raw_words-only export without speaker_segments,
    URL-safe download_urls for special meeting IDs, and 404 when exported file is deleted on disk.
    """
    fake_db = _FakeAsyncDB()
    fake_db["directors"].docs.append({
        "_id": "dir_md",
        "name": "Mr. Rajesh Deshmukh",
        "designation": "Managing Director & CEO",
        "is_active": True,
    })
    fake_db["meetings"].docs.extend([
        {
            "_id": "mtg_post_diarize",
            "title": "Post Diarize Consistency",
            "status": "completed",
            "speaker_segments": [
                {"speaker_id": "Mr. Rajesh Deshmukh (MD)", "start": 0.0, "end": 4.0, "confidence": 0.93},
            ],
            "diarized_transcript": [
                {
                    "speaker_name": "Mr. Rajesh Deshmukh (MD)",
                    "designation": "MD",
                    "start_time": "00:00",
                    "end_time": "00:04",
                    "text": "Our ebita improved and kasa grew.",
                    "words": [],
                }
            ],
            "exported_files": {},
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "Board Q4 2026",
            "title": "Raw Words Before Diarization",
            "status": "completed",
            "raw_words": [
                {"word": "Reviewing", "start": 0.1, "end": 0.5, "confidence": 0.98},
                {"word": "npa", "start": 0.6, "end": 1.0, "confidence": 0.96},
                {"word": "metrics", "start": 1.1, "end": 1.5, "confidence": 0.99},
            ],
            "speaker_segments": [],
            "diarized_transcript": [],
            "exported_files": {},
            "created_at": datetime.now(timezone.utc),
        },
    ])

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch.object(settings, "EXPORTS_DIR", tmp_path),
    ):
        # 1. Post-diarize export upgrades abbreviated "(MD)" to full DB designation and cleans speaker_name
        r1 = client.post("/api/meetings/mtg_post_diarize/export")
        assert r1.status_code == 200
        stored_post = fake_db["meetings"].docs[0]
        assert stored_post["diarized_transcript"][0]["speaker_name"] == "Mr. Rajesh Deshmukh"
        assert stored_post["diarized_transcript"][0]["designation"] == "Managing Director & CEO"
        assert stored_post["diarized_transcript"][0]["text"] == "Our EBITDA improved and CASA grew."

        # 2. Missing-on-disk exported file returns 404 on GET download
        exported_pdf = Path(r1.json()["exported_files"]["pdf"])
        exported_pdf.unlink()
        assert client.get("/api/meetings/mtg_post_diarize/export/pdf").status_code == 404

        # 3. Raw words export succeeds even before diarization + spaces in meeting_id yield quoted URLs
        r2 = client.post("/api/meetings/Board%20Q4%202026/export?format=pdf")
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["download_urls"]["pdf"] == "/api/meetings/Board%20Q4%202026/export/pdf"
        assert fake_db["meetings"].docs[1]["diarized_transcript"][0]["text"] == "Reviewing NPA metrics"
        r_dl = client.get(body2["download_urls"]["pdf"])
        assert r_dl.status_code == 200
        assert r_dl.content[:5] == b"%PDF-"
