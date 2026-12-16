from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from boardmeet_stt.api.main import app
from boardmeet_stt.diarization.embedder import MockSpeakerEmbedder
from boardmeet_stt.diarization.worker import DiarizationWorker, get_diarization_worker
from boardmeet_stt.schemas.schemas import SpeakerSegment

client = TestClient(app)


@dataclass
class _FakeSegment:
    start: float
    end: float


class _FakeAnnotation:
    def __init__(self, tracks, overlaps=None):
        self._tracks = tracks
        self._overlaps = overlaps or []

    def itertracks(self, yield_label=False):
        if yield_label:
            return [(seg, f"t{i}", label) for i, (seg, label) in enumerate(self._tracks)]
        return [seg for seg, _ in self._tracks]

    def get_overlap(self):
        return self._overlaps


class _FakeDiarizeOutput:
    def __init__(self, annotation):
        self.speaker_diarization = annotation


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
            if isinstance(v, dict):
                if "$ne" in v and doc.get(k) == v["$ne"]:
                    return False
                if "$exists" in v:
                    exists = k in doc
                    if exists != bool(v["$exists"]):
                        return False
            elif doc.get(k) != v:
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
                if "$unset" in update:
                    for k in update["$unset"].keys():
                        d.pop(k, None)
                return deepcopy(d)
        return None


class _FakeAsyncDB:
    def __init__(self):
        self.collections = {
            "meetings": _InMemoryCollection(),
            "directors": _InMemoryCollection(),
        }

    def __getitem__(self, name):
        return self.collections[name]


def _sine_pcm(freq_hz: float, duration_s: float, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    samples = (12000.0 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.int16)
    return samples.tobytes()


def _write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


@pytest.mark.asyncio
async def test_diarize_audio_5_stages_overlap_exclusion_director_match_and_smoothing(tmp_path):
    """Verify DiarizationWorker excludes overlaps, matches enrolled directors, drops <0.25s, and merges <0.30s gaps."""
    # Build 8s audio: 0-4s @ 220Hz (Director A), 4-5s @ 880Hz (overlap region), 5-8s @ 660Hz (Unknown speaker)
    pcm = (
        _sine_pcm(220.0, 4.0)
        + _sine_pcm(880.0, 1.0)
        + _sine_pcm(660.0, 3.0)
    )
    wav_path = tmp_path / "meeting_test.wav"
    _write_wav(wav_path, pcm)

    embedder = MockSpeakerEmbedder()
    director_a_vec = embedder.extract_from_pcm(_sine_pcm(220.0, 2.0))
    directors = [
        {
            "_id": "dir_1",
            "name": "Mr. Rajesh Deshmukh",
            "designation": "MD",
            "is_active": True,
            "voice_embedding": director_a_vec,
        }
    ]

    # Tracks:
    # - SPEAKER_00: 0.0-1.8s, 2.0-3.8s (gap 0.20s < 0.30s -> should merge!), plus 4.0-5.0s (overlapped)
    # - SPEAKER_00 tiny cough: 3.9-4.0s (0.10s < 0.25s -> should be dropped!)
    # - SPEAKER_01: 4.0-5.0s (overlapped), 5.2-7.8s (clean solo @ 660Hz -> Unidentified)
    annotation = _FakeAnnotation(
        tracks=[
            (_FakeSegment(0.0, 1.8), "SPEAKER_00"),
            (_FakeSegment(2.0, 3.8), "SPEAKER_00"),
            (_FakeSegment(3.85, 3.98), "SPEAKER_00"),  # < 0.25s artifact
            (_FakeSegment(4.0, 5.0), "SPEAKER_00"),
            (_FakeSegment(4.0, 5.0), "SPEAKER_01"),
            (_FakeSegment(5.2, 7.8), "SPEAKER_01"),
        ],
        overlaps=[_FakeSegment(4.0, 5.0)],
    )

    worker = DiarizationWorker()
    worker._is_ready = True
    worker._pipeline = lambda _audio_input: _FakeDiarizeOutput(annotation)

    with patch.dict(os.environ, {"TESTING": "1"}):
        segments = await worker.diarize_audio(str(wav_path), directors=directors)

    assert len(segments) == 2
    # First merged segment for Mr. Rajesh Deshmukh (MD) covers 0.0 -> 5.0 (0.2s gaps merged, <0.25s artifact dropped)
    assert segments[0].speaker_id == "Mr. Rajesh Deshmukh (MD)"
    assert segments[0].start == 0.0
    assert segments[0].end == 5.0
    assert segments[0].confidence >= 0.75

    # SPEAKER_01 should remain Unidentified Speaker (SPEAKER_01)
    assert segments[1].speaker_id == "Unidentified Speaker (SPEAKER_01)"
    assert segments[1].start == 4.0
    assert segments[1].end == 7.8


@pytest.mark.asyncio
async def test_standalone_worker_atomic_claim_and_completion(tmp_path):
    """Verify DiarizationWorker.process_next_pending_meeting claims processing jobs atomically via Motor."""
    wav_path = tmp_path / "meeting_job_01.wav"
    _write_wav(wav_path, _sine_pcm(240.0, 2.0))

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_job_01",
        "title": "Q3 Board Review",
        "status": "processing",
        "audio_path": str(wav_path),
        "raw_words": [
            {"word": "Namaskar", "start": 0.2, "end": 0.8, "confidence": 0.99, "speaker": None},
            {"word": "directors", "start": 0.9, "end": 1.5, "confidence": 0.98, "speaker": None},
        ],
        "diarized_transcript": [],
        "created_at": datetime.now(timezone.utc),
    })

    worker = DiarizationWorker()

    async def _fake_diarize(audio_file_path, directors=None):
        return [
            SpeakerSegment(
                speaker_id="Mr. Rajesh Deshmukh (MD)",
                start=0.0,
                end=2.0,
                confidence=0.91,
            )
        ]

    with (
        patch("boardmeet_stt.diarization.worker.db_manager.get_async_db", return_value=fake_db),
        patch.object(worker, "diarize_audio", side_effect=_fake_diarize),
    ):
        claimed_id = await worker.process_next_pending_meeting()

    assert claimed_id == "mtg_job_01"
    updated = fake_db["meetings"].docs[0]
    assert updated["status"] == "completed"
    assert "diarization_locked_at" not in updated
    assert all(w["speaker"] == "Mr. Rajesh Deshmukh (MD)" for w in updated["raw_words"])
    assert len(updated["diarized_transcript"]) == 1
    assert updated["diarized_transcript"][0]["text"] == "Namaskar directors"


def test_diarize_and_speakers_endpoints(tmp_path):
    """Verify POST /api/meetings/{id}/diarize, GET /api/meetings/{id}/speakers, and error guards."""
    wav_path = tmp_path / "meeting_api_01.wav"
    _write_wav(wav_path, _sine_pcm(220.0, 4.0))

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.extend([
        {
            "_id": "mtg_api_01",
            "title": "Board Audit",
            "status": "completed",
            "stt_provider": "mock",
            "audio_path": str(wav_path),
            "raw_words": [
                {"word": "EBITDA", "start": 0.3, "end": 0.9, "confidence": 0.97, "speaker": None},
                {"word": "grew", "start": 1.0, "end": 1.4, "confidence": 0.95, "speaker": None},
                {"word": "strongly", "start": 2.3, "end": 3.0, "confidence": 0.96, "speaker": None},
            ],
            "diarized_transcript": [],
            "exported_files": {},
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "mtg_no_audio",
            "title": "No Audio",
            "status": "scheduled",
            "audio_path": None,
            "raw_words": [],
            "created_at": datetime.now(timezone.utc),
        },
    ])

    async def _fake_diarize(_self, audio_file_path, directors=None):
        return [
            SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=1.8, confidence=0.89),
            SpeakerSegment(speaker_id="Mrs. Priya Sharma (CFO)", start=2.0, end=3.8, confidence=0.92),
        ]

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch("boardmeet_stt.api.routers.meetings.DiarizationWorker.diarize_audio", new=_fake_diarize),
    ):
        # 404 on unknown meeting
        r_missing = client.post("/api/meetings/unknown_id/diarize")
        assert r_missing.status_code == 404

        # 400 on meeting without audio_path
        r_no_audio = client.post("/api/meetings/mtg_no_audio/diarize")
        assert r_no_audio.status_code == 400

        # 200 on valid meeting
        r_diarize = client.post("/api/meetings/mtg_api_01/diarize")
        assert r_diarize.status_code == 200
        body = r_diarize.json()
        assert body["status"] == "completed"
        assert body["speaker_segments_count"] == 2
        assert body["diarized_blocks_count"] == 2
        assert body["diarized_transcript"][0]["speaker_name"] == "Mr. Rajesh Deshmukh (MD)"
        assert body["diarized_transcript"][0]["text"] == "EBITDA grew"
        assert body["diarized_transcript"][1]["speaker_name"] == "Mrs. Priya Sharma (CFO)"
        assert body["diarized_transcript"][1]["text"] == "strongly"

        # Verify GET /speakers summary
        r_speakers = client.get("/api/meetings/mtg_api_01/speakers")
        assert r_speakers.status_code == 200
        sp_body = r_speakers.json()
        assert len(sp_body["speakers"]) == 2
        assert sp_body["speakers"][0]["talk_time_sec"] == 1.8
        assert sp_body["speakers"][0]["turns_count"] == 1

        # Verify GET /api/meetings/{id} includes populated raw_words[*].speaker & speaker_segments
        r_get = client.get("/api/meetings/mtg_api_01")
        assert r_get.status_code == 200
        mtg = r_get.json()
        assert len(mtg["speaker_segments"]) == 2
        assert mtg["raw_words"][0]["speaker"] == "Mr. Rajesh Deshmukh (MD)"
        assert mtg["raw_words"][2]["speaker"] == "Mrs. Priya Sharma (CFO)"


def test_mic_test_ui_contains_phase_3_enrollment_and_diarization_controls():
    """Verify /test-mic serves both the Phase 3.2 Enrollment Card and Phase 3 Diarization trigger."""
    res = client.get("/test-mic")
    assert res.status_code == 200
    html = res.text
    assert "Phase 3.2: Director Voice Enrollment" in html
    assert "recordEnrollSample(6)" in html
    assert "runDiarization()" in html
    assert "Run Speaker Diarization (Phase 3)" in html


@pytest.mark.asyncio
async def test_short_turn_fallback_matching_and_singleton_cache(tmp_path):
    """Verify short non-overlapping turns (<0.80s, >=0.25s) fallback matches enrolled directors cleanly."""
    wav_path = tmp_path / "meeting_short_turns.wav"
    pcm = _sine_pcm(260.0, 2.0)
    _write_wav(wav_path, pcm)

    embedder = MockSpeakerEmbedder()
    dir_vec = embedder.extract_from_pcm(_sine_pcm(260.0, 1.5))
    directors = [
        {"_id": "d_short", "name": "Dr. Amit Patil", "designation": "ED", "is_active": True, "voice_embedding": dir_vec}
    ]

    # Single short 0.55s turn (< 0.80s primary threshold, >= 0.25s fallback threshold)
    annotation = _FakeAnnotation(tracks=[(_FakeSegment(0.2, 0.75), "SPEAKER_00")], overlaps=[])
    worker = DiarizationWorker()
    worker._is_ready = True
    worker._pipeline = lambda _audio_input: _FakeDiarizeOutput(annotation)

    with patch.dict(os.environ, {"TESTING": "1"}):
        segments = await worker.diarize_audio(str(wav_path), directors=directors)

    assert len(segments) == 1
    assert segments[0].speaker_id == "Dr. Amit Patil (ED)"
    assert segments[0].confidence >= 0.75
    assert get_diarization_worker() is get_diarization_worker()


def test_diarize_endpoint_lock_conflict_409_and_unavailable_503(tmp_path):
    """Verify POST /diarize rejects concurrent locked meetings (409) and unavailable model errors (503)."""
    wav_path = tmp_path / "meeting_lock.wav"
    _write_wav(wav_path, _sine_pcm(220.0, 2.0))

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.extend([
        {
            "_id": "mtg_locked",
            "title": "Locked Meeting",
            "status": "processing",
            "audio_path": str(wav_path),
            "diarization_locked_at": datetime.now(timezone.utc),
            "raw_words": [],
            "created_at": datetime.now(timezone.utc),
        },
        {
            "_id": "mtg_init_err",
            "title": "Init Error Meeting",
            "status": "completed",
            "audio_path": str(wav_path),
            "raw_words": [],
            "created_at": datetime.now(timezone.utc),
        },
    ])

    fake_worker = DiarizationWorker()
    fake_worker._is_ready = False
    fake_worker._last_init_error = "GatedRepoError: accept community-1 license"

    async def _empty_diarize(audio_file_path, directors=None):
        return []

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch("boardmeet_stt.api.routers.meetings.get_diarization_worker", return_value=fake_worker),
        patch.object(fake_worker, "diarize_audio", side_effect=_empty_diarize),
    ):
        r_409 = client.post("/api/meetings/mtg_locked/diarize")
        assert r_409.status_code == 409

        r_503 = client.post("/api/meetings/mtg_init_err/diarize")
        assert r_503.status_code == 503
        assert "community-1" in r_503.json()["detail"]
        # Lock released cleanly on failure
        err_doc = next(d for d in fake_db["meetings"].docs if d["_id"] == "mtg_init_err")
        assert "diarization_locked_at" not in err_doc
        assert err_doc["status"] == "failed"


@pytest.mark.asyncio
async def test_worker_merge_preserves_outer_end_and_missing_wav_marks_failed(tmp_path):
    """Nested same-speaker segment merge preserves max end, and missing WAV in standalone worker fails cleanly."""
    worker = DiarizationWorker()
    merged = worker._merge_consecutive_segments([
        SpeakerSegment(speaker_id="Dr. Patil (ED)", start=0.0, end=5.0, confidence=0.80),
        SpeakerSegment(speaker_id="Dr. Patil (ED)", start=3.0, end=4.0, confidence=0.92),
    ])
    assert len(merged) == 1
    assert merged[0].start == 0.0
    assert merged[0].end == 5.0
    assert merged[0].confidence == 0.92

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_missing_wav",
        "title": "Missing WAV Job",
        "status": "processing",
        "audio_path": str(tmp_path / "gone.wav"),
        "raw_words": [],
        "created_at": datetime.now(timezone.utc),
    })

    with patch("boardmeet_stt.diarization.worker.db_manager.get_async_db", return_value=fake_db):
        res = await worker.process_next_pending_meeting()

    assert res is None
    doc = fake_db["meetings"].docs[0]
    assert doc["status"] == "failed"
    assert "diarization_locked_at" not in doc
    assert "not found" in doc["diarization_error"].lower()


def test_diarize_endpoint_releases_lock_if_post_merge_fails(tmp_path):
    """If post-diarization word parsing/merge fails, POST /diarize must release diarization_locked_at."""
    wav_path = tmp_path / "meeting_corrupt.wav"
    _write_wav(wav_path, _sine_pcm(220.0, 2.0))

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_corrupt_words",
        "title": "Corrupt Words",
        "status": "completed",
        "audio_path": str(wav_path),
        "raw_words": [{"word": "ok", "start": -5.0, "end": 1.0}],  # Negative start violates WordTimestamp schema
        "created_at": datetime.now(timezone.utc),
    })

    fake_worker = DiarizationWorker()
    fake_worker._is_ready = True

    async def _ok_diarize(audio_file_path, directors=None):
        return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=2.0, confidence=0.85)]

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch("boardmeet_stt.api.routers.meetings.get_diarization_worker", return_value=fake_worker),
        patch.object(fake_worker, "diarize_audio", side_effect=_ok_diarize),
    ):
        r_err = client.post("/api/meetings/mtg_corrupt_words/diarize")
        assert r_err.status_code == 500

    doc = fake_db["meetings"].docs[0]
    assert doc["status"] == "failed"
    assert "diarization_locked_at" not in doc


@pytest.mark.asyncio
async def test_ensure_meeting_document_resets_or_preserves_transcript():
    """Verify ensure_meeting_document wipes stale history on fresh session unless reset_transcript=False."""
    from boardmeet_stt.core.db import MongoDBManager

    stored_doc = {
        "_id": "board_demo_01",
        "title": "Board Demo",
        "raw_words": [{"word": "Yesterday", "start": 0.5, "end": 1.0}],
        "speaker_segments": [{"speaker_id": "Old", "start": 0.5, "end": 1.0}],
        "diarized_transcript": [{"speaker_name": "Old", "text": "Yesterday"}],
        "exported_files": {"docx": "old.docx"},
        "audio_path": "old.wav",
        "diarization_locked_at": datetime.now(timezone.utc),
    }

    class _RecordingMeetingsCol:
        async def update_one(self, query, update, upsert=False):
            # Ensure MongoDB update operators never place identical keys in $set and $setOnInsert
            set_keys = set(update.get("$set", {}).keys())
            soi_keys = set(update.get("$setOnInsert", {}).keys())
            assert not (set_keys & soi_keys)
            for k, v in update.get("$set", {}).items():
                stored_doc[k] = deepcopy(v)
            for k in update.get("$unset", {}).keys():
                stored_doc.pop(k, None)

    class _TinyDB:
        def __getitem__(self, name):
            return _RecordingMeetingsCol()

    mgr = MongoDBManager()
    mgr.db = _TinyDB()

    ok_preserve = await mgr.ensure_meeting_document("board_demo_01", stt_provider="sarvam_ws", reset_transcript=False)
    assert ok_preserve is True
    assert len(stored_doc["raw_words"]) == 1

    ok_reset = await mgr.ensure_meeting_document("board_demo_01", stt_provider="sarvam_ws", reset_transcript=True)
    assert ok_reset is True
    assert stored_doc["raw_words"] == []
    assert stored_doc["speaker_segments"] == []
    assert stored_doc["diarized_transcript"] == []
    assert stored_doc["exported_files"] == {}
    assert stored_doc["audio_path"] is None
    assert "diarization_locked_at" not in stored_doc


def test_clear_and_delete_transcript_endpoints_and_ui_controls(tmp_path, monkeypatch):
    """Verify POST /{id}/clear, DELETE /{id}/transcript, file deletion guardrails, and /test-mic UI controls."""
    from boardmeet_stt.core.config import settings

    wav_in_root = tmp_path / "audio" / "meeting_mtg_clr.wav"
    wav_in_root.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(wav_in_root, _sine_pcm(200.0, 1.0))

    outside_file = tmp_path / "do_not_delete.wav"
    _write_wav(outside_file, _sine_pcm(200.0, 1.0))

    monkeypatch.setattr(settings, "AUDIO_TEMP_DIR", wav_in_root.parent)
    monkeypatch.setattr(settings, "EXPORTS_DIR", tmp_path / "exports")

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_clr",
        "title": "Clearable Meeting",
        "status": "completed",
        "audio_path": str(wav_in_root),
        "raw_words": [{"word": "Old", "start": 0.1, "end": 0.4}],
        "speaker_segments": [{"speaker_id": "Old", "start": 0.1, "end": 0.4}],
        "diarized_transcript": [{"speaker_name": "Old", "text": "Old"}],
        "exported_files": {"outside": str(outside_file)},
        "created_at": datetime.now(timezone.utc),
    })

    with patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db):
        assert client.post("/api/meetings/does_not_exist/clear").status_code == 404

        r_clr = client.post("/api/meetings/mtg_clr/clear")
        assert r_clr.status_code == 200
        assert r_clr.json()["cleared"] is True
        doc = fake_db["meetings"].docs[0]
        assert doc["raw_words"] == []
        assert doc["diarized_transcript"] == []
        assert wav_in_root.exists()  # Kept when delete_files=False

        # Now clear with delete_files=True via DELETE /transcript alias
        r_del = client.delete("/api/meetings/mtg_clr/transcript?delete_files=true")
        assert r_del.status_code == 200
        assert str(wav_in_root.resolve()) in r_del.json()["deleted_files"]
        assert not wav_in_root.exists()
        assert outside_file.exists()  # Path traversal outside root must never be deleted

        # 409 Conflict when locked
        doc["diarization_locked_at"] = datetime.now(timezone.utc)
        assert client.post("/api/meetings/mtg_clr/clear").status_code == 409

    # Check UI page renders new clear/delete/speaker controls
    ui_html = client.get("/test-mic").text
    assert "clearMeetingTranscript" in ui_html
    assert "deleteDirectorProfile" in ui_html
    assert "resetDirectorVoice" in ui_html
    assert "expectedSpeakersSelect" in ui_html


@pytest.mark.asyncio
async def test_worker_pass3_overlap_trimming_turn_refinement_and_adaptive_threshold(tmp_path):
    """Verify Pass 3 overlap trimming, Stage 4.5 mixed-cluster turn resolution, and embedder thresholds."""
    from boardmeet_stt.diarization.embedder import PyannoteSpeakerEmbedder, resolve_similarity_threshold
    from boardmeet_stt.core.config import settings

    # 1. Calibrated threshold selection
    assert resolve_similarity_threshold(MockSpeakerEmbedder()) == settings.COSINE_SIMILARITY_THRESHOLD
    assert resolve_similarity_threshold(PyannoteSpeakerEmbedder(hf_token="hf_test")) == settings.PYANNOTE_SIMILARITY_THRESHOLD
    assert resolve_similarity_threshold(PyannoteSpeakerEmbedder(hf_token="hf_test"), explicit_threshold=0.62) == 0.62

    # 2. Mixed acoustic cluster (SPEAKER_00 has Turn A @140Hz and Turn B @340Hz) + overlapped SPEAKER_01
    embedder = MockSpeakerEmbedder()
    pcm_a = _sine_pcm(140.0, 2.0)
    pcm_b = _sine_pcm(340.0, 2.0)
    pcm_c = _sine_pcm(620.0, 3.5)

    wav_path = tmp_path / "meeting_mixed.wav"
    _write_wav(wav_path, pcm_a + pcm_b + pcm_c)

    directors = [
        {"name": "Dir Alpha", "designation": "MD", "voice_embedding": embedder.extract_from_pcm(pcm_a)},
        {"name": "Dir Beta", "designation": "CFO", "voice_embedding": embedder.extract_from_pcm(pcm_b)},
        {"name": "Dir Gamma", "designation": "CS", "voice_embedding": embedder.extract_from_pcm(pcm_c)},
    ]

    # SPEAKER_00 merges 0..2s (Alpha) and 2..4s (Beta);
    # SPEAKER_01 spans 4.0..7.5s with 4.0..6.0s (>50%) marked overlapped so Pass 3 trims to clean 6.0..7.5s!
    ann = _FakeAnnotation(
        tracks=[
            (_FakeSegment(0.0, 2.0), "SPEAKER_00"),
            (_FakeSegment(2.0, 4.0), "SPEAKER_00"),
            (_FakeSegment(4.0, 7.5), "SPEAKER_01"),
        ],
        overlaps=[_FakeSegment(4.0, 6.0)],
    )

    worker = DiarizationWorker()
    worker._is_ready = True
    worker._pipeline = lambda _audio: ann

    with patch("boardmeet_stt.diarization.worker.get_speaker_embedder", return_value=embedder):
        segments = await worker.diarize_audio(str(wav_path), directors=directors)

    speakers = [s.speaker_id for s in segments]
    assert "Dir Alpha (MD)" in speakers
    assert "Dir Beta (CFO)" in speakers
    # SPEAKER_01 recovered from trimmed overlap span [6.0, 7.5] and identified as Dir Gamma
    gamma_segs = [s for s in segments if s.speaker_id == "Dir Gamma (CS)"]
    assert len(gamma_segs) == 1
    assert gamma_segs[0].confidence >= 0.75


def test_diarize_endpoint_forwards_num_speakers_hint(tmp_path):
    """Verify POST /{id}/diarize forwards explicit ?num_speakers hint only when provided."""
    wav_path = tmp_path / "meeting_hint.wav"
    _write_wav(wav_path, _sine_pcm(200.0, 2.0))

    fake_db = _FakeAsyncDB()
    fake_db["meetings"].docs.append({
        "_id": "mtg_hint",
        "title": "Speaker Hint Test",
        "status": "completed",
        "audio_path": str(wav_path),
        "raw_words": [{"word": "Hello", "start": 0.1, "end": 0.8}],
        "created_at": datetime.now(timezone.utc),
    })

    seen_calls = []
    fake_worker = DiarizationWorker()
    fake_worker._is_ready = True

    async def _capturing_diarize(audio_file_path, **kwargs):
        seen_calls.append(kwargs)
        return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=2.0, confidence=0.8)]

    with (
        patch("boardmeet_stt.api.routers.meetings.db_manager.get_async_db", return_value=fake_db),
        patch("boardmeet_stt.api.routers.meetings.get_diarization_worker", return_value=fake_worker),
        patch.object(fake_worker, "diarize_audio", side_effect=_capturing_diarize),
    ):
        res_default = client.post("/api/meetings/mtg_hint/diarize")
        assert res_default.status_code == 200
        assert seen_calls[-1] == {}

        res_hint = client.post("/api/meetings/mtg_hint/diarize?num_speakers=2")
        assert res_hint.status_code == 200
        assert seen_calls[-1] == {"num_speakers": 2}

        res_range = client.post("/api/meetings/mtg_hint/diarize?min_speakers=1&max_speakers=4")
        assert res_range.status_code == 200
        assert seen_calls[-1] == {"min_speakers": 1, "max_speakers": 4}

        res_bad_range = client.post("/api/meetings/mtg_hint/diarize?min_speakers=5&max_speakers=2")
        assert res_bad_range.status_code == 400
        assert "min_speakers" in res_bad_range.json()["detail"]


def test_cluster_and_pooled_embedding_skip_nan_brief_slices():
    """Verify brief/NaN-throwing slices do not abort valid longer slices in worker or embedder pooling."""
    import torch

    base = MockSpeakerEmbedder()
    short_pcm = _sine_pcm(240.0, 0.30)
    long_pcm = _sine_pcm(240.0, 1.50)

    calls = {"count": 0}
    orig_extract_tensor = base.extract_from_tensor

    class _NaNOnBriefEmbedder(MockSpeakerEmbedder):
        def extract_from_tensor(self, audio_dict):
            calls["count"] += 1
            if audio_dict["waveform"].shape[-1] < int(0.5 * 16000):
                raise ValueError("Embedding vector contains NaN or Inf values.")
            return orig_extract_tensor(audio_dict)

    flaky_embedder = _NaNOnBriefEmbedder()
    pooled = flaky_embedder.extract_pooled_from_chunks([short_pcm, long_pcm])
    assert len(pooled) == 512

    worker = DiarizationWorker()
    wf_short = torch.from_numpy(np.frombuffer(short_pcm, dtype=np.int16).astype(np.float32) / 32768.0).unsqueeze(0)
    wf_long = torch.from_numpy(np.frombuffer(long_pcm, dtype=np.int16).astype(np.float32) / 32768.0).unsqueeze(0)
    cluster_vec = worker._extract_cluster_embedding(
        flaky_embedder,
        [
            {"waveform": wf_short, "sample_rate": 16000},
            {"waveform": wf_long, "sample_rate": 16000},
        ],
    )
    assert len(cluster_vec) == 512
    assert calls["count"] >= 4


@pytest.mark.asyncio
async def test_single_speaker_cluster_consolidation_and_gap_merging(tmp_path):
    """
    Verify Stage 4.2 consolidates fragmented clusters caused by tone/language shifts:
    (a) clusters resolving to the same enrolled director unify into one speaker;
    (b) unidentified high-similarity clusters (>= 0.70) unify under the dominant label
        and merge cleanly across <=0.75s natural pauses without merging distinct speakers.
    """
    embedder = MockSpeakerEmbedder()
    sr = 16000
    t_a = np.linspace(0, 3.0, sr * 3, endpoint=False)
    # Main paragraph (200Hz) & shifted ending sentence (same 200Hz voice + mild harmonic tone shift)
    pcm_main = (12000.0 * np.sin(2.0 * np.pi * 200.0 * t_a)).astype(np.int16).tobytes()
    pcm_shift = (11000.0 * (0.9 * np.sin(2.0 * np.pi * 200.0 * np.linspace(0, 1.5, int(sr * 1.5), endpoint=False))
                + 0.25 * np.sin(2.0 * np.pi * 400.0 * np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)))).astype(np.int16).tobytes()
    pcm_other = _sine_pcm(620.0, 2.5)

    # Case A: Two clusters resolve to same director across 0.60s pause (< MERGE_GAP_THRESHOLD_SEC=0.75)
    wav_a = tmp_path / "single_enrolled_split.wav"
    _write_wav(wav_a, pcm_main + (b"\x00" * int(sr * 0.6 * 2)) + pcm_shift)
    directors = [{"_id": "d_md", "name": "Mr. Rajesh Deshmukh", "designation": "MD", "voice_embedding": embedder.extract_from_pcm(pcm_main)}]

    ann_a = _FakeAnnotation(
        tracks=[
            (_FakeSegment(0.0, 3.0), "SPEAKER_00"),
            (_FakeSegment(3.6, 5.1), "SPEAKER_01"),
        ]
    )
    worker = DiarizationWorker()
    worker._is_ready = True
    worker._pipeline = lambda _audio: ann_a
    with patch("boardmeet_stt.diarization.worker.get_speaker_embedder", return_value=embedder):
        segs_a = await worker.diarize_audio(str(wav_a), directors=directors)

    assert len(segs_a) == 1
    assert segs_a[0].speaker_id == "Mr. Rajesh Deshmukh (MD)"
    assert segs_a[0].start == 0.0 and segs_a[0].end == 5.1

    # Case B: No directors enrolled — similar unidentified split (SPEAKER_00 dominant + SPEAKER_01 minor) consolidates,
    # while distinct SPEAKER_02 (620Hz) remains separate.
    wav_b = tmp_path / "unidentified_split.wav"
    _write_wav(wav_b, pcm_main + (b"\x00" * int(sr * 0.5 * 2)) + pcm_shift + (b"\x00" * int(sr * 0.4 * 2)) + pcm_other)
    ann_b = _FakeAnnotation(
        tracks=[
            (_FakeSegment(0.0, 3.0), "SPEAKER_00"),
            (_FakeSegment(3.5, 5.0), "SPEAKER_01"),
            (_FakeSegment(5.4, 7.9), "SPEAKER_02"),
        ]
    )
    worker._pipeline = lambda _audio: ann_b
    with patch("boardmeet_stt.diarization.worker.get_speaker_embedder", return_value=embedder):
        segs_b = await worker.diarize_audio(str(wav_b), directors=[])

    assert len(segs_b) == 2
    assert segs_b[0].speaker_id == "Unidentified Speaker (SPEAKER_00)"
    assert segs_b[0].start == 0.0 and segs_b[0].end == 5.0
    assert segs_b[1].speaker_id == "Unidentified Speaker (SPEAKER_02)"


@pytest.mark.asyncio
async def test_short_065s_interjection_recovery_and_breath_click_filter(tmp_path):
    """
    Verify Stage 4.5 recovers a genuine 0.65s solo interjection by another director inside
    a merged cluster while skipping ultra-quiet breath/click artifacts (< MIN_TURN_REFINE_RMS).
    """
    embedder = MockSpeakerEmbedder()
    sr = 16000
    pcm_alpha_1 = _sine_pcm(150.0, 2.0)
    pcm_beta_065 = _sine_pcm(420.0, 0.65)
    # Very quiet breath click (0.65s @ low amplitude -> RMS ~0.001 < 0.008)
    breath_samples = (35.0 * np.sin(2.0 * np.pi * 420.0 * np.linspace(0, 0.65, int(sr * 0.65), endpoint=False))).astype(np.int16).tobytes()
    pcm_alpha_2 = _sine_pcm(150.0, 2.0)

    wav_path = tmp_path / "interjection_065s.wav"
    _write_wav(wav_path, pcm_alpha_1 + pcm_beta_065 + breath_samples + pcm_alpha_2)

    directors = [
        {"_id": "d_a", "name": "Dir Alpha", "designation": "MD", "voice_embedding": embedder.extract_from_pcm(_sine_pcm(150.0, 2.0))},
        {"_id": "d_b", "name": "Dir Beta", "designation": "CFO", "voice_embedding": embedder.extract_from_pcm(_sine_pcm(420.0, 2.0))},
    ]

    # Pyannote lumped everything into SPEAKER_00: Alpha (0..2), Beta interjection (2..2.65), breath click (2.65..3.3), Alpha (3.3..5.3)
    ann = _FakeAnnotation(
        tracks=[
            (_FakeSegment(0.0, 2.0), "SPEAKER_00"),
            (_FakeSegment(2.0, 2.65), "SPEAKER_00"),
            (_FakeSegment(2.65, 3.30), "SPEAKER_00"),
            (_FakeSegment(3.30, 5.30), "SPEAKER_00"),
        ]
    )

    worker = DiarizationWorker()
    worker._is_ready = True
    worker._pipeline = lambda _audio: ann
    with patch("boardmeet_stt.diarization.worker.get_speaker_embedder", return_value=embedder):
        segments = await worker.diarize_audio(str(wav_path), directors=directors)

    beta_segs = [s for s in segments if s.speaker_id == "Dir Beta (CFO)"]
    assert len(beta_segs) == 1
    assert beta_segs[0].start == 2.0 and beta_segs[0].end == 2.65
    # Breath click (2.65..3.30) must NOT switch to Beta; remains Alpha and merges cleanly with 3.30..5.30!
    alpha_segs = [s for s in segments if s.speaker_id == "Dir Alpha (MD)"]
    assert len(alpha_segs) == 2
    assert alpha_segs[1].start == 2.65 and alpha_segs[1].end == 5.3


@pytest.mark.asyncio
async def test_pipeline_hyperparameters_and_min_max_speaker_hints(tmp_path):
    """Verify safe Pyannote parameter instantiation and min_speakers/max_speakers forwarding."""
    from copy import deepcopy as _dc

    class _FakeConfigurablePipeline:
        def __init__(self):
            self._params = {
                "clustering": {"method": "centroid", "min_cluster_size": 12, "threshold": 0.7045},
                "segmentation": {"min_duration_off": 0.0},
            }
            self.called_kwargs = []

        def parameters(self, instantiated=False):
            return _dc(self._params)

        def instantiate(self, updated):
            self._params = _dc(updated)

        def __call__(self, audio_input, **kwargs):
            self.called_kwargs.append(kwargs)
            return _FakeAnnotation(tracks=[(_FakeSegment(0.0, 2.0), "SPEAKER_00")])

    wav_path = tmp_path / "hints_params.wav"
    _write_wav(wav_path, _sine_pcm(210.0, 2.0))

    worker = DiarizationWorker()
    worker._is_ready = True
    fake_pipe = _FakeConfigurablePipeline()
    worker._apply_pipeline_hyperparameters(fake_pipe)
    assert fake_pipe._params["clustering"]["threshold"] == pytest.approx(0.74, abs=1e-6)
    assert fake_pipe._params["segmentation"]["min_duration_off"] == pytest.approx(0.25, abs=1e-6)

    worker._pipeline = fake_pipe
    with patch("boardmeet_stt.diarization.worker.get_speaker_embedder", return_value=MockSpeakerEmbedder()):
        await worker.diarize_audio(str(wav_path), directors=[], min_speakers=1, max_speakers=3)
    assert fake_pipe.called_kwargs == [{"min_speakers": 1, "max_speakers": 3}]
