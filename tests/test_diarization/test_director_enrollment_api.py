from copy import deepcopy
from datetime import datetime, timezone
import io
from unittest.mock import patch
import wave

from bson import ObjectId
from fastapi.testclient import TestClient
import numpy as np
import pytest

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


class _InsertOneResult:
    def __init__(self, inserted_id):
        self.inserted_id = inserted_id


class _InMemoryDirectorsCollection:
    def __init__(self):
        self.docs = []

    def find(self, query=None):
        query = query or {}
        matched = [
            d for d in self.docs if all(d.get(k) == v for k, v in query.items())
        ]
        return _AsyncCursor(matched)

    async def find_one(self, query):
        for d in self.docs:
            if all(d.get(k) == v for k, v in query.items()):
                return deepcopy(d)
        return None

    async def insert_one(self, doc):
        stored = deepcopy(doc)
        if "_id" not in stored:
            stored["_id"] = ObjectId()
        self.docs.append(stored)
        return _InsertOneResult(stored["_id"])

    async def update_one(self, query, update):
        for d in self.docs:
            if all(d.get(k) == v for k, v in query.items()):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        d[k] = deepcopy(v)
                return

    async def delete_one(self, query):
        for idx, d in enumerate(self.docs):
            if all(d.get(k) == v for k, v in query.items()):
                self.docs.pop(idx)
                return


class _FakeAsyncDB:
    def __init__(self):
        self.collections = {"directors": _InMemoryDirectorsCollection()}

    def __getitem__(self, name):
        return self.collections[name]


def _make_wav(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _synth_harmonics(
    f0_hz: float,
    duration_sec: float = 2.5,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.5,
    hum_60hz_amp: float = 0.0,
) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = (
        0.65 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    sig = sig * amplitude + hum_60hz_amp * np.sin(2.0 * np.pi * 60.0 * t)
    mono = np.clip(sig * 32767.0, -32768.0, 32767.0).astype(np.int16)
    if channels == 2:
        return np.column_stack((mono, mono)).ravel().astype(np.int16).tobytes()
    return mono.tobytes()


def test_director_enroll_validation_guards():
    """Verify 503 offline DB, 400 ObjectId, 404 missing, 400 corrupt/silent/hum WAV guards."""
    with patch("boardmeet_stt.api.routers.directors.db_manager.get_async_db", return_value=None):
        res_503 = client.post(
            f"/api/directors/{ObjectId()}/enroll-voice",
            files={"file": ("voice.wav", b"dummy", "audio/wav")},
        )
        assert res_503.status_code == 503

    fake_db = _FakeAsyncDB()
    with patch("boardmeet_stt.api.routers.directors.db_manager.get_async_db", return_value=fake_db):
        # Invalid ObjectId
        res_bad_id = client.post(
            "/api/directors/not-an-object-id/enroll-voice",
            files={"file": ("voice.wav", b"dummy", "audio/wav")},
        )
        assert res_bad_id.status_code == 400

        # Non-existent director
        res_404 = client.post(
            f"/api/directors/{ObjectId()}/enroll-voice",
            files={"file": ("voice.wav", b"dummy", "audio/wav")},
        )
        assert res_404.status_code == 404

        # Create director
        created = client.post(
            "/api/directors",
            json={"name": "Mr. Rajesh Deshmukh", "designation": "MD"},
        )
        assert created.status_code == 201
        dir_id = created.json()["_id"]

        # Verify-voice before enrollment -> 400
        sample_wav = _make_wav(_synth_harmonics(150.0, duration_sec=2.5))
        res_un_enrolled = client.post(
            f"/api/directors/{dir_id}/verify-voice?provider=mock",
            files={"file": ("test.wav", sample_wav, "audio/wav")},
        )
        assert res_un_enrolled.status_code == 400

        # Corrupt WAV -> 400
        res_corrupt = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock",
            files={"file": ("bad.wav", b"not-a-wav", "audio/wav")},
        )
        assert res_corrupt.status_code == 400

        # 5 seconds of pure digital silence -> rejected by VAD (<2.0s speech)
        silence_wav = _make_wav(b"\x00" * (16000 * 5 * 2))
        res_silent = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock",
            files={"file": ("silent.wav", silence_wav, "audio/wav")},
        )
        assert res_silent.status_code == 400
        assert "Insufficient active human speech" in res_silent.json()["detail"]

        # Pure 60Hz HVAC hum -> attenuated by 100Hz HPF and rejected by VAD (<2.0s speech)
        t = np.linspace(0.0, 3.0, 16000 * 3, endpoint=False)
        hum_only = (np.sin(2.0 * np.pi * 60.0 * t) * 4000).astype(np.int16).tobytes()
        res_hum = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock",
            files={"file": ("hum.wav", _make_wav(hum_only), "audio/wav")},
        )
        assert res_hum.status_code == 400


def test_director_enroll_verify_blend_and_zero_disk_retention():
    """
    Verify end-to-end enrollment of 48kHz stereo sample with silence trimming,
    MongoDB 512-float persistence, zero disk retention, voice verification,
    cross-speaker rejection, blending, and CRUD update/delete.
    """
    fake_db = _FakeAsyncDB()
    before_wav_files = set(settings.AUDIO_TEMP_DIR.glob("*.wav"))

    with patch("boardmeet_stt.api.routers.directors.db_manager.get_async_db", return_value=fake_db):
        # 1. Create two directors (MD & CFO)
        md_resp = client.post(
            "/api/directors",
            json={"name": "Mr. Rajesh Deshmukh", "designation": "MD"},
        )
        cfo_resp = client.post(
            "/api/directors",
            json={"name": "Mrs. Priya Sharma", "designation": "CFO"},
        )
        assert md_resp.status_code == 201 and cfo_resp.status_code == 201
        md_id = md_resp.json()["_id"]
        cfo_id = cfo_resp.json()["_id"]

        # 2. Build 48kHz Stereo WAV for MD: 1s silence + 2.5s 150Hz voice (with 60Hz hum) + 1s silence
        sr_in = 48000
        sil_1s = np.zeros(sr_in * 2, dtype=np.int16).tobytes()
        md_speech = _synth_harmonics(
            150.0, duration_sec=2.5, sample_rate=sr_in, channels=2, amplitude=0.5, hum_60hz_amp=0.15
        )
        md_enroll_wav = _make_wav(sil_1s + md_speech + sil_1s, sample_rate=sr_in, channels=2)

        enroll_md = client.post(
            f"/api/directors/{md_id}/enroll-voice?provider=mock",
            files={"file": ("md_enroll.wav", md_enroll_wav, "audio/wav")},
        )
        assert enroll_md.status_code == 200
        payload = enroll_md.json()
        assert payload["enrolled"] is True
        assert payload["embedding_dim"] == 512
        assert payload["blended_with_existing"] is False
        assert 2.0 <= payload["speech_duration_s"] <= 3.0
        assert payload["total_audio_duration_s"] == pytest.approx(4.5, abs=0.1)

        # Verify API hides raw 512-float biometric vector and exposes has_voice_embedding=True
        md_doc = client.get(f"/api/directors/{md_id}").json()
        assert md_doc["has_voice_embedding"] is True
        assert "voice_embedding" not in md_doc
        assert len(fake_db["directors"].docs[0]["voice_embedding"]) == 512

        # 3. Enroll CFO with distinct 320Hz profile
        cfo_wav = _make_wav(_synth_harmonics(320.0, duration_sec=2.5, amplitude=0.6))
        enroll_cfo = client.post(
            f"/api/directors/{cfo_id}/enroll-voice?provider=mock",
            files={"file": ("cfo_enroll.wav", cfo_wav, "audio/wav")},
        )
        assert enroll_cfo.status_code == 200

        # 4. Verify MD with a softer new sample -> verified=True, score >= 0.75
        md_verify_wav = _make_wav(_synth_harmonics(150.0, duration_sec=2.0, amplitude=0.22))
        verify_md_ok = client.post(
            f"/api/directors/{md_id}/verify-voice?provider=mock",
            files={"file": ("md_check.wav", md_verify_wav, "audio/wav")},
        )
        assert verify_md_ok.status_code == 200
        v_ok = verify_md_ok.json()
        assert v_ok["verified"] is True
        assert v_ok["score"] >= 0.75
        assert v_ok["best_match_director_id"] == md_id
        assert "Mr. Rajesh Deshmukh (MD)" == v_ok["best_match_label"]

        # 5. Cross-speaker negative check: verify MD using CFO audio -> verified=False!
        cfo_verify_wav = _make_wav(_synth_harmonics(320.0, duration_sec=2.0, amplitude=0.5))
        verify_cross = client.post(
            f"/api/directors/{md_id}/verify-voice?provider=mock",
            files={"file": ("cfo_against_md.wav", cfo_verify_wav, "audio/wav")},
        )
        assert verify_cross.status_code == 200
        v_cross = verify_cross.json()
        assert v_cross["verified"] is False
        assert v_cross["score"] < 0.75
        assert v_cross["best_match_director_id"] == cfo_id

        # 6. Blend second sample into MD profile (>=2.0s active speech)
        md_blend_wav = _make_wav(_synth_harmonics(150.0, duration_sec=2.5, amplitude=0.35))
        blend_resp = client.post(
            f"/api/directors/{md_id}/enroll-voice?provider=mock&blend_existing=true",
            files={"file": ("md_blend.wav", md_blend_wav, "audio/wav")},
        )
        assert blend_resp.status_code == 200
        assert blend_resp.json()["blended_with_existing"] is True

        # 7. PATCH & DELETE cleanup
        patch_resp = client.patch(
            f"/api/directors/{cfo_id}",
            json={"designation": "Chief Financial Officer", "is_active": False},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["is_active"] is False

        active_list = client.get("/api/directors?active_only=true").json()
        assert [d["_id"] for d in active_list] == [md_id]

        del_resp = client.delete(f"/api/directors/{cfo_id}")
        assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True

    # Zero-retention privacy guarantee: zero .wav files created on disk
    after_wav_files = set(settings.AUDIO_TEMP_DIR.glob("*.wav"))
    assert after_wav_files == before_wav_files


def test_director_edge_cases_exact_2s_provider_400_oversize_413_schema_and_voice_reset(monkeypatch):
    """Verify exact 2.00s boundary, invalid provider->400, 413 size limit, corrupt blend fallback, and voice reset."""
    fake_db = _FakeAsyncDB()
    with patch("boardmeet_stt.api.routers.directors.db_manager.get_async_db", return_value=fake_db):
        # Schema validation rejects whitespace name and bad embedding dimension
        assert client.post("/api/directors", json={"name": "   ", "designation": "MD"}).status_code == 422
        assert (
            client.post(
                "/api/directors",
                json={"name": "Test Dir", "designation": "MD", "voice_embedding": [0.1] * 10},
            ).status_code
            == 422
        )

        # Create director with corrupt zero-norm embedding -> blend fallback replaces safely
        dir_id = client.post(
            "/api/directors",
            json={"name": "Mrs. Meera Nair", "designation": "ED", "voice_embedding": [0.0] * 512},
        ).json()["_id"]

        # Exact 2.000s clip must pass min_speech_sec=2.0 without 1.98s frame truncation
        exact_2s_wav = _make_wav(_synth_harmonics(175.0, duration_sec=2.0, amplitude=0.5))
        r_exact = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock&blend_existing=true",
            files={"file": ("exact2s.wav", exact_2s_wav, "audio/wav")},
        )
        assert r_exact.status_code == 200
        assert r_exact.json()["speech_duration_s"] >= 2.0
        assert r_exact.json()["blended_with_existing"] is False

        # Invalid provider -> clean 400 (not 500)
        r_bad_prov = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=bogus_engine",
            files={"file": ("exact2s.wav", exact_2s_wav, "audio/wav")},
        )
        assert r_bad_prov.status_code == 400

        # Upload size guard -> 413 Payload Too Large
        monkeypatch.setattr("boardmeet_stt.api.routers.directors.MAX_ENROLL_AUDIO_BYTES", 1024)
        r_big = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock",
            files={"file": ("big.wav", exact_2s_wav, "audio/wav")},
        )
        assert r_big.status_code == 413

        # DELETE /voice resets embedding while keeping director profile intact
        r_clear = client.delete(f"/api/directors/{dir_id}/voice")
        assert r_clear.status_code == 200 and r_clear.json()["cleared"] is True
        doc = client.get(f"/api/directors/{dir_id}").json()
        assert doc["has_voice_embedding"] is False
        assert "voice_embedding" not in doc
        r_verify_after_clear = client.post(
            f"/api/directors/{dir_id}/verify-voice?provider=mock",
            files={"file": ("exact2s.wav", exact_2s_wav, "audio/wav")},
        )
        assert r_verify_after_clear.status_code == 400


def test_enrollment_contiguous_speech_segmentation_and_sensitive_energy_gate():
    """Verify quiet speech passes cleanly without RMS false-rejection and short gaps stay smooth without 30ms splices."""
    from boardmeet_stt.api.routers.directors import _extract_clean_speech_segments

    sr = 16000
    chunk_a = _synth_harmonics(185.0, duration_sec=1.3, amplitude=0.10)
    gap_120ms = b"\x00" * (int(sr * 0.12) * 2)
    chunk_b = _synth_harmonics(185.0, duration_sec=1.3, amplitude=0.10)
    wav_bytes = _make_wav(chunk_a + gap_120ms + chunk_b)

    segments, total_s, speech_s = _extract_clean_speech_segments(wav_bytes, min_speech_sec=2.0)
    assert total_s >= 2.7
    assert speech_s >= 2.0
    # Short 120ms intra-word silence must be bridged into one smooth segment instead of splicing clicks
    assert len(segments) == 1
    assert len(segments[0]) > int(sr * 2.5 * 2)


def test_soft_speaker_rms_normalization_and_adaptive_noise_floor(tmp_path):
    """Verify quiet/distant speakers below old 500 RMS are preserved by gentle RMS norm + adaptive floor."""
    from boardmeet_stt.api.routers.directors import _extract_clean_speech_segments

    sr = 16000
    # Gentle room floor + very quiet 185Hz speech (~240 RMS post-HPF, which old fixed 500.0 rejected)
    quiet_floor = (np.sin(2.0 * np.pi * 210.0 * np.linspace(0, 1.0, sr, endpoint=False)) * 45).astype(np.int16).tobytes()
    soft_speech = _synth_harmonics(185.0, duration_sec=2.5, amplitude=0.015)
    wav_bytes = _make_wav(quiet_floor + soft_speech)

    segments, total_s, speech_s = _extract_clean_speech_segments(wav_bytes, min_speech_sec=2.0)
    assert total_s == pytest.approx(3.5, abs=0.05)
    assert speech_s >= 2.0
    assert len(segments) >= 1


def test_compressed_container_upload_and_dimension_mismatch_handling(monkeypatch):
    """
    Verify .webm/.ogg/.mp3/.m4a uploads transcode in-memory via transcode_to_wav_16k_mono
    with zero disk retention, and verify 512-dim legacy vs 256-dim WeSpeaker handling.
    """
    from boardmeet_stt.diarization.embedder import BaseSpeakerEmbedder

    fake_db = _FakeAsyncDB()
    before_wavs = set(settings.AUDIO_TEMP_DIR.glob("*.wav"))
    speech_pcm = _synth_harmonics(195.0, duration_sec=2.5, amplitude=0.45)

    class _Fake256Embedder(BaseSpeakerEmbedder):
        dimension = 256
        model_id = "pyannote/wespeaker-voxceleb-resnet34-LM"

        def extract_from_tensor(self, audio_dict):
            vec = [0.0] * 256
            vec[0] = 1.0
            return vec

    fake_256 = _Fake256Embedder()

    with (
        patch("boardmeet_stt.api.routers.directors.db_manager.get_async_db", return_value=fake_db),
        patch("boardmeet_stt.audio.normalizer._run_ffmpeg_to_pcm", return_value=speech_pcm) as mock_ffmpeg,
    ):
        dir_resp = client.post(
            "/api/directors",
            json={"name": "Dr. Anita Joshi", "designation": "Independent Director"},
        )
        assert dir_resp.status_code == 201
        dir_id = dir_resp.json()["_id"]

        # 1. Browser .webm blob passes through in-memory transcode_to_wav_16k_mono (zero disk files)
        webm_payload = b"\x1a\x45\xdf\xa3" + b"\x00" * 512
        enroll_webm = client.post(
            f"/api/directors/{dir_id}/enroll-voice?provider=mock",
            files={"file": ("browser_recording.webm", webm_payload, "audio/webm;codecs=opus")},
        )
        assert enroll_webm.status_code == 200
        assert enroll_webm.json()["embedding_dim"] == 512
        assert enroll_webm.json()["enrolled"] is True
        mock_ffmpeg.assert_called_once()

        # 2. Verify with 256-dim WeSpeaker against stored 512-dim profile -> crisp 409 Conflict
        with patch("boardmeet_stt.api.routers.directors.get_speaker_embedder", return_value=fake_256):
            verify_mismatch = client.post(
                f"/api/directors/{dir_id}/verify-voice",
                files={"file": ("check.webm", webm_payload, "audio/webm")},
            )
            assert verify_mismatch.status_code == 409
            assert "re-enroll" in verify_mismatch.json()["detail"].lower()

            # 3. Blend-enroll with 256-dim WeSpeaker replaces incompatible 512-dim vector cleanly without crashing
            re_enroll = client.post(
                f"/api/directors/{dir_id}/enroll-voice?blend_existing=true",
                files={"file": ("upgrade.webm", webm_payload, "audio/webm")},
            )
            assert re_enroll.status_code == 200
            re_data = re_enroll.json()
            assert re_data["embedding_dim"] == 256
            assert re_data["blended_with_existing"] is False

            # Security protection preserved: raw vector masked and has_voice_embedding=True
            doc = client.get(f"/api/directors/{dir_id}").json()
            assert doc["has_voice_embedding"] is True
            assert "voice_embedding" not in doc

            # Subsequent verify with 256-dim WeSpeaker succeeds
            verify_ok = client.post(
                f"/api/directors/{dir_id}/verify-voice",
                files={"file": ("check2.webm", webm_payload, "audio/webm")},
            )
            assert verify_ok.status_code == 200
            assert verify_ok.json()["verified"] is True

    assert set(settings.AUDIO_TEMP_DIR.glob("*.wav")) == before_wavs
