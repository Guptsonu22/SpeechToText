import io
import math
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import pytest
import torch

from boardmeet_stt.diarization import (
    AMBIGUOUS_MARGIN,
    AudioTensorLoader,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    MockSpeakerEmbedder,
    PyannoteSpeakerEmbedder,
    SpeakerMatchResult,
    WESPEAKER_EMBEDDING_DIMENSION,
    average_embeddings,
    compute_cosine_similarity,
    get_speaker_embedder,
    l2_normalize,
    match_speaker_detailed,
    match_speaker_to_directors,
)
from boardmeet_stt.diarization.embedder import resolve_similarity_threshold


def _synth_voice_pcm(
    fundamental_hz: float,
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.5,
) -> bytes:
    """Generate a synthetic harmonic voice signal (fundamental + 2 harmonics)."""
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = (
        0.65 * np.sin(2.0 * np.pi * fundamental_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * fundamental_hz * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * fundamental_hz * t)
    )
    mono_i16 = np.clip(sig * amplitude * 32767.0, -32768.0, 32767.0).astype(np.int16)
    if channels == 2:
        return np.column_stack((mono_i16, mono_i16)).ravel().astype(np.int16).tobytes()
    return mono_i16.tobytes()


def _wrap_pcm_as_wav(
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


def _unit_basis(index: int, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _vector_with_similarity(cos_target: float, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    """Build a unit vector whose cosine similarity with e_0 equals exactly `cos_target`."""
    vec = [0.0] * dim
    vec[0] = cos_target
    vec[1] = math.sqrt(max(0.0, 1.0 - cos_target * cos_target))
    return vec


def test_audio_tensor_loader_normalizes_stereo_48k_and_wav_sources(tmp_path):
    """Verify AudioTensorLoader normalizes 48kHz stereo PCM/WAV to (1, N) 16kHz float tensor."""
    stereo_48k_pcm = _synth_voice_pcm(150.0, duration_sec=1.0, sample_rate=48000, channels=2)
    tensor_dict, duration_s = AudioTensorLoader.load_pcm_as_tensor(
        stereo_48k_pcm, sample_rate=48000, channels=2
    )
    assert tensor_dict["sample_rate"] == 16000
    assert isinstance(tensor_dict["waveform"], torch.Tensor)
    assert tensor_dict["waveform"].dtype == torch.float32
    assert tensor_dict["waveform"].shape == (1, 16000)
    assert duration_s == pytest.approx(1.0, abs=0.02)

    # Load from in-memory WAV bytes and on-disk WAV path
    wav_bytes = _wrap_pcm_as_wav(stereo_48k_pcm, sample_rate=48000, channels=2)
    from_bytes, dur_b = AudioTensorLoader.load_wav_as_tensor(wav_bytes)
    assert from_bytes["waveform"].shape == (1, 16000)
    assert dur_b == pytest.approx(1.0, abs=0.02)

    wav_file = tmp_path / "director_sample.wav"
    wav_file.write_bytes(wav_bytes)
    from_file, dur_f = AudioTensorLoader.load_wav_as_tensor(wav_file)
    assert torch.allclose(from_bytes["waveform"], from_file["waveform"])
    assert dur_f == dur_b

    with pytest.raises(FileNotFoundError):
        AudioTensorLoader.load_wav_as_tensor(tmp_path / "missing.wav")

    bad_8bit_wav = _wrap_pcm_as_wav(b"\x80" * 100, sampwidth=1)
    with pytest.raises(ValueError, match="16-bit"):
        AudioTensorLoader.load_wav_as_tensor(bad_8bit_wav)


def test_mock_embedder_discriminates_pitches_and_is_volume_invariant():
    """Verify 150Hz vs 320Hz synthetic voices diverge (<0.75) while same speaker matches (>=0.90)."""
    embedder = MockSpeakerEmbedder()

    speaker_a_loud = _synth_voice_pcm(150.0, duration_sec=2.0, amplitude=0.75)
    speaker_a_soft = _synth_voice_pcm(150.0, duration_sec=2.5, amplitude=0.20)
    speaker_b = _synth_voice_pcm(320.0, duration_sec=2.0, amplitude=0.65)

    vec_a1 = embedder.extract_from_pcm(speaker_a_loud)
    vec_a2 = embedder.extract_from_pcm(speaker_a_soft)
    vec_b = embedder.extract_from_pcm(speaker_b)

    assert len(vec_a1) == EMBEDDING_DIMENSION
    assert len(vec_a2) == EMBEDDING_DIMENSION
    assert len(vec_b) == EMBEDDING_DIMENSION
    assert float(np.linalg.norm(vec_a1)) == pytest.approx(1.0, abs=1e-4)

    same_speaker_sim = compute_cosine_similarity(vec_a1, vec_a2)
    diff_speaker_sim = compute_cosine_similarity(vec_a1, vec_b)

    assert same_speaker_sim >= 0.90
    assert diff_speaker_sim < 0.75

    # Pooled chunks centroid matches speaker A closely
    pooled = embedder.extract_pooled_from_chunks([speaker_a_loud, speaker_a_soft])
    assert compute_cosine_similarity(pooled, vec_a1) >= 0.95

    with pytest.raises(ValueError, match="silent"):
        embedder.extract_from_pcm(b"\x00" * 3200)


def test_l2_normalize_average_and_cosine_edge_cases():
    """Verify L2 normalization, multi-vector averaging, NaN/Inf rejection, and dim mismatch guards."""
    raw = [3.0, 4.0] + [0.0] * (EMBEDDING_DIMENSION - 2)
    normed = l2_normalize(raw)
    assert normed[0] == pytest.approx(0.6, abs=1e-5)
    assert normed[1] == pytest.approx(0.8, abs=1e-5)
    assert float(np.linalg.norm(normed)) == pytest.approx(1.0, abs=1e-5)

    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]

    with pytest.raises(ValueError):
        l2_normalize([])
    with pytest.raises(ValueError):
        l2_normalize([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError):
        l2_normalize([1.0, float("inf"), 0.0])

    # Average two orthogonal unit vectors -> unit centroid along bisecting angle
    v1 = _unit_basis(0)
    v2 = _unit_basis(1)
    avg = average_embeddings([v1, v2])
    assert len(avg) == EMBEDDING_DIMENSION
    assert float(np.linalg.norm(avg)) == pytest.approx(1.0, abs=1e-5)
    assert avg[0] == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-5)
    assert avg[1] == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-5)

    # Cosine safety edge cases
    assert compute_cosine_similarity([], v1) == 0.0
    assert compute_cosine_similarity([1.0] * 256, v1) == 0.0
    assert compute_cosine_similarity([float("nan")] * 512, v1) == 0.0
    assert compute_cosine_similarity([0.0] * 512, v1) == 0.0


def test_threshold_boundary_0749_vs_0750_and_detailed_matcher():
    """Verify exact 0.75 similarity threshold boundary, inactive filtering, and ambiguity flag."""
    md_vec = _unit_basis(0)
    directors = [
        {
            "_id": "dir_md",
            "name": "Mr. Rajesh Deshmukh",
            "designation": "MD",
            "voice_embedding": md_vec,
            "is_active": True,
        },
        {
            "_id": "dir_inactive",
            "name": "Former Director",
            "designation": "Ex-CFO",
            "voice_embedding": _unit_basis(0),
            "is_active": False,
        },
    ]

    # Exact 0.749 -> below 0.75 threshold -> Unidentified Speaker
    below_probe = _vector_with_similarity(0.749)
    label_below, score_below = match_speaker_to_directors(below_probe, directors, threshold=0.75)
    assert label_below == "Unidentified Speaker"
    assert score_below == pytest.approx(0.749, abs=1e-4)

    # Exact 0.750 -> meets threshold -> Mr. Rajesh Deshmukh (MD)
    at_probe = _vector_with_similarity(0.750)
    label_at, score_at = match_speaker_to_directors(at_probe, directors, threshold=0.75)
    assert label_at == "Mr. Rajesh Deshmukh (MD)"
    assert score_at == pytest.approx(0.750, abs=1e-4)

    # Detailed matcher ambiguity detection when two active directors score within <0.05 margin
    close_second_vec = _vector_with_similarity(0.98)
    directors_ambig = [
        directors[0],
        {
            "_id": "dir_cfo",
            "name": "Mrs. Priya Sharma",
            "designation": "CFO",
            "voice_embedding": close_second_vec,
            "is_active": True,
        },
    ]
    detailed: SpeakerMatchResult = match_speaker_detailed(_unit_basis(0), directors_ambig, threshold=0.75)
    assert detailed.is_identified is True
    assert detailed.director_id == "dir_md"
    assert detailed.is_ambiguous is True
    assert detailed.second_best_score == pytest.approx(0.98, abs=1e-4)


def test_embedder_factory_and_pyannote_mocked_inference(monkeypatch):
    """Verify get_speaker_embedder selection logic and PyannoteSpeakerEmbedder tensor extraction."""
    monkeypatch.setenv("TESTING", "1")
    assert isinstance(get_speaker_embedder("auto"), MockSpeakerEmbedder)
    assert isinstance(get_speaker_embedder("mock"), MockSpeakerEmbedder)

    monkeypatch.delenv("TESTING", raising=False)
    monkeypatch.setattr("boardmeet_stt.diarization.embedder.settings.HF_TOKEN", "")
    assert isinstance(get_speaker_embedder("auto"), MockSpeakerEmbedder)

    with pytest.raises(ValueError, match="HF_TOKEN"):
        PyannoteSpeakerEmbedder(hf_token="").extract_from_pcm(_synth_voice_pcm(160.0, duration_sec=1.0))

    with pytest.raises(ValueError, match="Unsupported"):
        get_speaker_embedder("unknown_backend")

    # Verify unified WeSpeaker default (256-dim) and explicit legacy pyannote/embedding fallback (512-dim)
    assert DEFAULT_EMBEDDING_MODEL == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert WESPEAKER_EMBEDDING_DIMENSION == 256
    assert AMBIGUOUS_MARGIN == 0.08

    fake_wespeaker_vec = np.arange(1, WESPEAKER_EMBEDDING_DIMENSION + 1, dtype=np.float32)
    fake_wespeaker_model = MagicMock()
    fake_wespeaker_model.dimension = 256
    fake_model_cls = MagicMock()
    fake_model_cls.from_pretrained.return_value = fake_wespeaker_model
    fake_inference_cls = MagicMock(return_value=MagicMock(return_value=fake_wespeaker_vec))

    with patch.dict("sys.modules", {"pyannote.audio": MagicMock(Model=fake_model_cls, Inference=fake_inference_cls)}):
        embedder = PyannoteSpeakerEmbedder(hf_token="hf_test_token", device="cpu")
        wav_bytes = _wrap_pcm_as_wav(_synth_voice_pcm(180.0, duration_sec=1.0))
        vec = embedder.extract_from_wav(wav_bytes)

    assert embedder.model_id == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert embedder.dimension == 256
    assert len(vec) == 256
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-4)
    fake_model_cls.from_pretrained.assert_called_once_with(
        "pyannote/wespeaker-voxceleb-resnet34-LM", token="hf_test_token", strict=False
    )

    # Also verify Settings.PYANNOTE_EMBEDDING_MODEL override supports 512-dim pyannote/embedding
    fake_legacy_vec = np.arange(1, EMBEDDING_DIMENSION + 1, dtype=np.float32)
    fake_legacy_model = MagicMock()
    fake_legacy_model.dimension = 512
    fake_legacy_model_cls = MagicMock()
    fake_legacy_model_cls.from_pretrained.return_value = fake_legacy_model
    fake_legacy_inf_cls = MagicMock(return_value=MagicMock(return_value=fake_legacy_vec))

    monkeypatch.setattr("boardmeet_stt.diarization.embedder.settings.PYANNOTE_EMBEDDING_MODEL", "pyannote/embedding")
    with patch.dict("sys.modules", {"pyannote.audio": MagicMock(Model=fake_legacy_model_cls, Inference=fake_legacy_inf_cls)}):
        legacy_embedder = get_speaker_embedder("pyannote", hf_token="hf_test_token", device="cpu", use_cache=False)
        vec_512 = legacy_embedder.extract_from_wav(_wrap_pcm_as_wav(_synth_voice_pcm(180.0, duration_sec=1.0)))

    assert legacy_embedder.model_id == "pyannote/embedding"
    assert len(vec_512) == 512
    fake_legacy_model_cls.from_pretrained.assert_called_once_with(
        "pyannote/embedding", token="hf_test_token", strict=False
    )


def test_wespeaker_threshold_calibration_ambiguity_and_dimension_mismatch(monkeypatch):
    """Verify WeSpeaker calibrated threshold (0.52), AMBIGUOUS_MARGIN (0.08), and 256 vs 512 mismatch flagging."""
    from boardmeet_stt.core.config import Settings

    default_settings = Settings(_env_file=None)
    assert default_settings.PYANNOTE_EMBEDDING_MODEL == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert default_settings.PYANNOTE_SIMILARITY_THRESHOLD == pytest.approx(0.52, abs=1e-6)
    monkeypatch.setattr("boardmeet_stt.diarization.embedder.settings.PYANNOTE_SIMILARITY_THRESHOLD", 0.52)
    py_emb = PyannoteSpeakerEmbedder(hf_token="hf_test_token", device="cpu")
    assert resolve_similarity_threshold(py_emb) == pytest.approx(0.52, abs=1e-6)
    assert resolve_similarity_threshold(MockSpeakerEmbedder()) == pytest.approx(0.75, abs=1e-6)

    probe_256 = _unit_basis(0, dim=256)
    close_runner_up = _vector_with_similarity(0.94, dim=256)  # margin 0.06 < AMBIGUOUS_MARGIN (0.08)
    directors = [
        {"_id": "d_legacy", "name": "Legacy Director", "designation": "ED", "voice_embedding": _unit_basis(0, dim=512), "is_active": True},
        {"_id": "d_md", "name": "WeSpeaker MD", "designation": "MD", "voice_embedding": _unit_basis(0, dim=256), "is_active": True},
        {"_id": "d_cfo", "name": "WeSpeaker CFO", "designation": "CFO", "voice_embedding": close_runner_up, "is_active": True},
    ]

    result = match_speaker_detailed(probe_256, directors, threshold=0.52)
    assert result.is_identified is True
    assert result.director_id == "d_md"
    assert result.is_ambiguous is True
    assert len(result.dimension_mismatches) == 1
    assert "Legacy Director (512-dim)" in result.dimension_mismatches[0]


def test_numpy_array_inputs_dc_offset_and_short_clip_guards():
    """Verify NumPy embedding inputs work seamlessly and DC-bias / short clips reject cleanly."""
    np_vec_a = np.array(_unit_basis(0), dtype=np.float32)
    np_vec_b = np.array(_vector_with_similarity(0.82), dtype=np.float32)
    assert len(l2_normalize(np_vec_a)) == EMBEDDING_DIMENSION
    assert compute_cosine_similarity(np_vec_a, np_vec_b) == pytest.approx(0.82, abs=1e-4)

    avg = average_embeddings(np.stack([np_vec_a, np_vec_b], axis=0))
    assert len(avg) == EMBEDDING_DIMENSION

    directors = [{"_id": "d1", "name": "MD", "designation": "", "voice_embedding": np_vec_a}]
    res = match_speaker_detailed(np_vec_b, directors, threshold=0.75)
    assert res.is_identified is True

    embedder = MockSpeakerEmbedder()
    # Pure constant DC bias (+5000 on every sample) must be rejected as silent/DC
    dc_pcm = np.full(16000, 5000, dtype=np.int16).tobytes()
    with pytest.raises(ValueError, match="silent or constant-DC"):
        embedder.extract_from_pcm(dc_pcm)

    # Too-short clip (<400 samples = <25ms)
    too_short = _synth_voice_pcm(150.0, duration_sec=0.01)
    with pytest.raises(ValueError, match="too short"):
        embedder.extract_from_pcm(too_short)
