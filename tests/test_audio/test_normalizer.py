import numpy as np
import pytest
from boardmeet_stt.audio.normalizer import (
    validate_pcm_s16le,
    stereo_to_mono,
    resample_pcm,
    normalize_pcm
)


def test_validate_pcm_s16le():
    assert validate_pcm_s16le(b"\x00\x00") is True
    assert validate_pcm_s16le(b"\x00\x00\x01\x00") is True
    assert validate_pcm_s16le(b"") is False
    assert validate_pcm_s16le(b"\x00") is False  # Odd byte length


def test_stereo_to_mono():
    # 2 stereo samples: Left=1000, Right=2000 -> Expected mono average = 1500
    left_right = np.array([1000, 2000, -3000, -1000], dtype=np.int16)
    stereo_bytes = left_right.tobytes()

    mono_bytes = stereo_to_mono(stereo_bytes)
    mono_samples = np.frombuffer(mono_bytes, dtype=np.int16)

    assert len(mono_samples) == 2
    assert mono_samples[0] == 1500
    assert mono_samples[1] == -2000


def test_resample_48k_to_16k():
    # 48,000 samples (1 second of 48kHz audio)
    duration_sec = 0.1  # 100ms
    num_samples_48k = int(48000 * duration_sec)
    t = np.linspace(0, duration_sec, num_samples_48k, endpoint=False)
    # 440 Hz pure sine wave
    sine_wave = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16)

    resampled_bytes = resample_pcm(sine_wave.tobytes(), orig_sr=48000, target_sr=16000)
    resampled_samples = np.frombuffer(resampled_bytes, dtype=np.int16)

    # 100ms at 16kHz must have exactly 1,600 samples
    assert len(resampled_samples) == 1600


def test_normalize_pcm_full():
    # Test stereo 48kHz -> normalized 16kHz mono
    num_frames_48k = 4800  # 100ms
    stereo_data = np.zeros((num_frames_48k, 2), dtype=np.int16)
    stereo_data[:, 0] = 500
    stereo_data[:, 1] = 1500

    normalized_bytes = normalize_pcm(stereo_data.tobytes(), sample_rate=48000, channels=2)
    normalized_samples = np.frombuffer(normalized_bytes, dtype=np.int16)

    # 100ms at 16kHz mono = 1600 samples
    assert len(normalized_samples) == 1600
    # Average of 500 and 1500 is 1000 (steady-state region excluding FIR filter edge transients)
    assert np.allclose(normalized_samples[50:-50], 1000, atol=5)


def test_transcode_container_rejects_oversized_input():
    from boardmeet_stt.audio.normalizer import MAX_TRANSCODE_INPUT_BYTES, transcode_container_to_pcm

    oversized = b"x" * (MAX_TRANSCODE_INPUT_BYTES + 1)
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        transcode_container_to_pcm(oversized)


def test_polyphase_resampling_attenuates_above_nyquist_aliasing():
    """
    Verify 48kHz -> 16kHz polyphase resampling attenuates high-frequency
    content above the 8kHz Nyquist boundary instead of aliasing it into speech band.
    """
    duration_sec = 0.2
    t = np.linspace(0, duration_sec, int(48000 * duration_sec), endpoint=False)
    # 15kHz tone: valid in 48kHz PCM, but aliases loudly to 1kHz if linearly decimated to 16kHz
    high_freq_48k = (np.sin(2 * np.pi * 15000 * t) * 16000).astype(np.int16)
    input_rms = float(np.sqrt(np.mean(high_freq_48k.astype(np.float64) ** 2)))

    normalized_bytes = normalize_pcm(high_freq_48k.tobytes(), sample_rate=48000, channels=1)
    resampled_16k = np.frombuffer(normalized_bytes, dtype=np.int16)

    assert len(resampled_16k) == 3200
    # Exclude brief FIR filter edge transient and verify heavy anti-alias attenuation
    steady_state = resampled_16k[120:-120].astype(np.float64)
    output_rms = float(np.sqrt(np.mean(steady_state ** 2)))
    assert output_rms < (input_rms * 0.1)


def test_transcode_to_wav_16k_mono_in_memory_and_error_guards():
    """Verify transcode_to_wav_16k_mono produces valid 16kHz mono WAV in memory and guards empty/missing ffmpeg."""
    import io
    from unittest.mock import MagicMock, patch
    import wave
    from boardmeet_stt.audio.normalizer import transcode_to_wav_16k_mono

    with pytest.raises(ValueError, match="empty"):
        transcode_to_wav_16k_mono(b"")

    pcm_100ms = (np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, 1600, endpoint=False)) * 8000).astype(np.int16).tobytes()
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate.return_value = (pcm_100ms, b"")

    with patch("boardmeet_stt.audio.normalizer.subprocess.Popen", return_value=fake_proc):
        wav_bytes = transcode_to_wav_16k_mono(b"\x1a\x45\xdf\xa3fake_webm")

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 1600

    with patch("boardmeet_stt.audio.normalizer.subprocess.Popen", side_effect=FileNotFoundError("no ffmpeg")):
        with pytest.raises(RuntimeError, match="ffmpeg binary is required"):
            transcode_to_wav_16k_mono(b"\x1a\x45\xdf\xa3fake_webm")
