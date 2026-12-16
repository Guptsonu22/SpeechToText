import numpy as np
import pytest
from boardmeet_stt.audio.vad import VoiceActivityDetector, VADFrame, SilenceMetrics


def generate_simulated_speech(duration_sec: float, sample_rate: int = 16000) -> bytes:
    """
    Generate multi-harmonic vocal formant simulation (300Hz, 800Hz, 2500Hz).
    WebRTC VAD expects human vocal formants rather than monochromatic sine waves.
    """
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    samples = (
        np.sin(2 * np.pi * 300 * t) * 8000
        + np.sin(2 * np.pi * 800 * t) * 6000
        + np.sin(2 * np.pi * 2500 * t) * 3000
    ).astype(np.int16)
    return samples.tobytes()


def generate_pcm_silence(duration_sec: float, sample_rate: int = 16000) -> bytes:
    """Generate pure digital silence (zero bytes)."""
    num_samples = int(sample_rate * duration_sec)
    return (np.zeros(num_samples, dtype=np.int16)).tobytes()


def test_invalid_parameters():
    """Verify parameter validations on VAD initialization."""
    with pytest.raises(ValueError, match="WebRTC VAD requires frame_duration_ms to be 10, 20, or 30"):
        VoiceActivityDetector(frame_duration_ms=25)

    with pytest.raises(ValueError, match="WebRTC VAD requires sample_rate to be 8000, 16000, 32000, or 48000"):
        VoiceActivityDetector(sample_rate=44100)

    with pytest.raises(ValueError, match="VAD mode must be between 0"):
        VoiceActivityDetector(mode=4)


def test_frame_slicing_arbitrary_chunks():
    """
    Verify arbitrary incoming chunk sizes are cleanly sliced into 30ms frames (960 bytes @ 16kHz)
    with remainder bytes preserved in internal buffer.
    """
    vad = VoiceActivityDetector(sample_rate=16000, frame_duration_ms=30)
    # 30ms @ 16kHz = 480 samples = 960 bytes per frame

    # 1. Feed 100ms chunk = 1600 samples = 3200 bytes
    # Expected: 3 frames (3 * 960 = 2880 bytes), remainder = 320 bytes (10ms)
    chunk_100ms = b"\x00" * 3200
    frames_1 = vad.feed_chunk(chunk_100ms)
    assert len(frames_1) == 3
    for frame in frames_1:
        assert len(frame.data) == 960
    assert frames_1[0].timestamp_sec == 0.0
    assert frames_1[1].timestamp_sec == 0.03
    assert frames_1[2].timestamp_sec == 0.06

    # 2. Feed second 100ms chunk (3200 bytes)
    # Previous buffer (320 bytes) + new (3200 bytes) = 3520 bytes
    # Expected: 3 frames (3 * 960 = 2880 bytes), new remainder = 640 bytes (20ms)
    frames_2 = vad.feed_chunk(chunk_100ms)
    assert len(frames_2) == 3
    assert frames_2[0].timestamp_sec == 0.09
    assert frames_2[1].timestamp_sec == 0.12
    assert frames_2[2].timestamp_sec == 0.15

    # 3. Feed 40ms chunk = 640 samples = 1280 bytes
    # Previous buffer (640 bytes) + new (1280 bytes) = 1920 bytes (exact 2 frames)
    # Expected: 2 frames (2 * 960 = 1920 bytes), remainder = 0 bytes
    chunk_40ms = b"\x00" * 1280
    frames_3 = vad.feed_chunk(chunk_40ms)
    assert len(frames_3) == 2
    assert frames_3[0].timestamp_sec == 0.18
    assert frames_3[1].timestamp_sec == 0.21


def test_speech_vs_silence_classification():
    """Verify distinct classification between simulated speech and digital silence."""
    vad = VoiceActivityDetector(sample_rate=16000, frame_duration_ms=30, mode=2)

    # 1. Pure silence: 300ms of zeros
    silence_pcm = generate_pcm_silence(duration_sec=0.3)
    silence_frames = vad.feed_chunk(silence_pcm)
    assert len(silence_frames) == 10
    # Every frame should be marked non-speech
    for frame in silence_frames:
        assert frame.is_speech is False

    vad.reset()

    # 2. Formant speech: 300ms of vocal signal
    speech_pcm = generate_simulated_speech(duration_sec=0.3)
    speech_frames = vad.feed_chunk(speech_pcm)
    assert len(speech_frames) == 10
    # Every frame should be classified as active speech
    speech_active_count = sum(1 for f in speech_frames if f.is_speech)
    assert speech_active_count == 10


def test_tea_break_detection_and_resume():
    """Verify continuous silence accumulation triggers tea-break and resets on speech resume."""
    # Set threshold low for testing: 0.3s (300ms continuous silence = 10 frames)
    vad = VoiceActivityDetector(
        sample_rate=16000,
        frame_duration_ms=30,
        tea_break_threshold_sec=0.3,
        hangover_frames=3,
        min_speech_ratio=0.5
    )

    # 1. Feed 150ms of silence (5 frames) -> silence accumulated, no break yet
    vad.feed_chunk(generate_pcm_silence(0.15))
    metrics = vad.get_metrics()
    assert metrics.in_tea_break is False
    assert metrics.continuous_silence_sec == 0.15
    assert metrics.tea_break_count == 0

    # 2. Feed additional 210ms of silence (7 frames) -> total continuous silence = 360ms (> 300ms threshold)
    vad.feed_chunk(generate_pcm_silence(0.21))
    metrics = vad.get_metrics()
    assert metrics.in_tea_break is True
    assert metrics.tea_break_count == 1
    assert metrics.continuous_silence_sec >= 0.3

    # 3. Speech resumes: feed 300ms of simulated speech
    vad.feed_chunk(generate_simulated_speech(duration_sec=0.3))
    metrics = vad.get_metrics()
    # Break should be deactivated and continuous silence reset to 0
    assert metrics.in_tea_break is False
    assert metrics.continuous_silence_sec == 0.0
    assert metrics.total_speech_sec == 0.3
    # Total break count remains 1
    assert metrics.tea_break_count == 1


def test_is_speech_chunk_helper():
    """Verify fast chunk inspection helper function."""
    vad = VoiceActivityDetector()

    # Silence chunk
    silence = generate_pcm_silence(0.06)
    assert vad.is_speech_chunk(silence) is False

    # Short vocal burst
    voice = generate_simulated_speech(duration_sec=0.06)
    assert vad.is_speech_chunk(voice) is True

    # Empty chunk
    assert vad.is_speech_chunk(b"") is False


def test_reset_functionality():
    """Verify reset clears all metrics, timestamps, and buffers."""
    vad = VoiceActivityDetector(tea_break_threshold_sec=0.1)
    vad.feed_chunk(generate_pcm_silence(0.3))

    metrics = vad.get_metrics()
    assert metrics.in_tea_break is True
    assert metrics.total_silence_sec > 0.0

    vad.reset()

    clean_metrics = vad.get_metrics()
    assert clean_metrics.in_tea_break is False
    assert clean_metrics.continuous_silence_sec == 0.0
    assert clean_metrics.total_silence_sec == 0.0
    assert clean_metrics.total_speech_sec == 0.0
    assert clean_metrics.tea_break_count == 0
