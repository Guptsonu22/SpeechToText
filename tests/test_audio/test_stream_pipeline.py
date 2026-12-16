import os
import wave
import asyncio
import pytest
import numpy as np
from boardmeet_stt.audio.stream_pipeline import AudioStreamPipeline


@pytest.mark.asyncio
async def test_stream_pipeline_end_to_end(tmp_path):
    sr = 48000
    dur = 1.0
    pipeline = AudioStreamPipeline()
    await pipeline.initialize(
        meeting_id="pipeline_test",
        sample_rate=sr,
        channels=2,
        output_dir=str(tmp_path),
    )

    # --- Build a 1s 48kHz stereo signal: 0-0.3s silence, 0.3-0.6s tone, 0.6-1s silence ---
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    silence = np.zeros_like(t)
    tone = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    # stereo interleaved (L,R)
    def interleave(mono):
        return np.column_stack((mono, mono)).ravel().astype(np.int16).tobytes()

    raw_chunks = []
    chunk_ms = 100  # feed 100ms at a time
    chunk_samples = sr * chunk_ms // 1000
    for start in range(0, len(t), chunk_samples):
        end = start + chunk_samples
        if start < int(0.3 * sr):
            raw = interleave(silence[start:end])
        elif start < int(0.6 * sr):
            raw = interleave(tone[start:end])
        else:
            raw = interleave(silence[start:end])
        raw_chunks.append(raw)

    # Process each chunk
    all_speech_chunks = []
    for raw in raw_chunks:
        speech_chunks = await pipeline.process_chunk(raw)
        all_speech_chunks.extend(speech_chunks)

    metrics = await pipeline.stop()
    wav_path = metrics["path"]
    assert os.path.isfile(wav_path)

    # WAV duration should be ~1s after resampling to 16kHz mono
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() / wf.getframerate() == pytest.approx(1.0, rel=0.02)

    # VAD should have emitted only the speech region (~0.3s => 10 frames of 30ms)
    expected_speech_frames = int(0.3 / 0.03)  # 10
    assert metrics["speech_frames"] == expected_speech_frames
    assert len(all_speech_chunks) == expected_speech_frames

    # Verify stt_queue received active speech chunks
    assert pipeline.stt_queue.qsize() == expected_speech_frames

    # No long continuous silence exceeding default threshold -> tea_breaks == 0
    assert metrics["tea_breaks"] == 0


@pytest.mark.asyncio
async def test_stream_pipeline_tea_break_detection(tmp_path):
    """Verify that continuous silence exceeding tea-break threshold triggers tea_break count."""
    pipeline = AudioStreamPipeline(tea_break_threshold_sec=0.3)
    await pipeline.initialize(
        meeting_id="tea_break_test",
        sample_rate=16000,
        channels=1,
        output_dir=str(tmp_path),
    )

    # 1. Feed 400ms of digital silence (400ms > 300ms threshold)
    silence_400ms = b"\x00" * int(16000 * 0.4 * 2)
    await pipeline.process_chunk(silence_400ms)

    metrics = await pipeline.stop()
    assert metrics["tea_breaks"] >= 1


@pytest.mark.asyncio
async def test_stream_pipeline_reset():
    """Verify pipeline reset clears internal states cleanly."""
    pipeline = AudioStreamPipeline()
    await pipeline.initialize(meeting_id="reset_test")
    pipeline.reset()
    assert pipeline.recorder is None
    assert pipeline.hp_filter is None
    assert pipeline.stt_queue.empty()


@pytest.mark.asyncio
async def test_stream_pipeline_hpf_bypass_and_live_metrics(tmp_path):
    """Verify hpf_enabled=False bypasses filtering and get_metrics reports live state."""
    pipeline = AudioStreamPipeline(energy_threshold=500.0, hpf_enabled=False, vad_mode=3)
    await pipeline.initialize(meeting_id="hpf_bypass", sample_rate=16000, channels=1, output_dir=str(tmp_path))
    assert pipeline.hp_filter is not None and pipeline.hp_filter.enabled is False

    # Feed 90ms (3 frames) of active 440Hz tone
    t = np.linspace(0, 0.09, int(16000 * 0.09), endpoint=False)
    tone = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16).tobytes()
    await pipeline.process_chunk(tone)

    live_metrics = pipeline.get_metrics()
    assert live_metrics["hpf_enabled"] is False
    assert live_metrics["vad_mode"] == 3
    assert live_metrics["speech_frames"] == 3
    assert live_metrics["wav_frames_written"] >= 0

    await pipeline.stop()


@pytest.mark.asyncio
async def test_consume_skipped_silence_accumulates_fractional_pauses(tmp_path):
    """
    Verify sub-threshold silence pauses are retained across calls until min_threshold_sec
    is reached, while default min_threshold_sec=0.0 drains immediately.
    """
    pipeline = AudioStreamPipeline(
        energy_threshold=500.0,
        use_webrtc_vad=False,
        hpf_enabled=False,
    )
    await pipeline.initialize(
        meeting_id="fractional_silence_test",
        sample_rate=16000,
        channels=1,
        output_dir=str(tmp_path),
    )

    silence_60ms = b"\x00" * (16000 * 2 * 60 // 1000)
    await pipeline.process_chunk(silence_60ms)
    # 0.06s < 0.1s threshold: must return 0.0 WITHOUT losing the 0.06s balance
    assert pipeline.consume_skipped_silence_sec(min_threshold_sec=0.1) == 0.0

    await pipeline.process_chunk(silence_60ms)
    # Cumulative 0.12s >= 0.1s: must flush full 0.12s
    assert pipeline.consume_skipped_silence_sec(min_threshold_sec=0.1) == pytest.approx(0.12, abs=1e-6)
    assert pipeline.consume_skipped_silence_sec() == 0.0

    # Feed 0.30s pause (< old 0.5s cutoff) -> must flush accurately at >= 0.1s threshold
    silence_300ms = b"\x00" * (16000 * 2 * 300 // 1000)
    await pipeline.process_chunk(silence_300ms)
    assert pipeline.consume_skipped_silence_sec(min_threshold_sec=0.1) == pytest.approx(0.30, abs=1e-6)

    # Default min_threshold_sec=0.0 preserves immediate drain behavior
    silence_30ms = b"\x00" * (16000 * 2 * 30 // 1000)
    await pipeline.process_chunk(silence_30ms)
    assert pipeline.consume_skipped_silence_sec() == pytest.approx(0.03, abs=1e-6)

    await pipeline.stop()
