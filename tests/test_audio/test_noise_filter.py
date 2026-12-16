import numpy as np
import pytest
from boardmeet_stt.audio.noise_filter import HighPassFilter


def generate_sine_wave_pcm(freq_hz: float, duration_sec: float = 1.0, sample_rate: int = 16000, amplitude: int = 10000) -> bytes:
    """Helper to generate a 16-bit mono PCM sine wave."""
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    samples = (np.sin(2 * np.pi * freq_hz * t) * amplitude).astype(np.int16)
    return samples.tobytes()


def calculate_rms(pcm_bytes: bytes, skip_samples: int = 800) -> float:
    """Calculate RMS amplitude of PCM bytes, skipping initial transient samples."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    steady_state = samples[skip_samples:]
    if len(steady_state) == 0:
        return 0.0
    return float(np.sqrt(np.mean(steady_state.astype(np.float64) ** 2)))


def test_output_length_matches_input():
    """Verify output byte length exactly matches input byte length."""
    hp_filter = HighPassFilter()
    # 100ms chunk = 1600 samples = 3200 bytes
    input_bytes = b"\x00\x01" * 1600
    output_bytes = hp_filter.filter_pcm_chunk(input_bytes)
    assert len(output_bytes) == len(input_bytes)


def test_empty_and_odd_bytes():
    """Verify empty input and odd byte lengths are handled cleanly."""
    hp_filter = HighPassFilter()
    assert hp_filter.filter_pcm_chunk(b"") == b""

    # Odd byte length: 3 bytes -> truncated to 2 bytes
    odd_bytes = b"\x00\x01\x02"
    result = hp_filter.filter_pcm_chunk(odd_bytes)
    assert len(result) == 2


def test_bypass_mode():
    """Verify that when enabled=False, audio passes through untouched."""
    hp_filter = HighPassFilter(enabled=False)
    input_bytes = generate_sine_wave_pcm(freq_hz=60, duration_sec=0.1)
    output_bytes = hp_filter.filter_pcm_chunk(input_bytes)
    assert output_bytes == input_bytes


def test_ac_hum_attenuation_60hz_and_50hz():
    """
    Verify attenuation of AC electrical hum and HVAC rumble.
    At 60Hz and 50Hz, power attenuation exceeds 90% (>15dB - 20dB suppression).
    """
    hp_filter = HighPassFilter(sample_rate=16000, cutoff_hz=100.0)

    # 1. Test 50Hz (Indian/European grid hum)
    pcm_50hz = generate_sine_wave_pcm(freq_hz=50, duration_sec=1.0, amplitude=10000)
    filtered_50hz = hp_filter.filter_pcm_chunk(pcm_50hz)
    rms_in_50 = calculate_rms(pcm_50hz, skip_samples=800)
    rms_out_50 = calculate_rms(filtered_50hz, skip_samples=800)
    att_db_50 = 20 * np.log10(rms_in_50 / max(rms_out_50, 1e-9))
    power_reduction_50 = (1.0 - (rms_out_50 / rms_in_50) ** 2) * 100
    # 50Hz should be suppressed by >20dB and >95% power reduction
    assert att_db_50 > 20.0
    assert power_reduction_50 > 95.0

    # 2. Test 60Hz (US/HVAC hum)
    hp_filter.reset()
    pcm_60hz = generate_sine_wave_pcm(freq_hz=60, duration_sec=1.0, amplitude=10000)
    filtered_60hz = hp_filter.filter_pcm_chunk(pcm_60hz)
    rms_in_60 = calculate_rms(pcm_60hz, skip_samples=800)
    rms_out_60 = calculate_rms(filtered_60hz, skip_samples=800)
    att_db_60 = 20 * np.log10(rms_in_60 / max(rms_out_60, 1e-9))
    power_reduction_60 = (1.0 - (rms_out_60 / rms_in_60) ** 2) * 100
    # 60Hz should be heavily suppressed (>15dB attenuation and >95% power reduction)
    assert att_db_60 > 15.0
    assert power_reduction_60 > 90.0


def test_voice_preservation_440hz_and_1000hz():
    """
    Verify human vocal range frequencies (440Hz, 1000Hz) pass through with <0.5dB loss.
    """
    hp_filter = HighPassFilter(sample_rate=16000, cutoff_hz=100.0)

    for freq in [440, 1000]:
        hp_filter.reset()
        pcm_voice = generate_sine_wave_pcm(freq_hz=freq, duration_sec=1.0, amplitude=10000)
        filtered_voice = hp_filter.filter_pcm_chunk(pcm_voice)

        rms_in = calculate_rms(pcm_voice, skip_samples=800)
        rms_out = calculate_rms(filtered_voice, skip_samples=800)

        loss_db = abs(20 * np.log10(rms_in / max(rms_out, 1e-9)))
        assert loss_db < 0.5, f"Vocal tone {freq}Hz lost {loss_db:.3f}dB (expected <0.5dB loss)"


def test_streaming_state_continuity():
    """
    Verify filter state (sosfilt_zi) maintains continuity across 100ms streaming chunks,
    producing identical results to filtering the entire buffer at once.
    """
    # 1 second of mixed signal (60Hz hum + 500Hz voice)
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    signal = (np.sin(2 * np.pi * 60 * t) * 5000 + np.sin(2 * np.pi * 500 * t) * 5000).astype(np.int16)
    full_pcm = signal.tobytes()

    # 1. Filter all at once
    hp_filter_continuous = HighPassFilter()
    continuous_out = hp_filter_continuous.filter_pcm_chunk(full_pcm)

    # 2. Filter in 100ms chunks (1600 samples = 3200 bytes per chunk)
    hp_filter_streaming = HighPassFilter()
    chunk_size = 3200
    chunked_results = []
    for i in range(0, len(full_pcm), chunk_size):
        chunk = full_pcm[i : i + chunk_size]
        filtered_chunk = hp_filter_streaming.filter_pcm_chunk(chunk)
        assert len(filtered_chunk) == len(chunk)
        chunked_results.append(filtered_chunk)

    streaming_out = b"".join(chunked_results)

    # Verify byte lengths match
    assert len(streaming_out) == len(continuous_out)

    # Verify samples are identical between continuous and chunked processing (atol=1 due to int16 rounding)
    continuous_samples = np.frombuffer(continuous_out, dtype=np.int16)
    streaming_samples = np.frombuffer(streaming_out, dtype=np.int16)
    assert np.allclose(continuous_samples, streaming_samples, atol=1)


def test_filter_reset():
    """Verify reset() restores initial zero filter state."""
    hp_filter = HighPassFilter()
    pcm = generate_sine_wave_pcm(freq_hz=500, duration_sec=0.1)
    hp_filter.filter_pcm_chunk(pcm)

    # Filter state should no longer be zeros
    assert not np.all(hp_filter.zi == 0.0)

    # Reset
    hp_filter.reset()
    assert np.all(hp_filter.zi == 0.0)
