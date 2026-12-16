import io
import logging
import subprocess
from typing import Optional
import wave
import numpy as np

logger = logging.getLogger("boardmeet_stt.audio.normalizer")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
BYTES_PER_SAMPLE = 2  # 16-bit PCM
MAX_TRANSCODE_INPUT_BYTES = 15 * 1024 * 1024  # 15 MB cap for in-memory ffmpeg pipe


def validate_pcm_s16le(chunk: bytes) -> bool:
    """
    Validates that the byte buffer contains valid 16-bit PCM samples.
    Length must be non-empty and divisible by 2.
    """
    if not chunk:
        return False
    return len(chunk) % BYTES_PER_SAMPLE == 0


def stereo_to_mono(stereo_pcm_bytes: bytes) -> bytes:
    """
    Converts 2-channel 16-bit interleaved PCM to 1-channel mono PCM
    by computing the channel average: (Left + Right) // 2.
    """
    if not stereo_pcm_bytes:
        return b""

    # Each frame has 2 samples (Left, Right) * 2 bytes = 4 bytes
    if len(stereo_pcm_bytes) % 4 != 0:
        logger.warning(f"Stereo PCM length {len(stereo_pcm_bytes)} not divisible by 4, truncating remainder.")
        stereo_pcm_bytes = stereo_pcm_bytes[: len(stereo_pcm_bytes) - (len(stereo_pcm_bytes) % 4)]

    samples = np.frombuffer(stereo_pcm_bytes, dtype=np.int16).reshape(-1, 2)
    mono_samples = (samples.astype(np.int32).sum(axis=1) // 2).astype(np.int16)
    return mono_samples.tobytes()


def resample_pcm(pcm_bytes: bytes, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> bytes:
    """
    Resamples single-channel 16-bit PCM from orig_sr to target_sr.
    Uses polyphase filtering via scipy if available, or high-quality linear interpolation.
    """
    if not pcm_bytes or orig_sr == target_sr:
        return pcm_bytes

    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    num_orig = len(samples)
    if num_orig == 0:
        return b""

    num_target = int(round(num_orig * (target_sr / orig_sr)))

    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(target_sr, orig_sr)
        up = target_sr // g
        down = orig_sr // g
        resampled = resample_poly(samples, up, down).astype(np.int16)
        return resampled.tobytes()
    except (ImportError, Exception):
        # Fallback to high-speed numpy linear interpolation
        orig_indices = np.linspace(0, num_orig - 1, num_orig)
        target_indices = np.linspace(0, num_orig - 1, num_target)
        resampled = np.interp(target_indices, orig_indices, samples).astype(np.int16)
        return resampled.tobytes()


def normalize_pcm(
    pcm_bytes: bytes,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS
) -> bytes:
    """
    Enforces the Golden Standard:
    Converts any PCM audio buffer into strictly 16000Hz, 1-channel mono, 16-bit PCM.
    """
    if not validate_pcm_s16le(pcm_bytes):
        raise ValueError("Invalid PCM bytes: length must be non-empty and divisible by 2.")

    # 1. Convert stereo to mono if needed
    if channels == 2:
        pcm_bytes = stereo_to_mono(pcm_bytes)
    elif channels > 2:
        raise ValueError(f"Unsupported channel count: {channels}. Expected 1 or 2.")

    # 2. Resample if sample rate differs from 16,000 Hz
    if sample_rate != TARGET_SAMPLE_RATE:
        pcm_bytes = resample_pcm(pcm_bytes, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)

    return pcm_bytes


def _run_ffmpeg_to_pcm(container_bytes: bytes, fallback_raw_on_missing_ffmpeg: bool) -> bytes:
    """Decode arbitrary compressed/container audio bytes into raw 16kHz mono s16le PCM via stdin/stdout pipe."""
    if not container_bytes:
        return b""
    if len(container_bytes) > MAX_TRANSCODE_INPUT_BYTES:
        raise ValueError(
            f"Audio container input ({len(container_bytes)} bytes) exceeds maximum allowed "
            f"size ({MAX_TRANSCODE_INPUT_BYTES} bytes)."
        )

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-ac", str(TARGET_CHANNELS),
        "pipe:1",
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_data, stderr_data = process.communicate(input=container_bytes, timeout=15.0)
        if process.returncode != 0:
            raise RuntimeError(f"FFmpeg transcoding failed: {stderr_data.decode(errors='ignore')}")
        return stdout_data
    except FileNotFoundError as exc:
        if fallback_raw_on_missing_ffmpeg:
            logger.warning("ffmpeg binary not found in PATH; falling back to raw PCM assumption.")
            return container_bytes
        raise RuntimeError(
            "ffmpeg binary is required to decode non-WAV audio uploads (WebM/OGG/MP3/M4A)."
        ) from exc
    except Exception as exc:
        logger.error(f"Error transcoding audio stream: {exc}")
        raise


def transcode_container_to_pcm(container_bytes: bytes) -> bytes:
    """
    Decodes compressed audio containers (WebM, Opus, OGG, MP3, M4A, WAV headers)
    into raw 16kHz mono pcm_s16le bytes via in-memory ffmpeg streaming pipe.
    """
    return _run_ffmpeg_to_pcm(container_bytes, fallback_raw_on_missing_ffmpeg=True)


def transcode_to_wav_16k_mono(audio_bytes: bytes) -> bytes:
    """
    Decode browser-recorded or uploaded compressed audio (.webm/.ogg/.mp3/.m4a/.wav)
    strictly in-memory into an uncompressed 16kHz, 16-bit mono WAV byte buffer (zero disk files).
    """
    if not audio_bytes:
        raise ValueError("Audio input is empty.")
    pcm_bytes = _run_ffmpeg_to_pcm(audio_bytes, fallback_raw_on_missing_ffmpeg=False)
    if not validate_pcm_s16le(pcm_bytes):
        raise RuntimeError("Decoded audio produced empty or invalid 16-bit PCM stream.")

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(BYTES_PER_SAMPLE)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return wav_buf.getvalue()
