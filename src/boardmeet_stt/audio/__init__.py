"""
Audio Processing Engine (Phase 1):
- normalizer: 16kHz, 16-bit Mono PCM conversion and validation
- noise_filter: 100Hz High-Pass Butterworth DSP filter (HVAC/AC & rumble suppression)
- vad: Voice Activity Detection (30ms frame classification & silence gating)
- wav_recorder: Non-blocking async disk writer (Path A)
- stream_pipeline: Dual-path audio orchestrator
"""

from .normalizer import (
    validate_pcm_s16le,
    stereo_to_mono,
    resample_pcm,
    normalize_pcm,
    transcode_container_to_pcm,
    transcode_to_wav_16k_mono,
)
from .noise_filter import HighPassFilter
from .vad import VoiceActivityDetector, VADFrame, SilenceMetrics
from .wav_recorder import AsyncWAVRecorder
from .stream_pipeline import AudioStreamPipeline

__all__ = [
    "validate_pcm_s16le",
    "stereo_to_mono",
    "resample_pcm",
    "normalize_pcm",
    "transcode_container_to_pcm",
    "transcode_to_wav_16k_mono",
    "HighPassFilter",
    "VoiceActivityDetector",
    "VADFrame",
    "SilenceMetrics",
    "AsyncWAVRecorder",
    "AudioStreamPipeline",
]
