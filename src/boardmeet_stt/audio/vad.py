import collections
from dataclasses import dataclass
import logging
from typing import List, Optional
import numpy as np

try:
    import webrtcvad
    WEBRTC_AVAILABLE = True
except ImportError:
    webrtcvad = None
    WEBRTC_AVAILABLE = False

logger = logging.getLogger("boardmeet_stt.audio.vad")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_DURATION_MS = 30
DEFAULT_VAD_MODE = 2  # 0: Quality, 1: Low bitrate, 2: Aggressive, 3: Very aggressive
DEFAULT_TEA_BREAK_THRESHOLD_SEC = 900.0  # 15 minutes of continuous silence
DEFAULT_HANGOVER_FRAMES = 10  # 300ms hangover window (10 * 30ms) to prevent speech clipping


@dataclass
class VADFrame:
    """Classified 30ms audio frame with speech gating and timestamp."""
    data: bytes
    timestamp_sec: float
    is_speech: bool
    confidence: float


@dataclass
class SilenceMetrics:
    """Real-time tracking of speaker activity and boardroom silence."""
    continuous_silence_sec: float
    total_silence_sec: float
    total_speech_sec: float
    in_tea_break: bool
    tea_break_count: int


class VoiceActivityDetector:
    """
    WebRTC Voice Activity Detection (VAD) & Boardroom Silence/Break Tracker:
    - Slices arbitrary incoming audio streams into exact 30ms PCM frames (480 samples @ 16kHz).
    - Classifies speech vs. non-speech frames using WebRTC VAD (with energy fallback).
    - Employs a sliding hangover ring buffer to smooth speech transitions and prevent word truncation.
    - Tracks continuous silence to identify 15-minute tea breaks or meeting recesses.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_duration_ms: int = DEFAULT_FRAME_DURATION_MS,
        mode: int = DEFAULT_VAD_MODE,
        tea_break_threshold_sec: float = DEFAULT_TEA_BREAK_THRESHOLD_SEC,
        hangover_frames: int = DEFAULT_HANGOVER_FRAMES,
        min_speech_ratio: float = 0.3,
    ):
        if frame_duration_ms not in (10, 20, 30):
            raise ValueError(f"WebRTC VAD requires frame_duration_ms to be 10, 20, or 30. Got {frame_duration_ms}.")
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError(f"WebRTC VAD requires sample_rate to be 8000, 16000, 32000, or 48000. Got {sample_rate}.")
        if not (0 <= mode <= 3):
            raise ValueError(f"VAD mode must be between 0 (least aggressive) and 3 (most aggressive). Got {mode}.")

        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_duration_sec = frame_duration_ms / 1000.0
        self.mode = mode
        self.tea_break_threshold_sec = tea_break_threshold_sec
        self.hangover_frames = hangover_frames
        self.min_speech_ratio = min_speech_ratio

        # SAMPLES: e.g. 16000 * 0.03 = 480 samples
        self.samples_per_frame = int(self.sample_rate * self.frame_duration_sec)
        # BYTES: 480 samples * 2 bytes = 960 bytes per 30ms frame
        self.bytes_per_frame = self.samples_per_frame * 2

        # Initialize WebRTC VAD instance
        self._vad = None
        if WEBRTC_AVAILABLE:
            try:
                self._vad = webrtcvad.Vad(self.mode)
            except Exception as exc:
                logger.warning(f"Failed to initialize webrtcvad: {exc}. Using energy fallback.")
                self._vad = None

        # Internal state buffers
        self._byte_buffer = bytearray()
        self._ring_buffer = collections.deque(maxlen=self.hangover_frames)
        self._current_timestamp = 0.0

        # Silence & break metrics
        self._continuous_silence_sec = 0.0
        self._total_silence_sec = 0.0
        self._total_speech_sec = 0.0
        self._in_tea_break = False
        self._tea_break_count = 0

    def reset(self) -> None:
        """Reset internal buffers and silence tracking between distinct meetings."""
        self._byte_buffer.clear()
        self._ring_buffer.clear()
        self._current_timestamp = 0.0
        self._continuous_silence_sec = 0.0
        self._total_silence_sec = 0.0
        self._total_speech_sec = 0.0
        self._in_tea_break = False
        self._tea_break_count = 0
        logger.debug("VoiceActivityDetector state reset.")

    def set_tea_break_threshold(self, seconds: float) -> None:
        """Dynamically configure the tea-break silence threshold in seconds."""
        if seconds <= 0:
            raise ValueError("Tea break threshold must be strictly positive.")
        self.tea_break_threshold_sec = seconds

    def _classify_raw_frame(self, frame_bytes: bytes) -> bool:
        """Classify a single exact 30ms frame using WebRTC VAD or fallback."""
        if self._vad is not None:
            try:
                return self._vad.is_speech(frame_bytes, self.sample_rate)
            except Exception as exc:
                logger.debug(f"WebRTC classification failed: {exc}, evaluating via energy fallback.")

        # High-performance Energy/RMS Fallback if WebRTC is unavailable
        samples = np.frombuffer(frame_bytes, dtype=np.int16)
        rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
        # Threshold: RMS > 350 (~ -39dB relative to full-scale int16)
        return bool(rms > 350.0)

    def feed_chunk(self, chunk_bytes: bytes) -> List[VADFrame]:
        """
        Feeds an arbitrary-length PCM byte chunk into the VAD pipeline.

        Args:
            chunk_bytes: 16-bit mono PCM bytes (can be any length, e.g. 100ms or 3200 bytes).

        Returns:
            List of classified 30ms VADFrame objects extracted from the stream.
        """
        if not chunk_bytes:
            return []

        self._byte_buffer.extend(chunk_bytes)
        frames: List[VADFrame] = []

        # Extract all available complete 30ms frames from the buffer
        while len(self._byte_buffer) >= self.bytes_per_frame:
            frame_bytes = bytes(self._byte_buffer[: self.bytes_per_frame])
            del self._byte_buffer[: self.bytes_per_frame]

            # 1. Raw frame classification
            raw_is_speech = self._classify_raw_frame(frame_bytes)
            self._ring_buffer.append(raw_is_speech)

            # 2. Window smoothing & hangover protection
            # Confidence is the ratio of active speech frames in the sliding window
            speech_count = sum(self._ring_buffer)
            total_window = len(self._ring_buffer)
            confidence = speech_count / max(total_window, 1)

            # Active if current frame is speech OR sliding hangover ratio exceeds threshold
            is_active_speech = raw_is_speech or (confidence >= self.min_speech_ratio)

            # 3. Update boardroom silence & tea-break tracking
            if is_active_speech:
                self._total_speech_sec += self.frame_duration_sec
                self._continuous_silence_sec = 0.0
                if self._in_tea_break:
                    self._in_tea_break = False
                    logger.info(f"Speech resumed after tea-break at timestamp {self._current_timestamp:.2f}s.")
            else:
                self._continuous_silence_sec += self.frame_duration_sec
                self._total_silence_sec += self.frame_duration_sec

                if not self._in_tea_break and self._continuous_silence_sec >= self.tea_break_threshold_sec:
                    self._in_tea_break = True
                    self._tea_break_count += 1
                    logger.warning(
                        f"Tea-break / recess detected! Continuous silence: {self._continuous_silence_sec:.1f}s "
                        f"(Threshold: {self.tea_break_threshold_sec:.1f}s). Total breaks: {self._tea_break_count}"
                    )

            # 4. Construct frame result
            frame = VADFrame(
                data=frame_bytes,
                timestamp_sec=round(self._current_timestamp, 3),
                is_speech=is_active_speech,
                confidence=round(confidence, 3),
            )
            frames.append(frame)
            self._current_timestamp += self.frame_duration_sec

        return frames

    def is_speech_chunk(self, chunk_bytes: bytes) -> bool:
        """
        Fast inspection helper to check if a standalone audio chunk contains speech.
        Does not mutate the streaming timeline state.
        """
        if not chunk_bytes:
            return False

        # If chunk is shorter than one frame, pad with zeros for classification
        if len(chunk_bytes) < self.bytes_per_frame:
            padded = chunk_bytes + b"\x00" * (self.bytes_per_frame - len(chunk_bytes))
            return self._classify_raw_frame(padded)

        # Evaluate over complete frames within the chunk
        for offset in range(0, len(chunk_bytes) - self.bytes_per_frame + 1, self.bytes_per_frame):
            frame = chunk_bytes[offset : offset + self.bytes_per_frame]
            if self._classify_raw_frame(frame):
                return True
        return False

    def get_metrics(self) -> SilenceMetrics:
        """Returns the current real-time silence, speech, and tea-break metrics."""
        return SilenceMetrics(
            continuous_silence_sec=round(self._continuous_silence_sec, 2),
            total_silence_sec=round(self._total_silence_sec, 2),
            total_speech_sec=round(self._total_speech_sec, 2),
            in_tea_break=self._in_tea_break,
            tea_break_count=self._tea_break_count,
        )
