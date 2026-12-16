import asyncio
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from .normalizer import normalize_pcm
from .noise_filter import HighPassFilter
from .vad import VoiceActivityDetector
from .wav_recorder import AsyncWAVRecorder

logger = logging.getLogger("boardmeet_stt.audio.stream_pipeline")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
FRAME_DURATION_MS = 30
BYTES_PER_SAMPLE = 2  # 16-bit PCM


class AudioStreamPipeline:
    """
    Dual-Path Audio Dispatcher & Stream Pipeline Orchestrator (Phase 1.4+):
    Coordinates the boardroom live audio stream through a strictly enforced signal chain:
    [Raw Audio In]
        -> 1. normalizer: normalize_pcm(chunk) -> 16,000 Hz, 1-channel Mono PCM
        -> 2. noise_filter: HighPassFilter.filter_pcm_chunk(chunk) -> 100Hz HPF
        -> [Dual-Path Fan-out]:
            ├── Path A: AsyncWAVRecorder -> background disk write to meeting_<id>.wav
            └── Path B: VoiceActivityDetector -> 30ms slicing & silence gating -> stt_queue
    """

    def __init__(
        self,
        energy_threshold: float = 1500.0,
        tea_break_threshold_sec: float = 900.0,
        vad_mode: int = 2,
        use_webrtc_vad: bool = False,
        hpf_enabled: bool = True,
    ):
        self.energy_threshold = energy_threshold
        self.tea_break_threshold_sec = tea_break_threshold_sec
        self.vad_mode = max(0, min(3, int(vad_mode)))
        self.use_webrtc_vad = use_webrtc_vad
        self.hpf_enabled = bool(hpf_enabled)

        self.meeting_id: Optional[str] = None
        self.input_sample_rate: int = DEFAULT_SAMPLE_RATE
        self.input_channels: int = DEFAULT_CHANNELS

        self.recorder: Optional[AsyncWAVRecorder] = None
        self.hp_filter: Optional[HighPassFilter] = None
        self.vad: Optional[VoiceActivityDetector] = None
        self.stt_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=500)

        self._frame_bytes = int(16000 * (FRAME_DURATION_MS / 1000.0)) * BYTES_PER_SAMPLE  # 960 bytes
        self._remainder_bytes: bytearray = bytearray()

        self._speech_frames_count: int = 0
        self._silence_frames_count: int = 0
        self._continuous_silence_sec: float = 0.0
        self._tea_breaks_count: int = 0
        self._in_tea_break: bool = False
        self._pending_skipped_silence_sec: float = 0.0

    async def initialize(
        self,
        meeting_id: str,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        output_dir: Optional[str] = None,
    ) -> None:
        """Initializes pipeline components for a new meeting session."""
        self.meeting_id = meeting_id
        self.input_sample_rate = sample_rate
        self.input_channels = channels

        recorder_dir = output_dir if output_dir else "storage/temp_audio"
        self.recorder = AsyncWAVRecorder(
            meeting_id=meeting_id,
            output_dir=recorder_dir,
            sample_rate=16000,
            channels=1,
            sampwidth=BYTES_PER_SAMPLE,
        )
        await self.recorder.start()

        self.hp_filter = HighPassFilter(sample_rate=16000, cutoff_hz=100.0, enabled=self.hpf_enabled)

        hangover = 5 if self.use_webrtc_vad else 0
        self.vad = VoiceActivityDetector(
            sample_rate=16000,
            frame_duration_ms=FRAME_DURATION_MS,
            mode=self.vad_mode,
            tea_break_threshold_sec=self.tea_break_threshold_sec,
            hangover_frames=hangover,
        )

        self.stt_queue = asyncio.Queue(maxsize=500)
        self._remainder_bytes.clear()
        self._speech_frames_count = 0
        self._silence_frames_count = 0
        self._continuous_silence_sec = 0.0
        self._tea_breaks_count = 0
        self._in_tea_break = False
        self._pending_skipped_silence_sec = 0.0

        logger.info(
            f"AudioStreamPipeline initialized for meeting '{meeting_id}' "
            f"(in: {sample_rate}Hz/{channels}ch -> out: 16000Hz/1ch, webrtc_vad={self.use_webrtc_vad})."
        )

    def consume_skipped_silence_sec(self, min_threshold_sec: float = 0.0) -> float:
        """
        Atomically read and clear accumulated skipped silence once threshold is met.

        When ``min_threshold_sec`` > 0 and accumulated silence is below that threshold,
        returns ``0.0`` while retaining the fractional balance so repeated short VAD
        pauses accumulate accurately instead of being dropped.
        """
        if min_threshold_sec > 0.0 and (self._pending_skipped_silence_sec + 1e-9) < min_threshold_sec:
            return 0.0
        skipped = self._pending_skipped_silence_sec
        self._pending_skipped_silence_sec = 0.0
        return skipped

    def _enqueue_stt_bounded(self, item: Optional[bytes]) -> None:
        """Non-blocking bounded enqueue; evicts oldest frame if downstream STT stalls."""
        if self.stt_queue.full():
            try:
                self.stt_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.stt_queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    async def enqueue_stt_stop(self) -> None:
        """Signal any downstream STT consumer reading `stt_queue` to drain and stop."""
        self._enqueue_stt_bounded(None)

    async def _record_frame_decision(
        self,
        frame_bytes: bytes,
        is_speech: bool,
        active_speech_frames: List[bytes],
    ) -> None:
        """Update counters, silence timers, tea-break state, and Path B STT queue."""
        frame_duration_sec = FRAME_DURATION_MS / 1000.0
        if is_speech:
            self._speech_frames_count += 1
            self._continuous_silence_sec = 0.0
            self._in_tea_break = False
            self._enqueue_stt_bounded(frame_bytes)
            active_speech_frames.append(frame_bytes)
            return

        self._silence_frames_count += 1
        self._continuous_silence_sec += frame_duration_sec
        self._pending_skipped_silence_sec += frame_duration_sec
        if not self._in_tea_break and self._continuous_silence_sec >= self.tea_break_threshold_sec:
            self._in_tea_break = True
            self._tea_breaks_count += 1
            logger.info(
                f"Boardroom tea-break detected in meeting '{self.meeting_id}'! "
                f"Continuous silence: {self._continuous_silence_sec:.1f}s."
            )

    def get_metrics(self) -> Dict[str, Any]:
        """Return live pipeline and Path A / Path B telemetry snapshot without mutating state."""
        frames_written = self.recorder._frames_written if self.recorder is not None else 0
        wav_duration_s = round(frames_written / 16000.0, 2)
        return {
            "input_sample_rate": self.input_sample_rate,
            "input_channels": self.input_channels,
            "hpf_enabled": self.hp_filter.enabled if self.hp_filter is not None else self.hpf_enabled,
            "use_webrtc_vad": self.use_webrtc_vad,
            "vad_mode": self.vad_mode,
            "energy_threshold": self.energy_threshold,
            "tea_break_threshold_sec": self.tea_break_threshold_sec,
            "speech_frames": self._speech_frames_count,
            "silence_frames": self._silence_frames_count,
            "total_speech_s": round(self._speech_frames_count * (FRAME_DURATION_MS / 1000.0), 2),
            "total_silence_s": round(self._silence_frames_count * (FRAME_DURATION_MS / 1000.0), 2),
            "continuous_silence_s": round(self._continuous_silence_sec, 2),
            "in_tea_break": self._in_tea_break,
            "tea_breaks": self._tea_breaks_count,
            "qsize": self.stt_queue.qsize(),
            "wav_frames_written": frames_written,
            "wav_duration_s": wav_duration_s,
        }

    async def process_chunk(
        self,
        raw_bytes: bytes,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
    ) -> List[bytes]:
        """
        Processes a streaming chunk of raw audio:
        1. Normalizes to 16kHz mono PCM.
        2. Applies 100Hz High-Pass filter.
        3. Fans out to Path A (WAV recorder disk write).
        4. Fans out to Path B (30ms slicing & VAD gating -> stt_queue).
        """
        if not raw_bytes:
            return []

        if self.recorder is None or self.hp_filter is None or self.vad is None:
            raise RuntimeError("AudioStreamPipeline is not initialized. Call await initialize(...) first.")

        # Step 1: Normalize audio to 16,000 Hz, 1-channel Mono PCM
        in_sr = sample_rate or self.input_sample_rate
        in_ch = channels or self.input_channels
        normalized = normalize_pcm(raw_bytes, sample_rate=in_sr, channels=in_ch)

        # Step 2: 100Hz HPF noise filtering (HVAC / mechanical rumble suppression)
        filtered = self.hp_filter.filter_pcm_chunk(normalized)

        # Step 3 (Path A): Master Recording - write unbroken audio to disk
        await self.recorder.write(filtered)

        # Step 4 (Path B): Slice into 30ms frames and classify speech for live STT
        active_speech_frames: List[bytes] = []

        if self.use_webrtc_vad:
            vad_frames = self.vad.feed_chunk(filtered)
            for vf in vad_frames:
                samples = np.frombuffer(vf.data, dtype=np.int16)
                rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
                is_speech = vf.is_speech or bool(rms > self.energy_threshold)
                await self._record_frame_decision(vf.data, is_speech, active_speech_frames)
        else:
            self._remainder_bytes.extend(filtered)
            while len(self._remainder_bytes) >= self._frame_bytes:
                frame_bytes = bytes(self._remainder_bytes[: self._frame_bytes])
                del self._remainder_bytes[: self._frame_bytes]

                samples = np.frombuffer(frame_bytes, dtype=np.int16)
                rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
                is_speech = bool(rms > self.energy_threshold)
                await self._record_frame_decision(frame_bytes, is_speech, active_speech_frames)

        return active_speech_frames

    async def stop(self) -> Dict[str, Any]:
        """Gracefully stops the pipeline, flushes recorder queue, finalizes WAV file, and returns metrics."""
        recorder_metrics: Dict[str, Any] = {}
        if self.recorder is not None:
            recorder_metrics = await self.recorder.close()

        total_speech_s = round(self._speech_frames_count * (FRAME_DURATION_MS / 1000.0), 3)
        total_silence_s = round(self._silence_frames_count * (FRAME_DURATION_MS / 1000.0), 3)

        pipeline_metrics = {
            "path": recorder_metrics.get("path"),
            "wav_path": recorder_metrics.get("path"),
            "duration_s": recorder_metrics.get("duration_s", 0.0),
            "size_bytes": recorder_metrics.get("size_bytes", 0),
            "frames": recorder_metrics.get("frames", 0),
            "speech_frames": self._speech_frames_count,
            "silence_frames": self._silence_frames_count,
            "total_speech_s": total_speech_s,
            "total_silence_s": total_silence_s,
            "tea_breaks": self._tea_breaks_count,
            "tea_break_count": self._tea_breaks_count,
        }

        logger.info(
            f"AudioStreamPipeline stopped for meeting '{self.meeting_id}': "
            f"duration={pipeline_metrics['duration_s']}s, speech_frames={self._speech_frames_count}, "
            f"tea_breaks={self._tea_breaks_count}."
        )
        return pipeline_metrics

    def reset(self) -> None:
        """Resets all internal buffers, filter states, and metrics."""
        if self.hp_filter is not None:
            self.hp_filter.reset()
        if self.vad is not None:
            self.vad.reset()

        self._remainder_bytes.clear()
        self.stt_queue = asyncio.Queue(maxsize=500)
        self._speech_frames_count = 0
        self._silence_frames_count = 0
        self._continuous_silence_sec = 0.0
        self._tea_breaks_count = 0
        self._in_tea_break = False
        self._pending_skipped_silence_sec = 0.0
        self.recorder = None
        self.hp_filter = None
        self.vad = None
        logger.debug("AudioStreamPipeline state reset.")
