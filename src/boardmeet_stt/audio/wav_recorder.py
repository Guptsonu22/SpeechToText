import asyncio
import logging
import os
import wave
from typing import Any, Dict, Optional

logger = logging.getLogger("boardmeet_stt.audio.wav_recorder")

DEFAULT_OUTPUT_DIR = "storage/temp_audio"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_SAMPWIDTH = 2  # 16-bit PCM (pcm_s16le)


class AsyncWAVRecorder:
    """
    Non-blocking Async WAV Recorder (Path A):
    Continuously streams 16kHz mono 16-bit PCM audio to disk at
    `storage/temp_audio/meeting_<meeting_id>.wav` using an in-memory queue
    and a background consumer thread so the FastAPI async event loop is never blocked.
    """

    def __init__(
        self,
        meeting_id: str,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        sampwidth: int = DEFAULT_SAMPWIDTH,
    ):
        self.meeting_id = meeting_id
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.channels = channels
        self.sampwidth = sampwidth

        from pathlib import Path
        from boardmeet_stt.core.config import settings
        from boardmeet_stt.core.security import validate_meeting_id

        validate_meeting_id(meeting_id, allow_spaces=False)
        self.filename = f"meeting_{meeting_id}.wav"
        self.file_path = os.path.join(self.output_dir, self.filename)
        root_dir = Path(self.output_dir).resolve()
        resolved_target = Path(self.file_path).resolve()
        if not resolved_target.is_relative_to(root_dir):
            raise ValueError(f"Unsafe recording path escapes storage directory: {self.file_path}")

        self._queue: Optional[asyncio.Queue[Optional[bytes]]] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._file: Optional[wave.Wave_write] = None
        self._frames_written: int = 0
        self._started: bool = False
        self._closed: bool = False
        self._metrics: Dict[str, Any] = {}

    @property
    def is_active(self) -> bool:
        """Returns True if recorder is started and not yet closed."""
        return self._started and not self._closed

    async def start(self) -> None:
        """
        Initializes storage directory, opens WAV file handle, and spawns
        the background consumer worker task.
        """
        if self._started:
            return

        # Ensure target directory exists automatically
        await asyncio.to_thread(os.makedirs, self.output_dir, exist_ok=True)

        # Open WAV file handle in thread to prevent blocking event loop on disk I/O
        self._file = await asyncio.to_thread(self._open_wave_file, self.file_path)

        from boardmeet_stt.core.config import settings as _settings
        self._queue = asyncio.Queue(maxsize=max(10, _settings.MAX_AUDIO_QUEUE_FRAMES))
        self._frames_written = 0
        self._closed = False
        self._started = True

        # Launch background consumer task
        self._worker_task = asyncio.create_task(self._consume_queue())
        logger.info(f"AsyncWAVRecorder started for meeting '{self.meeting_id}' -> {self.file_path}")

    def _open_wave_file(self, path: str) -> wave.Wave_write:
        """Synchronous wave file creation with standard PCM header."""
        wf = wave.open(path, "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.sampwidth)
        wf.setframerate(self.sample_rate)
        return wf

    async def write(self, chunk: bytes) -> None:
        """
        Non-blocking enqueue of raw PCM audio bytes to be written to disk.

        Args:
            chunk: Raw 16-bit mono PCM bytes.
        """
        if self._closed:
            raise RuntimeError(f"AsyncWAVRecorder for meeting '{self.meeting_id}' is already closed.")

        if not self._started:
            await self.start()

        if not chunk:
            return

        assert self._queue is not None
        await self._queue.put(chunk)

    async def _consume_queue(self) -> None:
        """
        Background worker that continuously pulls PCM chunks from the queue
        and writes them to the WAV file via asyncio.to_thread.
        """
        assert self._queue is not None
        bytes_per_frame = self.channels * self.sampwidth

        while True:
            chunk = await self._queue.get()
            if chunk is None:
                # Sentinel received: stop consumer
                self._queue.task_done()
                break

            try:
                if self._file is not None and chunk:
                    await asyncio.to_thread(self._file.writeframes, chunk)
                    self._frames_written += len(chunk) // bytes_per_frame
            except Exception as exc:
                logger.error(f"Error writing chunk in AsyncWAVRecorder for '{self.meeting_id}': {exc}", exc_info=True)
            finally:
                self._queue.task_done()

    async def close(self) -> Dict[str, Any]:
        """
        Gracefully flushes any remaining buffered chunks, finalizes the WAV
        header, closes the file handle, and returns recorded metrics.

        Returns:
            Dictionary containing 'path', 'duration_s', 'size_bytes', and 'frames'.
        """
        if self._closed:
            return self._metrics

        self._closed = True

        # Signal consumer worker to terminate by enqueuing sentinel
        if self._queue is not None and self._started:
            await self._queue.put(None)

        if self._worker_task is not None:
            await self._worker_task
            self._worker_task = None

        # Finalize and close wave file in thread
        if self._file is not None:
            await asyncio.to_thread(self._file.close)
            self._file = None

        duration_s = self._frames_written / self.sample_rate if self.sample_rate > 0 else 0.0
        size_bytes = os.path.getsize(self.file_path) if os.path.exists(self.file_path) else 0

        self._metrics = {
            "path": self.file_path,
            "duration_s": round(duration_s, 4),
            "size_bytes": size_bytes,
            "frames": self._frames_written,
        }

        logger.info(
            f"AsyncWAVRecorder closed for meeting '{self.meeting_id}': "
            f"duration={duration_s:.2f}s, size={size_bytes} bytes."
        )
        return self._metrics

    async def __aenter__(self) -> "AsyncWAVRecorder":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
