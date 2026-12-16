import logging
from typing import Optional
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

logger = logging.getLogger("boardmeet_stt.audio.noise_filter")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CUTOFF_HZ = 100.0
DEFAULT_ORDER = 4


class HighPassFilter:
    """
    100Hz High-Pass Butterworth Filter (DSP):
    Suppresses boardroom HVAC/AC hum (50Hz–80Hz), table tapping, and mechanical
    rumble while preserving human speech fundamentals (>100Hz).

    Maintains filter state (sosfilt_zi) across streaming chunks to prevent
    click/pop artifacts at chunk boundaries.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        cutoff_hz: float = DEFAULT_CUTOFF_HZ,
        order: int = DEFAULT_ORDER,
        enabled: bool = True,
    ):
        self.sample_rate = sample_rate
        self.cutoff_hz = cutoff_hz
        self.order = order
        self.enabled = enabled

        # 4th-order Butterworth high-pass filter in Second-Order Sections (SOS) format
        self.sos = butter(
            N=self.order,
            Wn=self.cutoff_hz,
            btype="highpass",
            fs=self.sample_rate,
            output="sos",
        )
        # Initialize filter state with zeros to avoid DC step transient on initial chunk
        self._initial_zi = sosfilt_zi(self.sos) * 0.0
        self.zi = self._initial_zi.copy()
        self._remainder_byte: bytes = b""

    def reset(self) -> None:
        """Reset internal filter state between meetings or distinct audio streams."""
        self.zi = self._initial_zi.copy()
        self._remainder_byte = b""
        logger.debug("HighPassFilter state reset.")

    def filter_pcm_chunk(self, chunk_bytes: bytes) -> bytes:
        """
        Filters a streaming chunk of raw 16kHz mono 16-bit PCM bytes.

        Args:
            chunk_bytes: Raw 16-bit PCM audio bytes (little-endian).

        Returns:
            Filtered 16-bit PCM bytes with exact same length as input.
        """
        if not chunk_bytes and not self._remainder_byte:
            return b""

        if not self.enabled:
            return chunk_bytes

        # Prepend any buffered odd byte from previous chunk
        if self._remainder_byte:
            chunk_bytes = self._remainder_byte + chunk_bytes
            self._remainder_byte = b""

        # Preserve leftover odd byte for next streaming chunk to prevent phase misalignment
        if len(chunk_bytes) % 2 != 0:
            self._remainder_byte = chunk_bytes[-1:]
            chunk_bytes = chunk_bytes[:-1]

        if len(chunk_bytes) == 0:
            return b""

        # 1. Convert to float32 for high-precision DSP calculations
        samples = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32)

        # 2. Apply SOS filter maintaining state across chunks
        filtered, self.zi = sosfilt(self.sos, samples, zi=self.zi)

        # 3. Clip to int16 dynamic range to prevent numerical overflow wrap-around
        clipped = np.clip(filtered, -32768.0, 32767.0)

        # 4. Convert back to raw int16 PCM bytes
        return clipped.astype(np.int16).tobytes()
