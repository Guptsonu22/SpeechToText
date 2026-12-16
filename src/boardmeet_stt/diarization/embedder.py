from __future__ import annotations

from abc import ABC, abstractmethod
import io
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import wave

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from boardmeet_stt.audio.normalizer import normalize_pcm
from boardmeet_stt.core.config import settings
from boardmeet_stt.diarization.enrollment import (
    EMBEDDING_DIMENSION,
    LEGACY_EMBEDDING_DIMENSION,
    SUPPORTED_EMBEDDING_DIMENSIONS,
    WESPEAKER_EMBEDDING_DIMENSION,
    average_embeddings,
    l2_normalize,
)

logger = logging.getLogger("boardmeet_stt.diarization.embedder")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPWIDTH = 2
MIN_WAVEFORM_SAMPLES = 400  # ~25ms minimum window at 16kHz
DEFAULT_EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError(
            "PyTorch ('torch') is not installed. Install `boardmeet-stt[worker]` for neural embeddings."
        )
    return torch


def _validate_waveform_tensor(waveform: Any) -> None:
    """Validate finite, non-silent waveform tensor/array with minimum receptive-field length."""
    if torch is not None and isinstance(waveform, torch.Tensor):
        if waveform.numel() == 0 or not bool(torch.isfinite(waveform).all().item()):
            raise ValueError("Cannot extract speaker embedding from empty or non-finite audio waveform.")
        if waveform.shape[-1] < MIN_WAVEFORM_SAMPLES:
            raise ValueError(
                f"Audio clip too short ({waveform.shape[-1]} samples); minimum {MIN_WAVEFORM_SAMPLES} samples (~25ms) required."
            )
        if float(torch.max(torch.abs(waveform)).item()) == 0.0:
            raise ValueError("Cannot extract speaker embedding from silent/empty audio waveform.")
        return

    arr = np.asarray(waveform)
    if arr.size == 0 or not bool(np.isfinite(arr).all()):
        raise ValueError("Cannot extract speaker embedding from empty or non-finite audio waveform.")
    if arr.shape[-1] < MIN_WAVEFORM_SAMPLES:
        raise ValueError(
            f"Audio clip too short ({arr.shape[-1]} samples); minimum {MIN_WAVEFORM_SAMPLES} samples (~25ms) required."
        )
    if float(np.max(np.abs(arr))) == 0.0:
        raise ValueError("Cannot extract speaker embedding from silent/empty audio waveform.")


class AudioTensorLoader:
    """
    Cross-platform, codec-free WAV/PCM loader producing Pyannote-compatible
    `{"waveform": torch.FloatTensor(1, N), "sample_rate": 16000}` payloads.
    Normalizes arbitrary sample rates and stereo inputs via Phase 1.1 `normalize_pcm()`.
    """

    @staticmethod
    def load_pcm_as_tensor(
        pcm_bytes: bytes,
        sample_rate: int = TARGET_SAMPLE_RATE,
        channels: int = TARGET_CHANNELS,
    ) -> Tuple[Dict[str, Any], float]:
        """Convert raw signed 16-bit PCM bytes into normalized 16kHz mono float tensor."""
        if not pcm_bytes:
            raise ValueError("Cannot load empty PCM audio buffer.")

        normalized_pcm = normalize_pcm(pcm_bytes, sample_rate=sample_rate, channels=channels)
        samples_i16 = np.frombuffer(normalized_pcm, dtype=np.int16)
        num_samples = len(samples_i16)
        if num_samples == 0:
            raise ValueError("Normalized PCM audio contains zero samples.")

        samples_f32 = (samples_i16.astype(np.float32) / 32768.0).copy()
        waveform = (
            torch.from_numpy(samples_f32).unsqueeze(0)
            if torch is not None
            else samples_f32[np.newaxis, :]
        )
        duration_sec = round(num_samples / float(TARGET_SAMPLE_RATE), 4)
        return {"waveform": waveform, "sample_rate": TARGET_SAMPLE_RATE}, duration_sec

    @staticmethod
    def load_wav_as_tensor(
        wav_source: Union[bytes, bytearray, str, Path, os.PathLike],
    ) -> Tuple[Dict[str, Any], float]:
        """Read a WAV file path or raw WAV bytes into an in-memory 16kHz mono float tensor."""
        if isinstance(wav_source, (bytes, bytearray)):
            stream: Any = io.BytesIO(wav_source)
            with wave.open(stream, "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sample_rate = wf.getframerate()
                pcm_frames = wf.readframes(wf.getnframes())
        else:
            wav_path = Path(wav_source)
            if not wav_path.is_file():
                raise FileNotFoundError(f"WAV audio file not found: '{wav_path}'")
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sample_rate = wf.getframerate()
                pcm_frames = wf.readframes(wf.getnframes())

        if sampwidth != TARGET_SAMPWIDTH:
            raise ValueError(
                f"Unsupported WAV sample width: {sampwidth * 8}-bit. Expected 16-bit PCM."
            )

        return AudioTensorLoader.load_pcm_as_tensor(
            pcm_frames,
            sample_rate=sample_rate,
            channels=channels,
        )


class BaseSpeakerEmbedder(ABC):
    """Abstract adapter interface for 512-dimensional voice embedding extraction."""

    dimension: int = EMBEDDING_DIMENSION

    @abstractmethod
    def extract_from_tensor(self, audio_dict: Dict[str, Any]) -> List[float]:
        """Extract an L2-normalized 512-dim embedding vector from a waveform dictionary."""
        pass

    def extract_from_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int = TARGET_SAMPLE_RATE,
        channels: int = TARGET_CHANNELS,
    ) -> List[float]:
        """Extract L2-normalized 512-dim embedding directly from raw 16-bit PCM bytes."""
        audio_dict, _ = AudioTensorLoader.load_pcm_as_tensor(
            pcm_bytes, sample_rate=sample_rate, channels=channels
        )
        return self.extract_from_tensor(audio_dict)

    def extract_from_wav(
        self,
        wav_source: Union[bytes, bytearray, str, Path, os.PathLike],
    ) -> List[float]:
        """Extract L2-normalized 512-dim embedding directly from a WAV file path or bytes."""
        audio_dict, _ = AudioTensorLoader.load_wav_as_tensor(wav_source)
        return self.extract_from_tensor(audio_dict)

    def extract_pooled_from_chunks(
        self,
        pcm_chunks: Sequence[bytes],
        sample_rate: int = TARGET_SAMPLE_RATE,
        channels: int = TARGET_CHANNELS,
    ) -> List[float]:
        """Extract embeddings per audio chunk and return their duration-weighted L2-normalized centroid."""
        weighted_vecs: List[np.ndarray] = []
        last_error: Optional[Exception] = None
        for chunk in pcm_chunks:
            if not chunk:
                continue
            try:
                vec = self.extract_from_pcm(chunk, sample_rate=sample_rate, channels=channels)
            except (ValueError, RuntimeError) as exc:
                # Skip ultra-short fragments that yield single-frame NaN std in pooling; fallback below
                last_error = exc
                continue
            weighted_vecs.append(np.asarray(vec, dtype=np.float64) * float(len(chunk)))

        if not weighted_vecs:
            if len(pcm_chunks) > 1:
                combined = b"".join(c for c in pcm_chunks if c)
                if combined:
                    return self.extract_from_pcm(combined, sample_rate=sample_rate, channels=channels)
            if last_error is not None:
                raise last_error
            raise ValueError("No non-empty PCM chunks provided for pooled embedding extraction.")

        if len(weighted_vecs) == 1:
            return l2_normalize(weighted_vecs[0].tolist())
        centroid = np.sum(weighted_vecs, axis=0)
        return l2_normalize(centroid.tolist())


class PyannoteSpeakerEmbedder(BaseSpeakerEmbedder):
    """
    Production neural speaker embedder via Pyannote 4.x Inference
    (defaults to unified 256-dim `pyannote/wespeaker-voxceleb-resnet34-LM`,
    supporting configurable 256-dim WeSpeaker or 512-dim legacy `pyannote/embedding`).
    Lazy-loads weights thread-safely and automatically selects CUDA when available.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        hf_token: Optional[str] = None,
        device: Optional[str] = None,
        expected_dimension: Optional[int] = None,
    ):
        t = _require_torch()
        resolved_model = (model_id or settings.PYANNOTE_EMBEDDING_MODEL or DEFAULT_EMBEDDING_MODEL).strip()
        self.model_id = resolved_model or DEFAULT_EMBEDDING_MODEL
        self.hf_token = (hf_token if hf_token is not None else settings.HF_TOKEN or "").strip()
        if (
            isinstance(expected_dimension, int)
            and not isinstance(expected_dimension, bool)
            and expected_dimension > 0
        ):
            self._explicit_dimension: Optional[int] = int(expected_dimension)
            self.dimension = int(expected_dimension)
        else:
            self._explicit_dimension = None
            self.dimension = (
                WESPEAKER_EMBEDDING_DIMENSION
                if "wespeaker" in self.model_id.lower()
                else LEGACY_EMBEDDING_DIMENSION
            )
        if device:
            self.device = t.device(device)
        else:
            self.device = t.device("cuda" if t.cuda.is_available() else "cpu")

        self._lock = threading.Lock()
        self._inference: Any = None
        self._model_declared_dimension: bool = False

    def _ensure_loaded(self) -> Any:
        if self._inference is not None:
            return self._inference

        with self._lock:
            if self._inference is not None:
                return self._inference

            if not self.hf_token:
                raise ValueError(
                    "HF_TOKEN is required to load gated Pyannote embedding model "
                    f"'{self.model_id}'."
                )

            from pyannote.audio import Inference, Model

            logger.info(
                f"Loading Pyannote embedding model '{self.model_id}' on device='{self.device}'..."
            )
            model = Model.from_pretrained(self.model_id, token=self.hf_token, strict=False)
            if model is None:
                raise RuntimeError(
                    f"Failed to load Pyannote embedding model '{self.model_id}'. "
                    "Verify HF_TOKEN and gated model license access."
                )

            model_dim = getattr(model, "dimension", None)
            if (
                self._explicit_dimension is None
                and isinstance(model_dim, int)
                and not isinstance(model_dim, bool)
                and model_dim > 0
            ):
                self.dimension = int(model_dim)
                self._model_declared_dimension = True

            self._inference = Inference(model, window="whole", device=self.device)
            logger.info(
                f"Pyannote embedding model '{self.model_id}' ({self.dimension}-dim) loaded successfully."
            )
            return self._inference

    def extract_from_tensor(self, audio_dict: Dict[str, Any]) -> List[float]:
        waveform = audio_dict["waveform"]
        _validate_waveform_tensor(waveform)

        inference = self._ensure_loaded()
        raw_output = inference(audio_dict)
        if hasattr(raw_output, "data"):
            arr = np.asarray(raw_output.data, dtype=np.float64)
        else:
            arr = np.asarray(raw_output, dtype=np.float64)

        if arr.ndim == 2:
            arr = np.mean(arr, axis=0)
        arr = arr.reshape(-1)

        if len(arr) != self.dimension:
            if (
                self._explicit_dimension is None
                and not self._model_declared_dimension
                and len(arr) in SUPPORTED_EMBEDDING_DIMENSIONS
            ):
                logger.info(
                    f"Detected {len(arr)}-dim output for '{self.model_id}'; updating embedder dimension."
                )
                self.dimension = len(arr)
            else:
                raise RuntimeError(
                    f"Unexpected Pyannote embedding dimension for '{self.model_id}': "
                    f"expected {self.dimension}, got {len(arr)}."
                )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Pyannote embedding model produced non-finite (NaN/Inf) values for too-brief audio slice.")

        normalized = l2_normalize(arr.tolist())
        if all(v == 0.0 for v in normalized):
            raise RuntimeError("Pyannote embedding model produced a zero-norm vector.")
        return normalized


class MockSpeakerEmbedder(BaseSpeakerEmbedder):
    """
    Offline deterministic 512-dim spectral acoustic embedder for unit tests and dev workflows.
    RMS-normalizes the waveform before extracting log-spaced FFT harmonic energy across
    512 narrow frequency bins (50Hz-3500Hz), making embeddings volume-invariant while cleanly
    separating speakers with distinct pitch/timbre profiles.
    """

    def __init__(self, sample_rate: int = TARGET_SAMPLE_RATE):
        self.sample_rate = sample_rate

    def extract_from_tensor(self, audio_dict: Dict[str, Any]) -> List[float]:
        waveform = audio_dict["waveform"]
        _validate_waveform_tensor(waveform)
        sr = int(audio_dict.get("sample_rate", self.sample_rate))
        samples = (
            waveform.detach().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
        ).reshape(-1).astype(np.float64)

        # Strip DC bias so constant non-zero sensor offsets are rejected as silent
        samples = samples - np.mean(samples)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms <= 1e-7:
            raise ValueError("Cannot extract speaker embedding from silent or constant-DC audio.")

        # Normalize loudness and apply Hann window to reduce FFT spectral leakage
        unit_samples = samples / rms
        windowed = unit_samples * np.hanning(len(unit_samples))

        # Pad short clips cleanly so frequency resolution clearly separates close vocal pitches
        n_fft = max(4096, 1 << int(np.ceil(np.log2(len(windowed)))))
        spectrum = np.abs(np.fft.rfft(windowed, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

        # Normalize spectrum energy before interpolating onto 512 voice-band bins (50Hz - 3500Hz)
        spec_norm = float(np.linalg.norm(spectrum))
        if spec_norm > 0.0:
            spectrum = spectrum / spec_norm

        target_freqs = np.geomspace(50.0, 3500.0, num=self.dimension)
        band_energy = np.interp(target_freqs, freqs, spectrum)

        # Preserve sharp harmonic peaks and L2-normalize to 512-dim unit sphere
        features = np.power(band_energy, 1.2)
        return l2_normalize(features.tolist())


_PYANNOTE_EMBEDDER_CACHE: Dict[Tuple[str, str, str], PyannoteSpeakerEmbedder] = {}
_CACHE_LOCK = threading.Lock()


def get_speaker_embedder(
    provider: Optional[str] = None,
    hf_token: Optional[str] = None,
    device: Optional[str] = None,
    use_cache: bool = True,
    model_id: Optional[str] = None,
) -> BaseSpeakerEmbedder:
    """
    Instantiate a speaker embedder (`pyannote` or `mock`).
    In `auto`/default mode, selects `mock` under `TESTING=1` or missing `HF_TOKEN`.
    """
    selected = (provider or "auto").strip().lower()
    effective_token = (hf_token if hf_token is not None else settings.HF_TOKEN or "").strip()
    effective_model = (model_id or settings.PYANNOTE_EMBEDDING_MODEL or DEFAULT_EMBEDDING_MODEL).strip()
    if selected == "auto":
        selected = "mock" if (os.getenv("TESTING") == "1" or not effective_token) else "pyannote"

    if selected == "mock":
        return MockSpeakerEmbedder()
    if selected == "pyannote":
        t = _require_torch()
        device_key = device or ("cuda" if t.cuda.is_available() else "cpu")
        cache_key = (effective_model, effective_token, device_key)
        if use_cache:
            with _CACHE_LOCK:
                cached = _PYANNOTE_EMBEDDER_CACHE.get(cache_key)
                if cached is None:
                    cached = PyannoteSpeakerEmbedder(
                        model_id=effective_model,
                        hf_token=effective_token,
                        device=device,
                    )
                    _PYANNOTE_EMBEDDER_CACHE[cache_key] = cached
                return cached
        return PyannoteSpeakerEmbedder(
            model_id=effective_model,
            hf_token=effective_token,
            device=device,
        )

    raise ValueError(
        f"Unsupported speaker embedder provider: '{selected}'. Expected 'auto', 'mock', or 'pyannote'."
    )


def resolve_similarity_threshold(
    embedder: Any,
    explicit_threshold: Optional[float] = None,
) -> float:
    """
    Select calibrated cosine similarity threshold for the active speaker embedder.

    Uses ``explicit_threshold`` when provided by caller; otherwise applies the calibrated
    neural ``PYANNOTE_SIMILARITY_THRESHOLD`` for ``PyannoteSpeakerEmbedder`` and
    ``COSINE_SIMILARITY_THRESHOLD`` for deterministic/mock embedders.
    """
    if explicit_threshold is not None:
        return float(explicit_threshold)
    if isinstance(embedder, PyannoteSpeakerEmbedder):
        return float(settings.PYANNOTE_SIMILARITY_THRESHOLD)
    return float(settings.COSINE_SIMILARITY_THRESHOLD)
