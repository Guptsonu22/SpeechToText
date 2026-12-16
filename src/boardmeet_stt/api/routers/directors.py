import asyncio
from datetime import datetime, timezone
import io
import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple
import wave

from bson import ObjectId
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
import numpy as np

from boardmeet_stt.audio.noise_filter import HighPassFilter
from boardmeet_stt.audio.normalizer import normalize_pcm, transcode_to_wav_16k_mono
from boardmeet_stt.audio.vad import VoiceActivityDetector
from boardmeet_stt.core.config import settings
from boardmeet_stt.core.db import db_manager
from boardmeet_stt.core.security import (
    TenantContext,
    org_filter,
    safe_error_detail,
    verify_gateway_request,
)
from boardmeet_stt.diarization.embedder import (
    SUPPORTED_EMBEDDING_DIMENSIONS,
    get_speaker_embedder,
    resolve_similarity_threshold,
)
from boardmeet_stt.diarization.enrollment import (
    average_embeddings,
    compute_cosine_similarity,
    is_valid_embedding_vector,
    match_speaker_detailed,
)
from boardmeet_stt.schemas.schemas import (
    DirectorCreate,
    DirectorInDB,
    DirectorUpdate,
    DirectorVerifyResponse,
    DirectorVoiceEnrollResponse,
)

logger = logging.getLogger("api_orchestrator.directors")

router = APIRouter(prefix="/api/directors", tags=["Directors & Voice Enrollment"])

MAX_ENROLL_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB upper bound for uploaded voice samples


def _get_db_or_503() -> Any:
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )
    return db


def _parse_object_id(director_id: str) -> ObjectId:
    try:
        return ObjectId(director_id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid ObjectId format",
        )


async def _get_director_or_404(db: Any, obj_id: ObjectId, ctx: TenantContext) -> dict:
    doc = await db["directors"].find_one(org_filter(ctx, {"_id": obj_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Director not found",
        )
    return doc


async def _read_bounded_upload(file: UploadFile) -> bytes:
    """Read uploaded audio into memory safely within strict zero-disk size guard."""
    raw_bytes = await file.read(MAX_ENROLL_AUDIO_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )
    if len(raw_bytes) > MAX_ENROLL_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio upload exceeds maximum allowed size ({MAX_ENROLL_AUDIO_BYTES // (1024 * 1024)} MB).",
        )
    return raw_bytes


_ENROLL_MAX_GAP_FRAMES = 10  # Bridge up to ~300ms intra-word pauses to avoid 30ms splicing clicks
_ENROLL_EDGE_PAD_FRAMES = 1   # Include 30ms onset/offset frame for natural consonant transitions
_ENROLL_MIN_SPAN_BYTES = int(0.35 * 16000 * 2)  # Prefer utterance spans >= 0.35s for pooling
_ENROLL_RECOMMENDED_SPEECH_SEC = 5.0
_ENROLL_TARGET_RMS = 2200.0
_ENROLL_MAX_NORM_GAIN = 4.0
_ENROLL_MIN_SPEECH_P90_RMS = 60.0
_ENROLL_DEFAULT_ENERGY_FLOOR = 150.0
_SUPPORTED_CONTAINER_EXTENSIONS = frozenset({
    ".webm", ".ogg", ".opus", ".mp3", ".m4a", ".mp4", ".aac", ".flac"
})
_SUPPORTED_CONTAINER_MIME_PREFIXES = (
    "audio/webm", "video/webm", "audio/ogg", "application/ogg",
    "audio/mpeg", "audio/mp3", "audio/mp4", "audio/m4a", "audio/x-m4a",
    "audio/aac", "audio/flac", "audio/opus",
)


def _has_riff_wav_header(raw_bytes: bytes) -> bool:
    return len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE"


def _has_container_magic(raw_bytes: bytes) -> bool:
    if len(raw_bytes) < 4:
        return False
    if raw_bytes.startswith((b"\x1a\x45\xdf\xa3", b"OggS", b"ID3", b"fLaC")):
        return True
    if len(raw_bytes) >= 8 and raw_bytes[4:8] == b"ftyp":
        return True
    # MPEG ADTS / MP3 frame sync (0xFFE0 mask)
    return raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xE0) == 0xE0


def _looks_like_non_wav_audio(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> bool:
    if _has_container_magic(raw_bytes):
        return True
    ext = Path(filename or "").suffix.lower()
    if ext in _SUPPORTED_CONTAINER_EXTENSIONS:
        return True
    mime = (content_type or "").split(";")[0].strip().lower()
    return any(mime.startswith(prefix) for prefix in _SUPPORTED_CONTAINER_MIME_PREFIXES)


def _prepare_wav_upload_bytes(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> bytes:
    """
    Keep uncompressed RIFF/WAVE uploads on the pure in-memory fast path and transcode
    non-WAV browser containers (.webm/.ogg/.mp3/.m4a/.aac/.flac) in-memory to 16kHz mono WAV.
    """
    if _has_riff_wav_header(raw_bytes):
        return raw_bytes
    if _looks_like_non_wav_audio(raw_bytes, filename=filename, content_type=content_type):
        try:
            return transcode_to_wav_16k_mono(raw_bytes)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to decode uploaded audio '{filename or 'clip'}': {exc}",
            ) from exc
    return raw_bytes


def _compute_frame_rms_stats(pcm_bytes: bytes) -> Tuple[float, float]:
    """Return (90th-percentile frame RMS, 15th-percentile noise-floor RMS) over 30ms windows."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if len(samples) == 0:
        return 0.0, 0.0
    frame_samples = 480  # 30ms @ 16kHz
    num_frames = len(samples) // frame_samples
    if num_frames > 0:
        framed = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples).astype(np.float64)
        frame_rms = np.sqrt(np.mean(framed ** 2, axis=1))
        return float(np.percentile(frame_rms, 90)), float(np.percentile(frame_rms, 15))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return rms, rms


def _prepare_speech_for_vad(pre_hpf_pcm: bytes, post_hpf_pcm: bytes) -> Tuple[bytes, float]:
    """
    Gently normalize soft vocal-band speech after 100Hz HPF while refusing to boost
    sub-100Hz hum/rumble or room silence. Returns (prepared_pcm, adaptive_energy_threshold).
    """
    samples = np.frombuffer(post_hpf_pcm, dtype=np.int16)
    if len(samples) == 0:
        return post_hpf_pcm, _ENROLL_DEFAULT_ENERGY_FLOOR

    pre_p90, _ = _compute_frame_rms_stats(pre_hpf_pcm)
    post_p90, noise_floor_rms = _compute_frame_rms_stats(post_hpf_pcm)

    # If 100Hz HPF eliminated >65% of signal RMS, treat clip as sub-100Hz HVAC hum/rumble
    if pre_p90 > 0.0 and (post_p90 / pre_p90) < 0.35:
        return post_hpf_pcm, max(500.0, noise_floor_rms * 1.5)

    prepared_pcm = post_hpf_pcm
    if _ENROLL_MIN_SPEECH_P90_RMS <= post_p90 < _ENROLL_TARGET_RMS:
        peak_abs = max(1.0, float(np.max(np.abs(samples))))
        gain = min(_ENROLL_MAX_NORM_GAIN, _ENROLL_TARGET_RMS / post_p90, 28000.0 / peak_abs)
        if gain > 1.05:
            scaled = np.clip(np.rint(samples.astype(np.float64) * gain), -32768.0, 32767.0).astype(np.int16)
            prepared_pcm = scaled.tobytes()
            noise_floor_rms *= gain

    adaptive_threshold = max(_ENROLL_DEFAULT_ENERGY_FLOOR, min(400.0, noise_floor_rms * 2.0))
    return prepared_pcm, adaptive_threshold


def _extract_clean_speech_segments(
    raw_wav_bytes: bytes,
    min_speech_sec: float,
    energy_threshold: Optional[float] = None,
    vad_mode: int = 2,
) -> Tuple[List[bytes], float, float]:
    """
    Phase 1 Audio Quality Pipeline for Enrollment/Verification:
    1. Decode in-memory WAV header and validate 16-bit PCM format.
    2. Normalize to 16kHz Mono PCM.
    3. Suppress <100Hz HVAC/AC hum via HighPassFilter.
    4. Apply gentle RMS loudness normalization and adaptive noise-floor gating before VAD.
    5. Bridge short (<300ms) intra-word dips into click-free contiguous utterance spans.
    6. Reject silent or noisy clips below `min_speech_sec`.
    """
    try:
        with wave.open(io.BytesIO(raw_wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            pcm_frames = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid WAV file: {exc}. Expected 16-bit PCM .wav or supported audio container (.webm/.ogg/.mp3/.m4a).",
        )

    if sampwidth != 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported sample width ({sampwidth * 8}-bit). Expected 16-bit PCM audio.",
        )
    if channels not in (1, 2) or sample_rate < 8000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio geometry ({sample_rate}Hz, {channels}ch).",
        )

    try:
        normalized_pcm = normalize_pcm(pcm_frames, sample_rate=sample_rate, channels=channels)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    total_audio_duration_s = round(len(normalized_pcm) / float(16000 * 2), 3)
    hpf = HighPassFilter(sample_rate=16000, cutoff_hz=100.0, enabled=True)
    hpf_pcm = hpf.filter_pcm_chunk(normalized_pcm)
    cleaned_pcm, adaptive_energy_threshold = _prepare_speech_for_vad(normalized_pcm, hpf_pcm)
    active_energy_threshold = (
        float(energy_threshold)
        if energy_threshold is not None
        else adaptive_energy_threshold
    )

    clamped_vad_mode = max(0, min(3, int(vad_mode)))
    vad = VoiceActivityDetector(
        sample_rate=16000,
        frame_duration_ms=30,
        mode=clamped_vad_mode,
        hangover_frames=5,
    )
    vad_frames = vad.feed_chunk(cleaned_pcm)

    frames_data: List[bytes] = []
    active_flags: List[bool] = []
    active_bytes = 0
    for vf in vad_frames:
        samples = np.frombuffer(vf.data, dtype=np.int16)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) > 0 else 0.0
        is_active = bool(vf.is_speech or rms > active_energy_threshold)
        frames_data.append(vf.data)
        active_flags.append(is_active)
        if is_active:
            active_bytes += len(vf.data)

    # Include trailing partial (<30ms) remainder if speech is active so exact 2.00s clips don't truncate to 1.98s
    trailing = bytes(vad._byte_buffer)
    trailing_active = False
    if trailing and active_bytes > 0:
        rem_samples = np.frombuffer(trailing, dtype=np.int16)
        rem_rms = float(np.sqrt(np.mean(rem_samples.astype(np.float64) ** 2))) if len(rem_samples) > 0 else 0.0
        if vad.is_speech_chunk(trailing) or rem_rms > active_energy_threshold:
            trailing_active = True
            active_bytes += len(trailing)

    speech_duration_s = round(active_bytes / float(16000 * 2), 3)
    if speech_duration_s < min_speech_sec:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Insufficient active human speech detected ({speech_duration_s:.2f}s < "
                f"{min_speech_sec:.2f}s minimum required). Rejecting silent or noise-only clip."
            ),
        )

    # Group contiguous active frames and bridge short (<300ms) intra-word gaps to keep vocal timbre smooth
    spans: List[List[int]] = []
    for idx, is_active in enumerate(active_flags):
        if not is_active:
            continue
        if spans and (idx - spans[-1][1] - 1) <= _ENROLL_MAX_GAP_FRAMES:
            spans[-1][1] = idx
        else:
            spans.append([idx, idx])

    # Apply gentle onset/offset frame padding and merge touching spans
    padded_spans: List[List[int]] = []
    last_idx = max(0, len(frames_data) - 1)
    for start_i, end_i in spans:
        pad_s = max(0, start_i - _ENROLL_EDGE_PAD_FRAMES)
        pad_e = min(last_idx, end_i + _ENROLL_EDGE_PAD_FRAMES)
        if padded_spans and pad_s <= padded_spans[-1][1] + 1:
            padded_spans[-1][1] = max(padded_spans[-1][1], pad_e)
        else:
            padded_spans.append([pad_s, pad_e])

    segment_bytes_list: List[bytes] = []
    for start_i, end_i in padded_spans:
        chunk = b"".join(frames_data[start_i : end_i + 1])
        if trailing_active and end_i == last_idx:
            chunk += trailing
        if chunk:
            segment_bytes_list.append(chunk)

    substantial_segments = [seg for seg in segment_bytes_list if len(seg) >= _ENROLL_MIN_SPAN_BYTES]
    if substantial_segments:
        clean_segments = substantial_segments
    elif segment_bytes_list:
        clean_segments = [b"".join(segment_bytes_list)]
    else:
        raw_active = [frames_data[i] for i, flag in enumerate(active_flags) if flag]
        if trailing_active:
            raw_active.append(trailing)
        clean_segments = [b"".join(raw_active)]

    return clean_segments, total_audio_duration_s, speech_duration_s


def _extract_clean_speech_pcm(
    raw_wav_bytes: bytes,
    min_speech_sec: float,
    energy_threshold: Optional[float] = None,
    vad_mode: int = 2,
) -> Tuple[bytes, float, float]:
    """Compatibility helper returning joined continuous speech segments as a single PCM buffer."""
    segments, total_dur_s, speech_dur_s = _extract_clean_speech_segments(
        raw_wav_bytes=raw_wav_bytes,
        min_speech_sec=min_speech_sec,
        energy_threshold=energy_threshold,
        vad_mode=vad_mode,
    )
    return b"".join(segments), total_dur_s, speech_dur_s


async def _extract_embedding_from_upload(
    file: UploadFile,
    min_speech_sec: float,
    energy_threshold: Optional[float],
    vad_mode: int,
    provider: Optional[str],
) -> Tuple[Any, List[float], float, float]:
    """Read bounded audio upload (WAV or compressed container), extract clean speech off-thread, and pool embedding."""
    try:
        embedder = get_speaker_embedder(provider=provider)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    raw_bytes = await _read_bounded_upload(file)
    wav_bytes = await asyncio.to_thread(
        _prepare_wav_upload_bytes,
        raw_bytes,
        file.filename,
        file.content_type,
    )
    speech_segments, total_dur_s, speech_dur_s = await asyncio.to_thread(
        _extract_clean_speech_segments,
        wav_bytes,
        min_speech_sec,
        energy_threshold,
        vad_mode,
    )

    try:
        embedding_vec = await asyncio.to_thread(
            embedder.extract_pooled_from_chunks,
            speech_segments,
            16000,
            1,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return embedder, embedding_vec, total_dur_s, speech_dur_s


def _serialize_director_doc(doc: dict) -> dict:
    """Strip raw biometric vector from API output and expose boolean status only."""
    serialized = dict(doc)
    serialized["_id"] = str(serialized["_id"])
    raw_vec = serialized.pop("voice_embedding", None)
    serialized["has_voice_embedding"] = (
        isinstance(raw_vec, list) and len(raw_vec) in SUPPORTED_EMBEDDING_DIMENSIONS
    )
    return serialized


@router.get("", response_model=List[DirectorInDB], summary="List all active directors")
async def list_directors(
    active_only: bool = True,
    limit: int = Query(default=100, ge=1, le=500),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Retrieve enrolled board directors from MongoDB scoped to organization."""
    db = _get_db_or_503()
    base_query = {"is_active": True} if active_only else {}
    docs = await db_manager.find_docs(
        db["directors"],
        org_filter(ctx, base_query),
        limit=limit,
    )
    return [_serialize_director_doc(doc) for doc in docs]


@router.post("", response_model=DirectorInDB, status_code=status.HTTP_201_CREATED, summary="Create a director")
async def create_director(
    payload: DirectorCreate,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Register a new board director profile scoped to organization."""
    db = _get_db_or_503()
    doc = payload.model_dump()
    doc["org_id"] = ctx.org_id
    doc["created_at"] = datetime.now(timezone.utc)
    doc["updated_at"] = doc["created_at"]

    result = await db["directors"].insert_one(doc)
    doc["_id"] = str(result.inserted_id)
    return _serialize_director_doc(doc)


@router.get("/{director_id}", response_model=DirectorInDB, summary="Get director by ID")
async def get_director(
    director_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Get single director details by ID."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    doc = await _get_director_or_404(db, obj_id, ctx)
    return _serialize_director_doc(doc)


@router.patch("/{director_id}", response_model=DirectorInDB, summary="Update director profile")
async def update_director(
    director_id: str,
    payload: DirectorUpdate,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Update director metadata or active status."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    await _get_director_or_404(db, obj_id, ctx)

    updates = payload.model_dump(exclude_unset=True)
    if updates:
        updates["updated_at"] = datetime.now(timezone.utc)
        await db["directors"].update_one(org_filter(ctx, {"_id": obj_id}), {"$set": updates})

    updated_doc = await _get_director_or_404(db, obj_id, ctx)
    return _serialize_director_doc(updated_doc)


@router.delete("/{director_id}", summary="Delete director profile")
async def delete_director(
    director_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Remove a director profile from MongoDB."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    await _get_director_or_404(db, obj_id, ctx)
    await db["directors"].delete_one(org_filter(ctx, {"_id": obj_id}))
    return {"deleted": True, "director_id": director_id}


@router.delete("/{director_id}/voice", summary="Reset enrolled voiceprint for director")
async def reset_director_voice(
    director_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Clear stored 512-dim voice embedding while keeping director profile intact."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    await _get_director_or_404(db, obj_id, ctx)

    now = datetime.now(timezone.utc)
    await db["directors"].update_one(
        org_filter(ctx, {"_id": obj_id}),
        {"$set": {"voice_embedding": None, "updated_at": now}},
    )
    return {"cleared": True, "director_id": director_id, "updated_at": now}


@router.post(
    "/{director_id}/enroll-voice",
    response_model=DirectorVoiceEnrollResponse,
    summary="Enroll director voiceprint from WAV or browser audio sample",
)
async def enroll_director_voice(
    director_id: str,
    file: UploadFile = File(...),
    min_speech_sec: float = Query(
        default=2.0,
        ge=0.5,
        le=30.0,
        description="Minimum required active speech in seconds (>= 5.0s recommended for production accuracy).",
    ),
    blend_existing: bool = Query(default=False),
    energy_threshold: Optional[float] = Query(
        default=None,
        ge=0.0,
        description="Optional fixed RMS threshold; defaults to adaptive noise-floor gating.",
    ),
    vad_mode: int = Query(default=2, ge=0, le=3),
    provider: Optional[str] = Query(default=None),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """
    Extract and store a director's L2-normalized voice embedding (256-dim WeSpeaker or 512-dim legacy/mock)
    from an uploaded `.wav`/`.webm`/`.ogg`/`.mp3`/`.m4a` clip (>= 5s clean speech recommended):
    - Validates MongoDB director and bounded in-memory upload bytes (15 MB cap, zero disk retention).
    - Transcodes compressed containers in memory -> 16kHz Mono -> 100Hz HPF -> gentle RMS norm -> VAD.
    - Handles legacy dimension changes cleanly by replacing incompatible dimensions instead of failing.
    """
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    doc = await _get_director_or_404(db, obj_id, ctx)

    _, new_vec, total_dur_s, speech_dur_s = await _extract_embedding_from_upload(
        file=file,
        min_speech_sec=min_speech_sec,
        energy_threshold=energy_threshold,
        vad_mode=vad_mode,
        provider=provider,
    )

    if speech_dur_s < _ENROLL_RECOMMENDED_SPEECH_SEC:
        logger.info(
            f"Director '{director_id}' enrolled with {speech_dur_s:.2f}s active speech "
            f"(>= {_ENROLL_RECOMMENDED_SPEECH_SEC:.1f}s recommended for best noise robustness)."
        )

    blended = False
    existing_vec = doc.get("voice_embedding")
    if blend_existing and isinstance(existing_vec, list):
        if len(existing_vec) != len(new_vec):
            logger.warning(
                f"Embedding dimension mismatch while blending director '{director_id}': "
                f"existing={len(existing_vec)}-dim vs new={len(new_vec)}-dim. Replacing legacy profile."
            )
            final_vec = new_vec
        elif is_valid_embedding_vector(existing_vec, expected_dim=len(new_vec)):
            try:
                final_vec = average_embeddings([existing_vec, new_vec])
                blended = True
            except ValueError as exc:
                logger.warning(f"Skipping blend with corrupt existing embedding for '{director_id}': {exc}")
                final_vec = new_vec
        else:
            logger.warning(f"Skipping blend with invalid existing embedding for '{director_id}'.")
            final_vec = new_vec
    else:
        final_vec = new_vec

    now = datetime.now(timezone.utc)
    await db["directors"].update_one(
        org_filter(ctx, {"_id": obj_id}),
        {"$set": {"voice_embedding": final_vec, "updated_at": now}},
    )
    logger.info(
        f"Enrolled {len(final_vec)}-dim voice profile for director '{doc.get('name')}' ({director_id}): "
        f"speech={speech_dur_s:.2f}s/{total_dur_s:.2f}s, blended={blended}."
    )

    return DirectorVoiceEnrollResponse(
        director_id=director_id,
        name=doc.get("name", ""),
        designation=doc.get("designation", ""),
        total_audio_duration_s=total_dur_s,
        speech_duration_s=speech_dur_s,
        embedding_dim=len(final_vec),
        blended_with_existing=blended,
        enrolled=True,
        updated_at=now,
    )


@router.post(
    "/{director_id}/verify-voice",
    response_model=DirectorVerifyResponse,
    summary="Verify voice sample against enrolled director",
)
async def verify_director_voice(
    director_id: str,
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    min_speech_sec: float = Query(default=1.0, ge=0.5, le=30.0),
    energy_threshold: Optional[float] = Query(
        default=None,
        ge=0.0,
        description="Optional fixed RMS threshold; defaults to adaptive noise-floor gating.",
    ),
    vad_mode: int = Query(default=2, ge=0, le=3),
    provider: Optional[str] = Query(default=None),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """
    Validate an uploaded audio clip (.wav/.webm/.ogg/.mp3/.m4a) against a director's stored
    voice embedding and compare against active enrolled directors within the same tenant organization.
    """
    db = _get_db_or_503()
    obj_id = _parse_object_id(director_id)
    doc = await _get_director_or_404(db, obj_id, ctx)

    enrolled_vec = doc.get("voice_embedding")
    if not isinstance(enrolled_vec, list) or len(enrolled_vec) not in SUPPORTED_EMBEDDING_DIMENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Director does not have an enrolled voice profile yet.",
        )

    embedder, probe_vec, _, speech_dur_s = await _extract_embedding_from_upload(
        file=file,
        min_speech_sec=min_speech_sec,
        energy_threshold=energy_threshold,
        vad_mode=vad_mode,
        provider=provider,
    )

    if len(enrolled_vec) != len(probe_vec):
        model_label = getattr(embedder, "model_id", type(embedder).__name__)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Director voice profile is {len(enrolled_vec)}-dim, which is incompatible with the active "
                f"{len(probe_vec)}-dim model ('{model_label}'). Please re-enroll this director's voice sample."
            ),
        )

    active_threshold = resolve_similarity_threshold(
        embedder,
        explicit_threshold=threshold,
    )
    raw_score = compute_cosine_similarity(probe_vec, enrolled_vec)
    verified = raw_score >= active_threshold
    score = round(raw_score, 6)

    active_directors = []
    async for d in db["directors"].find(org_filter(ctx, {"is_active": True})):
        d["_id"] = str(d["_id"])
        active_directors.append(d)

    best_match = match_speaker_detailed(
        speaker_embedding=probe_vec,
        enrolled_directors=active_directors,
        threshold=active_threshold,
    )

    return DirectorVerifyResponse(
        director_id=director_id,
        name=doc.get("name", ""),
        designation=doc.get("designation", ""),
        speech_duration_s=speech_dur_s,
        score=score,
        threshold=active_threshold,
        verified=verified,
        best_match_director_id=best_match.director_id,
        best_match_label=best_match.matched_label,
        best_match_score=round(best_match.score, 4),
        is_ambiguous=best_match.is_ambiguous,
    )
