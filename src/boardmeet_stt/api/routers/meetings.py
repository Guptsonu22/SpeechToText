import asyncio
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
from urllib.parse import quote
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from boardmeet_stt.core.db import db_manager
from boardmeet_stt.core.config import settings
from boardmeet_stt.core.security import (
    TenantContext,
    issue_ws_ticket,
    org_filter,
    require_valid_meeting_id,
    safe_error_detail,
    verify_gateway_request,
)
from boardmeet_stt.schemas.schemas import (
    MeetingCreate,
    MeetingInDB,
    MeetingStatus,
    MoMBlock,
    MoMExportResponse,
    SpeakerSegment,
    WSTicketResponse,
    WordTimestamp,
)
from boardmeet_stt.diarization.worker import DiarizationWorker, get_diarization_worker
from boardmeet_stt.mom.exporter import (
    export_mom_docx,
    export_mom_pdf,
    export_mom_pdf_from_blocks,
)
from boardmeet_stt.mom.glossary import load_glossary_corrector
from boardmeet_stt.mom.merger import (
    _resolve_speaker_identity,
    compute_speaker_summary,
    merge_words_and_speakers,
)

logger = logging.getLogger("api.meetings")

router = APIRouter(prefix="/api/meetings", tags=["Board Meetings Lifecycle"])


_DIARIZE_SEMAPHORE: Optional[asyncio.Semaphore] = None


def _get_diarize_semaphore() -> asyncio.Semaphore:
    """Lazy semaphore capping concurrent heavy Pyannote diarizations per worker process."""
    global _DIARIZE_SEMAPHORE
    if _DIARIZE_SEMAPHORE is None:
        _DIARIZE_SEMAPHORE = asyncio.Semaphore(max(1, settings.MAX_CONCURRENT_DIARIZATIONS))
    return _DIARIZE_SEMAPHORE


@router.get("", response_model=List[MeetingInDB], summary="List all meetings")
async def list_meetings(
    limit: int = Query(default=50, ge=1, le=200),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Retrieve recent board meetings (lightweight summary omitting raw_words/transcripts)."""
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MongoDB is not connected")

    return await db_manager.find_docs(
        db["meetings"],
        org_filter(ctx),
        projection={
            "raw_words": 0,
            "speaker_segments": 0,
            "diarized_transcript": 0,
        },
        sort_field="created_at",
        sort_dir=-1,
        limit=limit,
    )


@router.post("", response_model=MeetingInDB, status_code=status.HTTP_201_CREATED, summary="Schedule/Initialize a new meeting")
async def create_meeting(
    payload: MeetingCreate,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Initialize a new meeting record scoped to the authenticated organization."""
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MongoDB is not connected")

    meeting_id = f"meeting_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    doc = {
        "_id": meeting_id,
        "org_id": ctx.org_id,
        "title": payload.title,
        "status": MeetingStatus.SCHEDULED.value,
        "stt_provider": payload.stt_provider or settings.STT_PROVIDER,
        "raw_words": [],
        "diarized_transcript": [],
        "exported_files": {},
        "audio_path": None,
        "created_at": datetime.now(timezone.utc),
        "ended_at": None
    }

    await db["meetings"].insert_one(doc)
    return doc


@router.post(
    "/{meeting_id}/ws-ticket",
    response_model=WSTicketResponse,
    summary="Issue ephemeral single-use WebSocket audio ticket",
)
async def create_ws_ticket(
    meeting_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Issue a short-lived, single-use, org-scoped ticket for `/ws/meeting/{meeting_id}`."""
    require_valid_meeting_id(meeting_id, allow_spaces=False)
    db = db_manager.get_async_db()
    if db is not None:
        existing = await db["meetings"].find_one({"_id": meeting_id})
        if existing is not None:
            existing_org = existing.get("org_id")
            if existing_org and existing_org != ctx.org_id and (
                settings.REQUIRE_SERVICE_AUTH or ctx.explicit_org
            ):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Meeting '{meeting_id}' not found",
                )
            if (
                not settings.ALLOW_OVERWRITE_COMPLETED
                and existing.get("status") == MeetingStatus.COMPLETED.value
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Meeting '{meeting_id}' is already completed; cannot issue a new recording ticket.",
                )

    return WSTicketResponse(**issue_ws_ticket(ctx, meeting_id))


@router.get("/{meeting_id}", response_model=MeetingInDB, summary="Get meeting by ID")
async def get_meeting(
    meeting_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Retrieve full meeting details including raw_words and diarized_transcript."""
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MongoDB is not connected")

    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Meeting '{meeting_id}' not found")
    return doc


@router.post(
    "/{meeting_id}/diarize",
    summary="Run speaker diarization on a completed meeting",
    response_model=Dict[str, Any],
)
async def diarize_meeting(
    meeting_id: str,
    num_speakers: Optional[int] = Query(
        default=None,
        ge=1,
        le=20,
        description="Optional exact speaker count hint for acoustic diarization.",
    ),
    min_speakers: Optional[int] = Query(
        default=None,
        ge=1,
        le=20,
        description="Optional minimum expected speaker count hint for acoustic diarization.",
    ),
    max_speakers: Optional[int] = Query(
        default=None,
        ge=1,
        le=20,
        description="Optional maximum expected speaker count hint for acoustic diarization.",
    ),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """
    Phase 3.3 & 3.4 — Post-meeting diarization endpoint.

    1. Loads the meeting document and verifies audio_path exists.
    2. Instantiates DiarizationWorker and runs diarize_audio (5-stage pipeline).
    3. Merges STT raw_words with speaker_segments using temporal overlap algorithm.
    4. Updates MongoDB with speaker_segments, updated raw_words (with .speaker),
       and diarized_transcript (MoMBlock list).
    5. Sets meeting status to 'completed'.
    """
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    # Resolve raw FastAPI Query(...) defaults cleanly if coroutine is invoked directly in unit tests
    resolved_num = num_speakers if isinstance(num_speakers, int) and not isinstance(num_speakers, bool) else None
    resolved_min = min_speakers if isinstance(min_speakers, int) and not isinstance(min_speakers, bool) else None
    resolved_max = max_speakers if isinstance(max_speakers, int) and not isinstance(max_speakers, bool) else None

    if resolved_min is not None and resolved_max is not None and resolved_min > resolved_max:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"min_speakers ({resolved_min}) cannot exceed max_speakers ({resolved_max}).",
        )
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )

    # Load meeting document scoped to tenant org
    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting '{meeting_id}' not found",
        )

    audio_path = doc.get("audio_path")
    if not audio_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Meeting '{meeting_id}' has no audio file. Record a session first.",
        )
    if not Path(audio_path).is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audio file for meeting '{meeting_id}' not found on disk: '{audio_path}'.",
        )

    # Atomically claim meeting lock so standalone worker cannot double-process simultaneously
    claimed = await db["meetings"].find_one_and_update(
        org_filter(ctx, {
            "_id": meeting_id,
            "diarization_locked_at": {"$exists": False},
        }),
        {
            "$set": {
                "status": MeetingStatus.PROCESSING.value,
                "diarization_locked_at": datetime.now(timezone.utc),
                "diarization_worker_pid": os.getpid(),
            }
        },
    )
    if not claimed:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Diarization is already in progress for meeting '{meeting_id}'.",
        )

    # Stage: Run cached diarization worker + merge & DB persist with guaranteed lock release
    logger.info(f"Starting diarization for meeting '{meeting_id}' on '{audio_path}'")
    worker: DiarizationWorker = get_diarization_worker()
    meeting_org_id = doc.get("org_id") or ctx.org_id
    try:
        async with _get_diarize_semaphore():
            diarize_kwargs: Dict[str, Any] = {"audio_file_path": audio_path}
            if resolved_num is not None:
                diarize_kwargs["num_speakers"] = resolved_num
            if resolved_min is not None:
                diarize_kwargs["min_speakers"] = resolved_min
            if resolved_max is not None:
                diarize_kwargs["max_speakers"] = resolved_max
            if settings.REQUIRE_SERVICE_AUTH or ctx.explicit_org or doc.get("org_id") is not None:
                diarize_kwargs["org_id"] = meeting_org_id
            speaker_segments = await worker.diarize_audio(**diarize_kwargs)

        if not speaker_segments and getattr(worker, "_last_init_error", None):
            init_err = worker._last_init_error
            await db["meetings"].find_one_and_update(
                org_filter(ctx, {"_id": meeting_id}),
                {
                    "$set": {"status": MeetingStatus.FAILED.value, "diarization_error": init_err},
                    "$unset": {"diarization_locked_at": "", "diarization_worker_pid": ""},
                },
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Diarization model unavailable: {init_err}",
            )

        if not speaker_segments:
            logger.warning(f"Diarization returned no segments for meeting '{meeting_id}'.")

        # Stage: Merge words with speaker segments
        raw_words_data = doc.get("raw_words", [])
        raw_words = [
            WordTimestamp(**w) if isinstance(w, dict) else w
            for w in raw_words_data
        ]

        diarized_transcript = merge_words_and_speakers(raw_words, speaker_segments)

        # Stage: Update MongoDB document atomically and release worker lock
        update_payload = {
            "speaker_segments": [seg.model_dump() for seg in speaker_segments],
            "raw_words": [w.model_dump() for w in raw_words],
            "diarized_transcript": [block.model_dump() for block in diarized_transcript],
            "status": MeetingStatus.COMPLETED.value,
            "diarized_at": datetime.now(timezone.utc),
        }

        await db["meetings"].find_one_and_update(
            org_filter(ctx, {"_id": meeting_id}),
            {
                "$set": update_payload,
                "$unset": {"diarization_locked_at": "", "diarization_worker_pid": ""},
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        await db["meetings"].find_one_and_update(
            org_filter(ctx, {"_id": meeting_id}),
            {
                "$set": {"status": MeetingStatus.FAILED.value, "diarization_error": str(exc)},
                "$unset": {"diarization_locked_at": "", "diarization_worker_pid": ""},
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=safe_error_detail(exc, "Diarization failed"),
        )

    logger.info(
        f"Diarization complete for meeting '{meeting_id}': "
        f"{len(speaker_segments)} segments, {len(diarized_transcript)} transcript blocks."
    )

    return {
        "meeting_id": meeting_id,
        "status": "completed",
        "speaker_segments_count": len(speaker_segments),
        "diarized_blocks_count": len(diarized_transcript),
        "speaker_segments": [seg.model_dump() for seg in speaker_segments],
        "diarized_transcript": [block.model_dump() for block in diarized_transcript],
    }


@router.get(
    "/{meeting_id}/speakers",
    summary="Get speaker summary and diarized transcript",
    response_model=Dict[str, Any],
)
async def get_meeting_speakers(
    meeting_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """
    Returns per-speaker summary statistics (total talk time, turns count, avg confidence)
    and the full diarized transcript for a completed meeting.
    """
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )

    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting '{meeting_id}' not found",
        )

    segments_data = doc.get("speaker_segments", [])
    transcript_data = doc.get("diarized_transcript", [])

    if not segments_data:
        return {
            "meeting_id": meeting_id,
            "status": doc.get("status", "unknown"),
            "speakers": [],
            "diarized_transcript": transcript_data,
            "message": "No diarization data. Run POST /api/meetings/{meeting_id}/diarize first.",
        }

    # Compute per-speaker stats
    speaker_stats: Dict[str, Dict[str, Any]] = {}
    for seg in segments_data:
        sid = seg.get("speaker_id", "Unknown")
        if sid not in speaker_stats:
            speaker_stats[sid] = {
                "speaker_id": sid,
                "talk_time_sec": 0.0,
                "turns_count": 0,
                "confidence_sum": 0.0,
            }
        duration = (seg.get("end", 0) or 0) - (seg.get("start", 0) or 0)
        speaker_stats[sid]["talk_time_sec"] += max(0.0, duration)
        speaker_stats[sid]["turns_count"] += 1
        speaker_stats[sid]["confidence_sum"] += seg.get("confidence", 0.0) or 0.0

    speakers_summary = []
    for sid, stats in speaker_stats.items():
        avg_conf = (
            stats["confidence_sum"] / stats["turns_count"]
            if stats["turns_count"] > 0
            else 0.0
        )
        speakers_summary.append({
            "speaker_id": sid,
            "talk_time_sec": round(stats["talk_time_sec"], 2),
            "turns_count": stats["turns_count"],
            "avg_confidence": round(avg_conf, 4),
        })

    # Sort by talk time descending
    speakers_summary.sort(key=lambda s: s["talk_time_sec"], reverse=True)

    return {
        "meeting_id": meeting_id,
        "status": doc.get("status", "unknown"),
        "speakers": speakers_summary,
        "diarized_transcript": transcript_data,
    }


def _safe_unlink_within_root(file_path_str: Any, allowed_roots: List[Path]) -> Optional[str]:
    """Delete an artifact file only if its resolved path sits inside an allowed root directory."""
    if not file_path_str or not isinstance(file_path_str, str):
        return None
    try:
        resolved = Path(file_path_str).resolve()
        if not resolved.is_file():
            return None
        for root in allowed_roots:
            root_resolved = root.resolve()
            if resolved == root_resolved or root_resolved in resolved.parents:
                resolved.unlink(missing_ok=True)
                return str(resolved)
    except Exception as exc:
        logger.warning(f"Failed deleting stale meeting file '{file_path_str}': {exc}")
    return None


async def _clear_meeting_transcript_impl(
    meeting_id: str,
    delete_files: bool = False,
    ctx: Optional[TenantContext] = None,
) -> Dict[str, Any]:
    """Shared handler to wipe prior transcripts, diarization segments, and export metadata."""
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )

    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting '{meeting_id}' not found",
        )

    if doc.get("diarization_locked_at") is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot clear meeting '{meeting_id}' while diarization is in progress.",
        )

    deleted_files: List[str] = []
    if delete_files:
        allowed_roots = [Path(settings.AUDIO_TEMP_DIR), Path(settings.EXPORTS_DIR)]
        for candidate in [doc.get("audio_path"), *(doc.get("exported_files") or {}).values()]:
            removed = _safe_unlink_within_root(candidate, allowed_roots)
            if removed:
                deleted_files.append(removed)

    reset_set = db_manager.transcript_reset_fields(clear_audio_path=delete_files)
    reset_set["status"] = MeetingStatus.SCHEDULED.value

    await db["meetings"].find_one_and_update(
        org_filter(ctx, {"_id": meeting_id}),
        {
            "$set": reset_set,
            "$unset": db_manager.transcript_lock_unset_fields(),
        },
    )
    logger.info(
        f"Cleared transcript/diarization state for meeting '{meeting_id}' "
        f"(delete_files={delete_files}, removed={len(deleted_files)})."
    )
    return {
        "cleared": True,
        "meeting_id": meeting_id,
        "status": MeetingStatus.SCHEDULED.value,
        "deleted_files": deleted_files,
    }


@router.post(
    "/{meeting_id}/clear",
    summary="Clear previous transcript and diarization data for a meeting",
    response_model=Dict[str, Any],
)
async def clear_meeting_transcript(
    meeting_id: str,
    delete_files: bool = Query(
        default=False,
        description="Also remove recorded WAV and exported DOCX/PDF files from local storage.",
    ),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Wipe raw words, speaker segments, diarized transcript, and export links for a fresh session."""
    return await _clear_meeting_transcript_impl(
        meeting_id=meeting_id,
        delete_files=delete_files,
        ctx=ctx,
    )


@router.delete(
    "/{meeting_id}/transcript",
    summary="Delete previous transcript and diarization data for a meeting",
    response_model=Dict[str, Any],
)
async def delete_meeting_transcript(
    meeting_id: str,
    delete_files: bool = Query(default=False),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """RESTful alias to clear raw words, speaker segments, and diarized transcript."""
    return await _clear_meeting_transcript_impl(
        meeting_id=meeting_id,
        delete_files=delete_files,
        ctx=ctx,
    )


def _sanitize_export_stem(meeting_id: str) -> str:
    """Sanitize meeting_id into a safe single-segment filename stem."""
    base_name = Path(meeting_id).name
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name).strip("._")
    return safe or "meeting"


async def _load_director_designations(
    db: Any,
    org_id: Optional[str] = None,
    ctx: Optional[TenantContext] = None,
) -> Dict[str, str]:
    """Build a speaker label -> designation map from MongoDB directors (tenant-scoped)."""
    designations: Dict[str, str] = {}
    query = org_filter(ctx, {})
    if org_id and (settings.REQUIRE_SERVICE_AUTH or org_id != settings.DEFAULT_ORG_ID):
        query["org_id"] = org_id
    cursor = db["directors"].find(query)
    async for d in cursor:
        name = str(d.get("name") or "").strip()
        desig = str(d.get("designation") or "").strip()
        if name and desig:
            designations[name] = desig
            designations[f"{name} ({desig})"] = desig
    return designations


def _format_meeting_date(created_at: Any) -> str:
    if isinstance(created_at, datetime):
        dt = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if created_at:
        return str(created_at)
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@router.post(
    "/{meeting_id}/export",
    response_model=MoMExportResponse,
    summary="Export meeting MoM as .docx and/or .pdf with glossary standardization",
)
async def export_meeting_mom(
    meeting_id: str,
    format: str = Query(default="both", description="Export format: 'both', 'docx', or 'pdf'"),
    apply_glossary: bool = Query(default=True, description="Apply corporate/banking glossary standardization"),
    include_default_glossary: bool = Query(default=True, description="Include built-in banking glossary defaults"),
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """
    Phase 4.3 — Generate corporate Minutes of Meeting (.docx / .pdf) documents:
    - Applies non-destructive glossary standardization to transcript blocks.
    - Runs blocking python-docx / fpdf2 rendering off-thread via asyncio.to_thread().
    - Persists exported_files, corrected diarized_transcript, exported_at, and glossary_applied.
    """
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    fmt = (format or "both").strip().lower()
    if fmt not in ("both", "docx", "pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported export format '{format}'. Expected 'both', 'docx', or 'pdf'.",
        )

    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )

    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting '{meeting_id}' not found",
        )

    if doc.get("diarization_locked_at") is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Meeting '{meeting_id}' is currently undergoing diarization. Try again once completed.",
        )

    meeting_org_id = doc.get("org_id") or ctx.org_id
    director_designations = await _load_director_designations(db, org_id=meeting_org_id, ctx=ctx)
    speaker_segments = [
        SpeakerSegment(**s) if isinstance(s, dict) else s
        for s in (doc.get("speaker_segments") or [])
    ]
    blocks = [
        MoMBlock(**b) if isinstance(b, dict) else b
        for b in (doc.get("diarized_transcript") or [])
    ]

    if not blocks:
        raw_words = [
            WordTimestamp(**w) if isinstance(w, dict) else w
            for w in (doc.get("raw_words") or [])
        ]
        if raw_words:
            blocks = merge_words_and_speakers(
                raw_words,
                speaker_segments,
                director_designations=director_designations or None,
            )
    else:
        enriched_blocks: List[MoMBlock] = []
        for blk in blocks:
            clean_name, resolved_desig = _resolve_speaker_identity(
                blk.speaker_name,
                director_designations=director_designations or None,
                extract_designation=True,
            )
            enriched_blocks.append(
                blk.model_copy(
                    update={
                        "speaker_name": clean_name,
                        "designation": resolved_desig or blk.designation,
                    }
                )
            )
        blocks = enriched_blocks

    if not blocks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No transcript available to export",
        )

    attendees_summary = compute_speaker_summary(
        blocks,
        segments=speaker_segments or None,
        director_designations=director_designations or None,
    )

    glossary_replacements = 0
    glossary_stats: Optional[Dict[str, Any]] = None
    if apply_glossary:
        glossary_org = (
            meeting_org_id
            if (settings.REQUIRE_SERVICE_AUTH or ctx.explicit_org or doc.get("org_id") is not None)
            else None
        )
        corrector = await load_glossary_corrector(
            db,
            include_defaults=include_default_glossary,
            org_id=glossary_org,
        )
        blocks, glossary_stats = corrector.correct_blocks(blocks)
        glossary_replacements = int(glossary_stats.get("total_replacements", 0))

    exports_root = settings.EXPORTS_DIR.resolve()
    exports_root.mkdir(parents=True, exist_ok=True)
    safe_stem = _sanitize_export_stem(meeting_id)
    title = str(doc.get("title") or f"Board Meeting ({meeting_id})")
    date_str = _format_meeting_date(doc.get("created_at"))
    stt_provider = doc.get("stt_provider")
    meeting_status = str(doc.get("status") or MeetingStatus.COMPLETED.value)

    generated_files: Dict[str, str] = {}
    docx_path = (exports_root / f"{safe_stem}.docx").resolve()
    pdf_path = (exports_root / f"{safe_stem}.pdf").resolve()

    if not docx_path.is_relative_to(exports_root) or not pdf_path.is_relative_to(exports_root):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid meeting ID for export path.",
        )

    if fmt in ("both", "docx"):
        await asyncio.to_thread(
            export_mom_docx,
            meeting_id,
            title,
            date_str,
            blocks,
            docx_path,
            attendees_summary=attendees_summary,
            glossary_stats=glossary_stats,
            stt_provider=stt_provider,
            meeting_status=meeting_status,
        )
        generated_files["docx"] = str(docx_path)

    if fmt == "both":
        await asyncio.to_thread(export_mom_pdf, docx_path, pdf_path)
        generated_files["pdf"] = str(pdf_path)
    elif fmt == "pdf":
        await asyncio.to_thread(
            export_mom_pdf_from_blocks,
            meeting_id,
            title,
            date_str,
            blocks,
            pdf_path,
            attendees_summary=attendees_summary,
            glossary_stats=glossary_stats,
            stt_provider=stt_provider,
            meeting_status=meeting_status,
        )
        generated_files["pdf"] = str(pdf_path)

    merged_exported_files = dict(doc.get("exported_files") or {})
    merged_exported_files.update(generated_files)
    exported_at = datetime.now(timezone.utc)

    update_fields: Dict[str, Any] = {
        "exported_files": merged_exported_files,
        "diarized_transcript": [b.model_dump() for b in blocks],
        "exported_at": exported_at,
        "glossary_applied": bool(apply_glossary),
    }

    audio_wiped = False
    raw_audio_path = doc.get("audio_path")
    if settings.CLEANUP_AUTO_WIPE and raw_audio_path:
        try:
            temp_root = settings.AUDIO_TEMP_DIR.resolve()
            resolved_audio = Path(raw_audio_path).resolve()
            if resolved_audio.is_relative_to(temp_root):
                if resolved_audio.is_file():
                    await asyncio.to_thread(resolved_audio.unlink)
                update_fields["audio_path"] = None
                update_fields["audio_wiped_at"] = exported_at
                audio_wiped = True
                logger.info(f"Zero-retention auto-wipe deleted temp WAV for meeting '{meeting_id}'.")
            else:
                logger.warning(
                    f"Skipping auto-wipe for '{meeting_id}': audio_path outside AUDIO_TEMP_DIR."
                )
        except Exception as wipe_exc:
            logger.warning(f"Failed to auto-wipe audio for meeting '{meeting_id}': {wipe_exc}")

    await db["meetings"].find_one_and_update(
        org_filter(ctx, {"_id": meeting_id}),
        {"$set": update_fields},
    )

    quoted_mid = quote(meeting_id, safe="")
    download_urls = {
        ext: f"/api/meetings/{quoted_mid}/export/{ext}"
        for ext in generated_files.keys()
    }

    return MoMExportResponse(
        meeting_id=meeting_id,
        status=meeting_status,
        exported_files=generated_files,
        glossary_replacements=glossary_replacements,
        blocks_count=len(blocks),
        exported_at=exported_at,
        audio_wiped=audio_wiped,
        download_urls=download_urls,
    )


@router.get(
    "/{meeting_id}/export/{file_format}",
    summary="Download exported MoM .docx or .pdf file",
)
async def download_meeting_mom(
    meeting_id: str,
    file_format: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Download a previously exported .docx or .pdf Minutes of Meeting file."""
    require_valid_meeting_id(meeting_id, allow_spaces=True)
    fmt = (file_format or "").strip().lower()
    if fmt not in ("docx", "pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported export file format '{file_format}'. Expected 'docx' or 'pdf'.",
        )

    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )

    doc = await db["meetings"].find_one(org_filter(ctx, {"_id": meeting_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting '{meeting_id}' not found",
        )

    exported_files = doc.get("exported_files") or {}
    raw_file_path = exported_files.get(fmt)
    if not raw_file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Export format '{fmt}' has not been generated for meeting '{meeting_id}'.",
        )

    exports_root = settings.EXPORTS_DIR.resolve()
    resolved_path = Path(raw_file_path).resolve()
    if not resolved_path.is_relative_to(exports_root):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid export file path outside configured exports directory.",
        )

    if not resolved_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exported file not found on disk: '{resolved_path.name}'.",
        )

    media_type = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if fmt == "docx"
        else "application/pdf"
    )
    safe_stem = _sanitize_export_stem(meeting_id)
    return FileResponse(
        path=str(resolved_path),
        media_type=media_type,
        filename=f"{safe_stem}.{fmt}",
    )
