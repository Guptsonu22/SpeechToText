from collections import deque
import os
import json
import asyncio
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from boardmeet_stt.core.config import settings
from boardmeet_stt.core.db import db_manager
from boardmeet_stt.core.security import (
    TenantContext,
    authenticate_websocket,
    org_filter,
    safe_error_detail,
    verify_gateway_request,
)
from boardmeet_stt.audio import AudioStreamPipeline
from boardmeet_stt.audio.noise_filter import HighPassFilter
from boardmeet_stt.audio.normalizer import normalize_pcm
from boardmeet_stt.stt.factory import get_stt_provider
from boardmeet_stt.stt.persistence import AsyncWordPersistenceBuffer
from boardmeet_stt.stt.ws_provider import SarvamGenericWSProvider
from boardmeet_stt.api.routers import (
    health_router,
    directors_router,
    meetings_router,
    glossary_router,
)

logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api_orchestrator")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager to handle DB connections and cleanup."""
    if os.getenv("TESTING") == "1":
        yield
        return

    settings.validate_security_config()
    logger.info("Initializing Board Meeting STT API Orchestrator...")
    logger.info(f"Target Mongo URI: {settings.MONGO_URI.split('@')[-1]} | DB: {settings.MONGO_DB_NAME}")
    logger.info(f"Active STT Provider: {settings.STT_PROVIDER}")

    await db_manager.connect()
    await db_manager.ensure_tenant_indexes()

    yield

    logger.info("Shutting down API Orchestrator...")
    await db_manager.close()


_is_prod = settings.APP_ENV.lower() == "production"

app = FastAPI(
    title=settings.APP_NAME,
    description="High-security, modular boardroom transcription and MoM generation engine.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _is_prod else "/docs",
    redoc_url=None if _is_prod else "/redoc",
    openapi_url=None if _is_prod else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Service-Token",
        "X-Service-Timestamp",
        "X-Service-Signature",
        "X-Org-Id",
        "X-User-Id",
        "X-User-Role",
    ],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Enforce production surface lockdown and attach standard browser security headers."""
    if settings.APP_ENV.lower() == "production" and request.url.path in (
        "/docs",
        "/redoc",
        "/openapi.json",
        "/test-mic",
        "/api/test-bench/dsp-check",
    ):
        return JSONResponse(status_code=404, content={"detail": "Not found"})

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")

    path = request.url.path
    if path.startswith("/audio/") or path.startswith("/api/meetings/") or "/export/" in path:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        response.headers["Pragma"] = "no-cache"

    return response

app.include_router(health_router)
app.include_router(directors_router)
app.include_router(meetings_router)
app.include_router(glossary_router)


@app.get("/", summary="Root System Status")
async def root():
    """Welcome endpoint providing service overview and documentation links."""
    return {
        "name": settings.APP_NAME,
        "version": "1.0.0",
        "stt_provider": settings.STT_PROVIDER,
        "documentation": "/docs",
        "gate_0_health": "/health",
    }


@app.get("/test-mic", response_class=HTMLResponse, summary="Microphone & Pipeline Test Bench")
async def test_mic_page():
    """Serves the single-page HTML/JS test bench for live audio streaming & subtitle testing."""
    template_path = Path(__file__).resolve().parent / "templates" / "mic_test.html"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Test bench template not found.")
    return HTMLResponse(content=template_path.read_text(encoding="utf-8"))


@app.get("/audio/recording/{filename}", summary="Master WAV Audio Playback")
async def get_recording_audio(
    filename: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Streams recorded WAV audio files from configured temp storage with tenant and traversal guards."""
    base_dir = settings.AUDIO_TEMP_DIR.resolve()
    safe_name = Path(filename).name
    if not safe_name.endswith(".wav") or safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid WAV filename.")

    if safe_name.startswith("meeting_") and (settings.REQUIRE_SERVICE_AUTH or ctx.explicit_org):
        inferred_meeting_id = safe_name[len("meeting_") : -len(".wav")]
        db = db_manager.get_async_db()
        if db is not None:
            owner_doc = await db["meetings"].find_one(
                org_filter(ctx, {"_id": inferred_meeting_id})
            )
            if not owner_doc:
                raise HTTPException(status_code=404, detail="Audio file not found.")

    file_path = (base_dir / safe_name).resolve()
    if not file_path.is_relative_to(base_dir) or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found.")

    return FileResponse(path=str(file_path), media_type="audio/wav", filename=safe_name)


@app.post("/api/test-bench/dsp-check", summary="Phase 1 Normalizer & 100Hz HPF Self-Test")
async def run_dsp_diagnostics(ctx: TenantContext = Depends(verify_gateway_request)):
    """
    Generate a 0.5s 48kHz stereo PCM test tone mixing 60Hz HVAC hum and 440Hz speech,
    run real normalize_pcm() + HighPassFilter(), and report byte/dB verification metrics.
    """
    sample_rate_in = 48000
    duration_sec = 0.5
    t = np.linspace(0, duration_sec, int(sample_rate_in * duration_sec), endpoint=False)
    mono_signal = (
        8000.0 * np.sin(2.0 * np.pi * 60.0 * t)
        + 6000.0 * np.sin(2.0 * np.pi * 440.0 * t)
    )
    stereo_bytes = np.column_stack((mono_signal, mono_signal)).ravel().astype(np.int16).tobytes()

    normalized_bytes = normalize_pcm(stereo_bytes, sample_rate=sample_rate_in, channels=2)
    hpf = HighPassFilter(sample_rate=16000, cutoff_hz=100.0, enabled=True)
    filtered_bytes = hpf.filter_pcm_chunk(normalized_bytes)

    before = np.frombuffer(normalized_bytes, dtype=np.int16).astype(np.float64)[2000:]
    after = np.frombuffer(filtered_bytes, dtype=np.int16).astype(np.float64)[2000:]
    freqs = np.fft.rfftfreq(len(before), d=1.0 / 16000.0)
    spec_before = np.abs(np.fft.rfft(before))
    spec_after = np.abs(np.fft.rfft(after))

    hum_mask = (freqs >= 45.0) & (freqs <= 75.0)
    speech_mask = (freqs >= 420.0) & (freqs <= 460.0)
    hum_before = float(np.max(spec_before[hum_mask]))
    hum_after = float(np.max(spec_after[hum_mask]))
    speech_before = float(np.max(spec_before[speech_mask]))
    speech_after = float(np.max(spec_after[speech_mask]))

    hum_attenuation_db = round(float(20.0 * np.log10(hum_before / max(hum_after, 1e-6))), 2)
    speech_delta_db = round(float(20.0 * np.log10(speech_after / max(speech_before, 1e-6))), 2)

    normalizer_passed = len(normalized_bytes) == 16000
    noise_filter_passed = hum_attenuation_db >= 15.0 and abs(speech_delta_db) <= 2.0

    return {
        "input_format": "48000Hz / 2ch / pcm_s16le",
        "output_format": "16000Hz / 1ch / pcm_s16le",
        "input_bytes": len(stereo_bytes),
        "normalized_bytes": len(normalized_bytes),
        "hum_60hz_attenuation_db": hum_attenuation_db,
        "speech_440hz_delta_db": speech_delta_db,
        "normalizer_passed": normalizer_passed,
        "noise_filter_passed": noise_filter_passed,
    }


@app.websocket("/ws/meeting/{meeting_id}")
async def websocket_meeting_endpoint(
    websocket: WebSocket,
    meeting_id: str,
    tea_break: float = 10.0,
    energy_threshold: float = 200.0,
    vad_mode: int = 2,
    use_webrtc_vad: bool = True,
    hpf_enabled: bool = True,
    sample_rate: int = 16000,
    channels: int = 1,
    provider: Optional[str] = None,
    language: Optional[str] = None,
    model: Optional[str] = None,
    mode: Optional[str] = None,
    reset_transcript: bool = True,
):
    """
    WebSocket endpoint for real-time audio chunk ingestion, DSP noise filtering,
    WebRTC VAD speech gating, async master WAV recording, non-blocking STT forwarding,
    MongoDB persistence, and live subtitle broadcasting.
    """
    try:
        tenant_ctx = authenticate_websocket(websocket, meeting_id)
    except PermissionError as exc:
        logger.warning(f"Rejected WebSocket handshake for meeting '{meeting_id}': {exc}")
        await websocket.close(code=1008)
        return

    existing_meeting = await db_manager.get_meeting_safe(meeting_id)
    if existing_meeting is not None:
        existing_org = existing_meeting.get("org_id")
        if (
            existing_org
            and existing_org != tenant_ctx.org_id
            and (settings.REQUIRE_SERVICE_AUTH or tenant_ctx.explicit_org)
        ):
            logger.warning(
                f"Rejected cross-tenant WebSocket for meeting '{meeting_id}' "
                f"(owner={existing_org}, caller={tenant_ctx.org_id})."
            )
            await websocket.close(code=1008)
            return
        if (
            reset_transcript
            and not settings.ALLOW_OVERWRITE_COMPLETED
            and existing_meeting.get("status") == "completed"
        ):
            logger.warning(
                f"Blocked accidental reset_transcript overwrite on completed meeting '{meeting_id}'."
            )
            await websocket.close(code=1008)
            return

    await websocket.accept()
    vad_mode = max(0, min(3, int(vad_mode)))
    channels = 2 if channels == 2 else 1
    sample_rate = max(8000, min(96000, int(sample_rate)))
    tea_break = max(1.0, float(tea_break))
    energy_threshold = max(0.0, float(energy_threshold))

    active_provider = (provider or settings.STT_PROVIDER).strip().lower()
    logger.info(
        f"WebSocket client connected for meeting: '{meeting_id}' "
        f"(org={tenant_ctx.org_id}, auth={tenant_ctx.auth_method}, "
        f"tea_break={tea_break}s, threshold={energy_threshold}, vad_mode={vad_mode}, "
        f"webrtc_vad={use_webrtc_vad}, hpf={hpf_enabled}, in={sample_rate}Hz/{channels}ch, "
        f"provider={active_provider})"
    )

    pipeline: Optional[AudioStreamPipeline] = None
    stt = None
    persistence: Optional[AsyncWordPersistenceBuffer] = None
    sender_task: Optional[asyncio.Task] = None
    broadcast_task: Optional[asyncio.Task] = None
    ws_lock = asyncio.Lock()
    all_words = deque(maxlen=max(100, settings.MAX_LIVE_WORDS_IN_MEMORY))
    total_final_words = 0

    async def safe_send_json(payload: dict) -> None:
        async with ws_lock:
            try:
                await websocket.send_json(payload)
            except Exception:
                pass

    async def stt_sender_worker() -> None:
        """Decoupled background task draining `pipeline.stt_queue` toward STT provider."""
        assert pipeline is not None and stt is not None
        in_speech_burst = False
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(pipeline.stt_queue.get(), timeout=0.6)
                except asyncio.TimeoutError:
                    # Seal paused utterance on Sarvam Realtime VAD so partial captions finalize live
                    if (
                        in_speech_burst
                        and isinstance(stt, SarvamGenericWSProvider)
                        and stt.wire_protocol == "sarvam_realtime"
                        and getattr(stt, "_has_unfinalized_audio", False)
                    ):
                        in_speech_burst = False
                        silence_100ms = b"\x00" * 3200
                        for _ in range(12):
                            try:
                                await stt.send_audio_chunk(silence_100ms)
                            except Exception:
                                break
                    continue

                try:
                    if frame is None:
                        break

                    skipped_sec = pipeline.consume_skipped_silence_sec(min_threshold_sec=0.1)
                    if (
                        skipped_sec > 0.0
                        and isinstance(stt, SarvamGenericWSProvider)
                        and getattr(stt, "parser", None) is not None
                    ):
                        stt.parser.advance_time_offset(skipped_sec)

                    try:
                        await stt.send_audio_chunk(frame)
                        in_speech_burst = True
                    except Exception as stt_err:
                        logger.warning(f"Error forwarding frame to STT provider: {stt_err}")
                finally:
                    pipeline.stt_queue.task_done()
        except asyncio.CancelledError:
            pass

    async def stt_broadcast_worker() -> None:
        """Listen for StreamParseResults, persist ONLY finalized words, and broadcast subtitles."""
        nonlocal total_final_words
        assert stt is not None and persistence is not None
        try:
            async for result in stt.receive_stream_results():
                if result.is_final and result.words:
                    await persistence.add_words(result.words)

                words_payload = [w.model_dump() for w in result.words]
                if result.is_final:
                    all_words.extend(words_payload)
                    total_final_words += len(words_payload)

                if result.is_final or result.text_preview:
                    await safe_send_json({
                        "type": "live_transcript",
                        "meeting_id": meeting_id,
                        "is_final": result.is_final,
                        "language": getattr(stt, "language_code", "hi-IN"),
                        "text": result.text_preview,
                        "words": words_payload,
                    })
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error(f"[Live Subtitles] Broadcaster error for meeting '{meeting_id}': {exc}", exc_info=True)

    def build_telemetry_snapshot() -> dict:
        parser_obj = getattr(stt, "parser", None) if stt is not None else None
        pending_buf = getattr(stt, "_pending_audio_buffer", None) if stt is not None else None
        return {
            "audio": pipeline.get_metrics() if pipeline is not None else {},
            "stt": {
                "provider": active_provider,
                "connected": bool(getattr(stt, "is_connected", False)) if stt is not None else False,
                "language": getattr(stt, "language_code", "hi-IN") if stt is not None else "hi-IN",
                "model": getattr(stt, "model", None) if stt is not None else None,
                "mode": getattr(stt, "mode", None) if stt is not None else None,
                "wire_protocol": getattr(stt, "wire_protocol", active_provider) if stt is not None else active_provider,
                "keep_alive_count": getattr(stt, "keep_alive_count", 0) if stt is not None else 0,
                "reconnect_count": getattr(stt, "reconnect_count", 0) if stt is not None else 0,
                "pending_audio_chunks": len(pending_buf) if pending_buf is not None else 0,
            },
            "parser": {
                "messages_parsed": getattr(parser_obj, "total_messages_parsed", 0) if parser_obj is not None else 0,
                "finalized_words": getattr(parser_obj, "finalized_words_count", total_final_words) if parser_obj is not None else total_final_words,
                "interim_words": getattr(parser_obj, "interim_words_count", 0) if parser_obj is not None else 0,
                "dedup_dropped": getattr(parser_obj, "deduplicated_words_count", 0) if parser_obj is not None else 0,
                "time_offset_s": round(getattr(parser_obj, "time_offset", 0.0), 2) if parser_obj is not None else 0.0,
            },
            "persistence": {
                "db_connected": bool(db_manager._is_connected and db_manager.async_db is not None),
                **(persistence.get_metrics() if persistence is not None else {}),
            },
        }

    try:
        # 1. Ensure meeting document exists in MongoDB (and reset stale prior session data by default)
        await db_manager.ensure_meeting_document(
            meeting_id=meeting_id,
            stt_provider=active_provider,
            reset_transcript=reset_transcript,
            org_id=tenant_ctx.org_id,
        )

        # 2. Initialize Dual-Path Audio Pipeline inside try block so finally always cleans up
        pipeline = AudioStreamPipeline(
            energy_threshold=energy_threshold,
            tea_break_threshold_sec=tea_break,
            vad_mode=vad_mode,
            use_webrtc_vad=use_webrtc_vad,
            hpf_enabled=hpf_enabled,
        )
        await pipeline.initialize(
            meeting_id=meeting_id,
            sample_rate=sample_rate,
            channels=channels,
            output_dir=str(settings.AUDIO_TEMP_DIR),
        )

        # 3. Initialize Non-Blocking MongoDB Word Persistence Buffer (upsert_missing=True safe)
        persistence = AsyncWordPersistenceBuffer(
            meeting_id=meeting_id,
            upsert_missing=True,
            stt_provider=active_provider,
        )
        await persistence.start()

        # 4. Initialize STT Provider & background sender/broadcaster tasks
        stt_kwargs = {}
        if language and language.strip():
            stt_kwargs["language_code"] = language.strip()
        if model and model.strip():
            stt_kwargs["model"] = model.strip()
        if mode and mode.strip():
            stt_kwargs["mode"] = mode.strip()
        stt = get_stt_provider(meeting_id=meeting_id, provider_name=active_provider, **stt_kwargs)
        await stt.start_stream()

        sender_task = asyncio.create_task(
            stt_sender_worker(),
            name=f"stt_sender_{meeting_id}",
        )
        broadcast_task = asyncio.create_task(
            stt_broadcast_worker(),
            name=f"stt_broadcast_{meeting_id}",
        )

        # 5. Main WebSocket ingestion loop (never blocked by DB or STT network I/O)
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=settings.WS_IDLE_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                logger.info(f"WebSocket idle timeout reached for meeting '{meeting_id}'.")
                await websocket.close(code=1001)
                break

            if "bytes" in data and data["bytes"]:
                chunk_bytes = data["bytes"]
                if len(chunk_bytes) > settings.MAX_WS_FRAME_BYTES:
                    logger.warning(
                        f"WebSocket binary frame exceeded cap ({len(chunk_bytes)} > {settings.MAX_WS_FRAME_BYTES}) "
                        f"for meeting '{meeting_id}'."
                    )
                    await safe_send_json({"type": "error", "message": "WebSocket frame size exceeds allowed limit."})
                    await websocket.close(code=1009)
                    break

                speech_frames = await pipeline.process_chunk(chunk_bytes)
                is_speech = len(speech_frames) > 0

                await safe_send_json({
                    "type": "audio_metrics",
                    "is_speech": is_speech,
                    **pipeline.get_metrics(),
                })
            elif "text" in data and data["text"]:
                if len(data["text"].encode("utf-8")) > settings.MAX_WS_FRAME_BYTES:
                    logger.warning(f"WebSocket text frame exceeded cap for meeting '{meeting_id}'.")
                    await safe_send_json({"type": "error", "message": "WebSocket message exceeds allowed limit."})
                    await websocket.close(code=1009)
                    break
                try:
                    payload = json.loads(data["text"])
                except Exception:
                    payload = {"type": data["text"]}

                msg_type = payload.get("type")
                if msg_type == "stop":
                    logger.info(f"Stop command received for meeting: '{meeting_id}'")

                    # 1. Drain remaining Path B queue through sender_task
                    await pipeline.enqueue_stt_stop()
                    if sender_task is not None:
                        try:
                            await asyncio.wait_for(sender_task, timeout=2.0)
                        except asyncio.TimeoutError:
                            sender_task.cancel()

                    # 2. Gracefully flush & close STT stream
                    await stt.stop_stream()

                    # 3. Allow broadcast_task to drain trailing finalized events cleanly
                    if broadcast_task is not None and not broadcast_task.done():
                        try:
                            await asyncio.wait_for(broadcast_task, timeout=1.5)
                        except asyncio.TimeoutError:
                            broadcast_task.cancel()
                            try:
                                await broadcast_task
                            except asyncio.CancelledError:
                                pass

                    # 4. Finalize master WAV recording & flush MongoDB batch buffer
                    metrics = await pipeline.stop()
                    metrics["total_words"] = total_final_words

                    persisted_count = await persistence.close()
                    metrics["persisted_words"] = persisted_count

                    await db_manager.finalize_meeting_document(
                        meeting_id=meeting_id,
                        audio_path=metrics.get("wav_path"),
                        status="completed",
                    )

                    metrics["telemetry"] = build_telemetry_snapshot()

                    await safe_send_json({
                        "type": "meeting_stopped",
                        "metrics": metrics,
                    })
                    break
                elif msg_type == "get_telemetry":
                    await safe_send_json({
                        "type": "pipeline_telemetry",
                        "telemetry": build_telemetry_snapshot(),
                    })
                elif msg_type == "flush_db":
                    await persistence.flush()
                    await safe_send_json({
                        "type": "pipeline_telemetry",
                        "telemetry": build_telemetry_snapshot(),
                    })
                elif msg_type == "set_config":
                    if "hpf_enabled" in payload and pipeline is not None:
                        enabled = bool(payload["hpf_enabled"])
                        pipeline.hpf_enabled = enabled
                        if pipeline.hp_filter is not None:
                            pipeline.hp_filter.enabled = enabled
                    if "energy_threshold" in payload and pipeline is not None:
                        try:
                            pipeline.energy_threshold = max(0.0, float(payload["energy_threshold"]))
                        except (ValueError, TypeError):
                            pass
                    await safe_send_json({
                        "type": "pipeline_telemetry",
                        "telemetry": build_telemetry_snapshot(),
                    })
                elif msg_type == "ping":
                    await safe_send_json({
                        "type": "pong",
                        "meeting_id": meeting_id,
                        "ts": payload.get("ts"),
                    })
    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected for meeting: '{meeting_id}'")
    except Exception as exc:
        safe_msg = safe_error_detail(exc, "WebSocket stream error")
        await safe_send_json({"type": "error", "message": safe_msg})
    finally:
        for task in (sender_task, broadcast_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        if stt is not None and getattr(stt, "is_connected", False):
            try:
                await stt.stop_stream()
            except Exception:
                pass

        if pipeline is not None and pipeline.recorder and pipeline.recorder.is_active:
            try:
                metrics = await pipeline.stop()
                logger.info(f"Pipeline flushed and closed on exit for '{meeting_id}': {metrics}")
            except Exception:
                pass

        if persistence is not None and persistence.is_active:
            try:
                await persistence.close()
                logger.info(f"Persistence buffer closed on exit for '{meeting_id}'")
            except Exception:
                pass
