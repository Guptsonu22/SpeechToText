from datetime import datetime, timezone
from fastapi import APIRouter, Depends, Response
from boardmeet_stt.core.db import db_manager
from boardmeet_stt.core.config import settings
from boardmeet_stt.core.security import TenantContext, org_filter, verify_gateway_request

router = APIRouter(tags=["Health & Diagnostics"])


@router.get("/health", summary="Basic Gate 0 Health Check")
async def basic_health(response: Response):
    """
    Standard Gate 0 Health Endpoint.
    Returns: {"status": "ok", "db": "connected"} when healthy.
    """
    is_connected = await db_manager.is_connected()
    db_status = "connected" if is_connected else "disconnected"

    # Status is ok if the application process is running
    return {
        "status": "ok",
        "db": db_status
    }


@router.get("/api/health", summary="Detailed Health & Diagnostics Check")
async def detailed_health(
    response: Response,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Detailed diagnostic endpoint reporting database status and tenant-scoped counts."""
    is_connected = await db_manager.is_connected()
    db_status = "connected" if is_connected else "disconnected"

    collections_count = {}
    if is_connected and db_manager.async_db is not None:
        try:
            col_filter = org_filter(ctx)
            for col_name in ["directors", "meetings", "glossary"]:
                count = await db_manager.async_db[col_name].count_documents(col_filter)
                collections_count[col_name] = count
        except Exception:
            collections_count["error"] = "count_unavailable"

    return {
        "status": "ok",
        "db": db_status,
        "service": "api_orchestrator",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0",
        "environment": settings.APP_ENV,
        "stt_provider": settings.STT_PROVIDER,
        "collections": collections_count
    }
