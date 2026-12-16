from datetime import datetime, timezone
from typing import Any, List, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from boardmeet_stt.core.db import db_manager
from boardmeet_stt.core.security import TenantContext, org_filter, verify_gateway_request
from boardmeet_stt.mom.glossary import (
    DEFAULT_BANKING_GLOSSARY,
    MAX_GLOSSARY_RULES,
    normalize_phrase,
)
from boardmeet_stt.schemas.schemas import GlossaryCategory, GlossaryInDB, GlossaryItem

router = APIRouter(prefix="/api/glossary", tags=["Corporate & Banking Glossary"])


class GlossaryUpdate(BaseModel):
    """Partial update payload for a corporate/banking glossary rule."""
    wrong_phrase: Optional[str] = Field(default=None, min_length=1, max_length=120, description="Updated wrong/phonetic phrase")
    correct_term: Optional[str] = Field(default=None, min_length=1, max_length=120, description="Updated standardized term")
    category: Optional[GlossaryCategory] = None


async def _count_glossary_rules(db: Any, ctx: TenantContext) -> int:
    coll = db["glossary"]
    q = org_filter(ctx)
    if hasattr(coll, "count_documents"):
        return int(await coll.count_documents(q))
    count = 0
    async for _ in coll.find(q):
        count += 1
    return count


def _get_db_or_503() -> Any:
    db = db_manager.get_async_db()
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is not connected",
        )
    return db


def _parse_object_id(item_id: str) -> ObjectId:
    try:
        return ObjectId(item_id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid ObjectId format",
        )


async def _get_glossary_or_404(db: Any, obj_id: ObjectId, ctx: TenantContext) -> dict:
    doc = await db["glossary"].find_one(org_filter(ctx, {"_id": obj_id}))
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Glossary item not found",
        )
    return doc


@router.get("", response_model=List[GlossaryInDB], summary="List glossary items")
async def list_glossary(
    category: Optional[GlossaryCategory] = None,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Retrieve glossary correction items ordered cleanly by phrase."""
    db = _get_db_or_503()

    base_query = {"category": category.value} if category else {}
    cursor = db["glossary"].find(org_filter(ctx, base_query))
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        items.append(doc)
    items.sort(key=lambda d: str(d.get("wrong_phrase", "")).lower())
    return items


@router.post("", response_model=GlossaryInDB, status_code=status.HTTP_201_CREATED, summary="Add glossary item")
async def add_glossary_item(
    payload: GlossaryItem,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Add a new normalized wrong-phrase to correct-term mapping with duplicate guard."""
    db = _get_db_or_503()

    normalized_wrong = normalize_phrase(payload.wrong_phrase).lower()
    cleaned_correct = normalize_phrase(payload.correct_term)
    if not normalized_wrong or not cleaned_correct:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both wrong_phrase and correct_term must be non-empty.",
        )

    existing = await db["glossary"].find_one(org_filter(ctx, {"wrong_phrase": normalized_wrong}))
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Glossary rule for '{normalized_wrong}' already exists.",
        )

    if await _count_glossary_rules(db, ctx) >= MAX_GLOSSARY_RULES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Glossary rule limit reached (maximum {MAX_GLOSSARY_RULES} rules allowed).",
        )

    doc = {
        "org_id": ctx.org_id,
        "wrong_phrase": normalized_wrong,
        "correct_term": cleaned_correct,
        "category": payload.category.value,
        "created_at": datetime.now(timezone.utc),
    }

    result = await db["glossary"].insert_one(doc)
    doc["_id"] = str(result.inserted_id)
    return doc


@router.post("/seed", summary="Seed starter banking & corporate glossary terms")
async def seed_default_glossary(ctx: TenantContext = Depends(verify_gateway_request)):
    """Idempotently populate default banking & corporate terms without duplicating existing rules."""
    db = _get_db_or_503()

    existing_phrases = set()
    async for existing_doc in db["glossary"].find(org_filter(ctx)):
        phrase = normalize_phrase(str(existing_doc.get("wrong_phrase", ""))).lower()
        if phrase:
            existing_phrases.add(phrase)

    inserted_terms: List[str] = []
    skipped_count = 0
    now = datetime.now(timezone.utc)

    for entry in DEFAULT_BANKING_GLOSSARY:
        normalized_wrong = normalize_phrase(entry["wrong_phrase"]).lower()
        if normalized_wrong in existing_phrases:
            skipped_count += 1
            continue
        doc = {
            "org_id": ctx.org_id,
            "wrong_phrase": normalized_wrong,
            "correct_term": entry["correct_term"].strip(),
            "category": entry["category"],
            "created_at": now,
        }
        await db["glossary"].insert_one(doc)
        existing_phrases.add(normalized_wrong)
        inserted_terms.append(normalized_wrong)

    return {
        "inserted_count": len(inserted_terms),
        "skipped_count": skipped_count,
        "total_rules": len(existing_phrases),
        "seeded_phrases": inserted_terms,
    }


@router.patch("/{item_id}", response_model=GlossaryInDB, summary="Update glossary item")
async def update_glossary_item(
    item_id: str,
    payload: GlossaryUpdate,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Partially update an existing glossary rule."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(item_id)
    existing = await _get_glossary_or_404(db, obj_id, ctx)

    raw_updates = payload.model_dump(exclude_unset=True)
    updates: dict = {}

    if "wrong_phrase" in raw_updates:
        normalized_wrong = normalize_phrase(str(raw_updates["wrong_phrase"] or "")).lower()
        if not normalized_wrong:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="wrong_phrase must not be empty.",
            )
        if normalized_wrong != existing.get("wrong_phrase"):
            conflict = await db["glossary"].find_one(org_filter(ctx, {"wrong_phrase": normalized_wrong}))
            if conflict and conflict.get("_id") != obj_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Glossary rule for '{normalized_wrong}' already exists.",
                )
        updates["wrong_phrase"] = normalized_wrong

    if "correct_term" in raw_updates:
        cleaned_correct = normalize_phrase(str(raw_updates["correct_term"] or ""))
        if not cleaned_correct:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="correct_term must not be empty.",
            )
        updates["correct_term"] = cleaned_correct

    if "category" in raw_updates and raw_updates["category"] is not None:
        cat_val = raw_updates["category"]
        updates["category"] = cat_val.value if isinstance(cat_val, GlossaryCategory) else str(cat_val)

    if updates:
        await db["glossary"].update_one(org_filter(ctx, {"_id": obj_id}), {"$set": updates})

    updated_doc = await _get_glossary_or_404(db, obj_id, ctx)
    updated_doc["_id"] = str(updated_doc["_id"])
    return updated_doc


@router.delete("/{item_id}", summary="Delete glossary item")
async def delete_glossary_item(
    item_id: str,
    ctx: TenantContext = Depends(verify_gateway_request),
):
    """Delete a glossary rule by ObjectId."""
    db = _get_db_or_503()
    obj_id = _parse_object_id(item_id)
    existing = await _get_glossary_or_404(db, obj_id, ctx)
    await db["glossary"].delete_one(org_filter(ctx, {"_id": obj_id}))
    return {
        "deleted": True,
        "id": item_id,
        "wrong_phrase": existing.get("wrong_phrase"),
    }
