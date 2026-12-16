import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Optional
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
import pymongo

try:
    import certifi
    CERTIFI_CA_FILE = certifi.where()
except ImportError:
    CERTIFI_CA_FILE = None

from boardmeet_stt.core.config import settings

logger = logging.getLogger("boardmeet_stt.db")


class MongoDBManager:
    """Manages asynchronous MongoDB connection pool via Motor with Atlas TLS & safe reconnection."""

    def __init__(self):
        self.client: Optional[AsyncIOMotorClient] = None
        self.db: Optional[AsyncIOMotorDatabase] = None
        self._is_connected: bool = False
        self._last_uri: Optional[str] = None
        self._last_db_name: Optional[str] = None
        # Track connect locks per event loop so module singleton stays pytest-loop safe on Python 3.10
        self._connect_locks: dict[int, asyncio.Lock] = {}

    def _get_connect_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        lock = self._connect_locks.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            self._connect_locks[loop_id] = lock
        return lock

    @property
    def async_db(self) -> Optional[AsyncIOMotorDatabase]:
        """Convenience property for accessing the database handle."""
        return self.db

    def get_async_db(self) -> Optional[AsyncIOMotorDatabase]:
        """Returns the active async database handle."""
        return self.db

    def get_sync_db(self):
        """Returns database handle for worker / sync context if needed."""
        return self.db

    async def connect(self, uri: Optional[str] = None, db_name: Optional[str] = None) -> bool:
        mongo_uri = uri or self._last_uri or settings.MONGO_URI
        target_db = db_name or self._last_db_name or settings.MONGO_DB_NAME
        self._last_uri = mongo_uri
        self._last_db_name = target_db

        async with self._get_connect_lock():
            if self._is_connected and self.client is not None and self.db is not None:
                return True

            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None
                self.db = None

            is_atlas_or_tls = mongo_uri.startswith("mongodb+srv://") or "tls=true" in mongo_uri.lower()
            timeout_ms = 5000 if is_atlas_or_tls else 1500
            ping_timeout_s = 6.0 if is_atlas_or_tls else 2.0

            client_kwargs: dict = {
                "maxPoolSize": 50,
                "minPoolSize": 1,
                "serverSelectionTimeoutMS": timeout_ms,
                "connectTimeoutMS": timeout_ms,
                "socketTimeoutMS": timeout_ms,
            }
            if is_atlas_or_tls and CERTIFI_CA_FILE:
                client_kwargs["tlsCAFile"] = CERTIFI_CA_FILE

            try:
                self.client = AsyncIOMotorClient(mongo_uri, **client_kwargs)
                self.db = self.client[target_db]
                await asyncio.wait_for(self.client.admin.command("ping"), timeout=ping_timeout_s)
                self._is_connected = True
                await self.init_indexes()
                logger.info(f"Connected to MongoDB database '{target_db}'.")
                return True
            except Exception as exc:
                self._is_connected = False
                if self.client is not None:
                    try:
                        self.client.close()
                    except Exception:
                        pass
                self.client = None
                self.db = None
                logger.warning(f"MongoDB connection failed: {exc}. Running in mock/offline mode.")
                return False

    async def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
        self._is_connected = False

    async def is_connected(self) -> bool:
        if self.client is None or not self._is_connected:
            return False
        try:
            await asyncio.wait_for(self.client.admin.command("ping"), timeout=1.5)
            self._is_connected = True
            return True
        except Exception:
            self._is_connected = False
            return False

    async def ensure_connected(self) -> bool:
        """Verify connection health and transparently attempt reconnection if dropped."""
        if await self.is_connected():
            return True
        return await self.connect(uri=self._last_uri, db_name=self._last_db_name)

    async def init_indexes(self):
        if self.db is None or not self._is_connected:
            return
        try:
            await self.db["directors"].create_index([("name", pymongo.ASCENDING)])
            await self.db["directors"].create_index([("is_active", pymongo.ASCENDING)])
            await self.db["meetings"].create_index([("status", pymongo.ASCENDING)])
            await self.db["meetings"].create_index([("created_at", pymongo.DESCENDING)])
            await self.db["glossary"].create_index([("wrong_phrase", pymongo.ASCENDING)])
            await self.db["glossary"].create_index([("category", pymongo.ASCENDING)])
        except Exception as exc:
            logger.warning(f"Failed to create indexes: {exc}")

    @staticmethod
    def transcript_reset_fields(clear_audio_path: bool = True) -> dict:
        """Return canonical empty transcript/artifact fields used when resetting a meeting session."""
        fields = {
            "raw_words": [],
            "speaker_segments": [],
            "diarized_transcript": [],
            "exported_files": {},
            "diarized_at": None,
            "exported_at": None,
            "ended_at": None,
            "glossary_applied": False,
        }
        if clear_audio_path:
            fields["audio_path"] = None
        return fields

    @staticmethod
    def transcript_lock_unset_fields() -> dict:
        """Return lock/error fields to clear via MongoDB `$unset` when resetting a meeting."""
        return {
            "diarization_locked_at": "",
            "diarization_worker_pid": "",
            "diarization_error": "",
        }

    async def ensure_tenant_indexes(self) -> None:
        """Create multi-tenant compound indexes alongside existing collections when connected."""
        if self.db is None:
            return
        try:
            await self.db["directors"].create_index([("org_id", 1), ("is_active", 1)])
            await self.db["meetings"].create_index([("org_id", 1), ("status", 1), ("created_at", -1)])
            await self.db["glossary"].create_index([("org_id", 1), ("wrong_phrase", 1)])
        except Exception as exc:
            logger.warning(f"Failed to ensure tenant indexes: {exc}")

    @staticmethod
    async def find_docs(
        collection: Any,
        query: Optional[dict] = None,
        projection: Optional[dict] = None,
        *,
        sort_field: Optional[str] = None,
        sort_dir: int = -1,
        limit: Optional[int] = None,
    ) -> list[dict]:
        """
        Execute `collection.find` supporting both Motor `projection` and single-arg test fakes,
        applying projection exclusion + sorting + capping safely across both backends.
        """
        q = query or {}
        used_fallback = False
        if projection is not None:
            try:
                cursor = collection.find(q, projection)
            except TypeError:
                cursor = collection.find(q)
                used_fallback = True
        else:
            cursor = collection.find(q)

        if sort_field and hasattr(cursor, "sort"):
            cursor = cursor.sort(sort_field, sort_dir)
        if limit is not None and hasattr(cursor, "limit"):
            cursor = cursor.limit(limit)

        results: list[dict] = []
        async for doc in cursor:
            if projection and used_fallback:
                for field, mode in projection.items():
                    if not mode:
                        doc.pop(field, None)
            results.append(doc)
            if limit is not None and not hasattr(cursor, "limit") and len(results) >= limit:
                break

        if sort_field and not hasattr(cursor, "sort"):
            def _sort_key(doc: dict):
                val = doc.get(sort_field)
                if val is None:
                    return (0, 0.0, "")
                if hasattr(val, "timestamp"):
                    return (1, float(val.timestamp()), "")
                return (1, 0.0, str(val))

            results.sort(key=_sort_key, reverse=(sort_dir < 0))
            if limit is not None:
                results = results[:limit]
        return results

    async def get_meeting_safe(self, meeting_id: str) -> Optional[dict]:
        """Fetch a meeting document defensively without failing on stale/closed test event loops."""
        db = self.get_async_db()
        if db is None:
            return None
        try:
            return await db["meetings"].find_one({"_id": meeting_id})
        except Exception as exc:
            logger.warning(f"Failed to look up meeting '{meeting_id}' cleanly: {exc}")
            return None

    async def ensure_meeting_document(
        self,
        meeting_id: str,
        stt_provider: str = "mock",
        title: Optional[str] = None,
        reset_transcript: bool = True,
        org_id: str = "default",
        allow_overwrite_completed: Optional[bool] = None,
    ) -> bool:
        """
        Ensure a valid MeetingInDB document exists in `meetings` and mark status='recording'
        so WebSocket sessions started directly without POST /api/meetings still persist words.

        Protects finalized (`status == 'completed'`) meetings from accidental overwrite when
        `reset_transcript=True` unless `allow_overwrite_completed=True`, and rejects cross-tenant
        collisions when the meeting belongs to another `org_id`.
        """
        db = self.get_async_db()
        if db is None:
            return False

        from boardmeet_stt.core.config import settings

        allow_overwrite = (
            settings.ALLOW_OVERWRITE_COMPLETED
            if allow_overwrite_completed is None
            else allow_overwrite_completed
        )

        meetings_col = db["meetings"]
        if hasattr(meetings_col, "find_one"):
            try:
                existing = await meetings_col.find_one({"_id": meeting_id})
            except Exception as exc:
                logger.warning(f"Failed pre-check for meeting '{meeting_id}': {exc}")
                return False
            if existing is not None:
                existing_org = existing.get("org_id")
                if existing_org and existing_org != org_id:
                    logger.warning(
                        f"Cross-tenant meeting overwrite blocked for '{meeting_id}' "
                        f"(owner={existing_org}, caller={org_id})."
                    )
                    return False
                if reset_transcript and not allow_overwrite and existing.get("status") == "completed":
                    logger.warning(
                        f"Blocked reset_transcript overwrite on finalized completed meeting '{meeting_id}'."
                    )
                    return False

        now = datetime.now(timezone.utc)
        reset_fields = self.transcript_reset_fields(clear_audio_path=True)
        set_on_insert: dict = {
            "org_id": org_id,
            "title": title or f"Board Meeting ({meeting_id})",
            "created_at": now,
        }
        set_fields: dict = {
            "status": "recording",
            "stt_provider": stt_provider,
        }
        update_doc: dict = {
            "$setOnInsert": set_on_insert,
            "$set": set_fields,
        }
        if reset_transcript:
            # Never place the same key in both $set and $setOnInsert (MongoDB write conflict).
            set_fields.update(reset_fields)
            update_doc["$unset"] = self.transcript_lock_unset_fields()
        else:
            set_on_insert.update(reset_fields)

        try:
            await meetings_col.update_one(
                {"_id": meeting_id},
                update_doc,
                upsert=True,
            )
            return True
        except Exception as exc:
            logger.warning(f"Failed to ensure meeting document '{meeting_id}': {exc}")
            return False

    async def finalize_meeting_document(
        self,
        meeting_id: str,
        audio_path: Optional[str] = None,
        status: str = "completed",
    ) -> bool:
        """Update meeting lifecycle status, audio_path, and ended_at timestamp on stream close."""
        if self.db is None:
            return False
        try:
            update_fields: dict = {
                "status": status,
                "ended_at": datetime.now(timezone.utc),
            }
            if audio_path is not None:
                update_fields["audio_path"] = audio_path
            await self.db["meetings"].update_one(
                {"_id": meeting_id},
                {"$set": update_fields},
            )
            return True
        except Exception as exc:
            logger.warning(f"Failed to finalize meeting document '{meeting_id}': {exc}")
            return False


# Global singleton instance
db_manager = MongoDBManager()


def get_async_db() -> Optional[AsyncIOMotorDatabase]:
    return db_manager.get_async_db()


def get_sync_db():
    return db_manager.get_sync_db()
