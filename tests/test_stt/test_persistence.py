import asyncio
import logging
import time
from typing import Any, Dict, Optional

import mongomock
import pytest

from boardmeet_stt.core.db import MongoDBManager
from boardmeet_stt.schemas.schemas import WordTimestamp
from boardmeet_stt.stt.persistence import (
    AsyncWordPersistenceBuffer,
    CircuitBreakerState,
)


class _AsyncMockCollection:
    """Thin async wrapper around a mongomock collection supporting failure & latency injection."""

    def __init__(self, sync_collection, state: dict):
        self._col = sync_collection
        self._state = state

    async def update_one(self, filter_doc: Dict[str, Any], update_doc: Dict[str, Any], upsert: bool = False):
        self._state["update_calls"] += 1
        latency = self._state.get("latency_s", 0.0)
        if latency > 0:
            await asyncio.sleep(latency)

        if self._state.get("fail_writes", False):
            raise ConnectionError("Simulated MongoDB write failure / network timeout")

        return self._col.update_one(filter_doc, update_doc, upsert=upsert)

    async def insert_one(self, doc: Dict[str, Any]):
        return self._col.insert_one(doc)

    async def find_one(self, filter_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self._col.find_one(filter_doc)


class _AsyncMockDatabase:
    def __init__(self, sync_db, state: dict):
        self._db = sync_db
        self._state = state

    def __getitem__(self, name: str) -> _AsyncMockCollection:
        return _AsyncMockCollection(self._db[name], self._state)


class FakeAsyncDBManager:
    """Mock MongoDBManager wrapping real mongomock BSON execution with outage toggles."""

    def __init__(self):
        self._client = mongomock.MongoClient()
        self._sync_db = self._client["board_meeting_db"]
        self.state: Dict[str, Any] = {
            "disconnected": False,
            "fail_writes": False,
            "latency_s": 0.0,
            "update_calls": 0,
            "ensure_calls": 0,
        }
        self._async_db = _AsyncMockDatabase(self._sync_db, self.state)

    @property
    def async_db(self):
        if self.state["disconnected"]:
            return None
        return self._async_db

    async def ensure_connected(self) -> bool:
        self.state["ensure_calls"] += 1
        return not self.state["disconnected"]

    def seed_meeting(self, meeting_id: str) -> None:
        self._sync_db["meetings"].insert_one(
            {
                "_id": meeting_id,
                "title": "Q3 Board Review",
                "raw_words": [],
            }
        )

    def get_meeting_words(self, meeting_id: str):
        doc = self._sync_db["meetings"].find_one({"_id": meeting_id})
        return doc["raw_words"] if doc else []


def _make_words(count: int, offset: int = 0) -> list[WordTimestamp]:
    return [
        WordTimestamp(
            word=f"word_{offset + i}",
            start=round((offset + i) * 0.5, 2),
            end=round((offset + i) * 0.5 + 0.4, 2),
            confidence=0.95,
        )
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_high_volume_sequential_ingestion_500_words():
    """Stream 500 words rapidly and verify sequential batched persistence into MongoDB."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_high_vol_500"
    fake_db.seed_meeting(meeting_id)

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=1.5,
        db_manager_instance=fake_db,
    )
    await buf.start()

    words = _make_words(500)
    for w in words:
        await buf.add_word(w)

    persisted_total = await buf.close()
    stored_words = fake_db.get_meeting_words(meeting_id)
    metrics = buf.get_metrics()

    assert persisted_total == 500
    assert len(stored_words) == 500
    assert [w["word"] for w in stored_words] == [f"word_{i}" for i in range(500)]
    assert stored_words[-1]["start"] == 249.5
    assert metrics["pending_queue_size"] == 0
    assert metrics["fallback_queue_size"] == 0
    assert metrics["flush_batches_count"] >= 33
    assert metrics["circuit_state"] == CircuitBreakerState.CLOSED.value


@pytest.mark.asyncio
async def test_size_based_immediate_flush_at_15_words():
    """Verify batch flushes immediately upon reaching 15 words before time interval expires."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_size_trigger"
    fake_db.seed_meeting(meeting_id)

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=30.0,  # Long interval isolates size-based trigger
        db_manager_instance=fake_db,
    )
    await buf.start()

    # Ingest 14 words: should remain buffered
    await buf.add_words(_make_words(14))
    await asyncio.sleep(0.05)
    assert len(fake_db.get_meeting_words(meeting_id)) == 0

    # 15th word triggers immediate size-based flush
    await buf.add_word(_make_words(1, offset=14)[0])
    await asyncio.sleep(0.08)
    stored = fake_db.get_meeting_words(meeting_id)
    assert len(stored) == 15
    assert stored[0]["word"] == "word_0"
    assert stored[-1]["word"] == "word_14"

    await buf.close()


@pytest.mark.asyncio
async def test_time_based_periodic_flusher_1_5s():
    """Verify periodic flusher triggers at default 1.5s interval for partial batches."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_timer_1_5s"
    fake_db.seed_meeting(meeting_id)

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=1.5,
        db_manager_instance=fake_db,
    )
    await buf.start()

    # Only 4 words (< batch_size 15)
    await buf.add_words(_make_words(4))
    await asyncio.sleep(0.25)
    assert len(fake_db.get_meeting_words(meeting_id)) == 0

    # Wait past 1.5s threshold -> periodic timer must flush automatically
    await asyncio.sleep(1.5)
    stored = fake_db.get_meeting_words(meeting_id)
    assert len(stored) == 4
    assert [w["word"] for w in stored] == ["word_0", "word_1", "word_2", "word_3"]

    await buf.close()


@pytest.mark.asyncio
async def test_graceful_shutdown_flush_context_manager_and_guards():
    """Verify zero leftover words on shutdown, context manager lifecycle, and close guards."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_shutdown"
    fake_db.seed_meeting(meeting_id)

    async with AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=30.0,
        db_manager_instance=fake_db,
    ) as buf:
        assert buf.is_active is True
        await buf.add_words(_make_words(7))

    assert buf.is_active is False
    stored = fake_db.get_meeting_words(meeting_id)
    assert len(stored) == 7
    assert buf.get_metrics()["pending_queue_size"] == 0

    # Idempotent second close returns total persisted count cleanly
    assert await buf.close() == 7

    # Writing after close raises RuntimeError
    with pytest.raises(RuntimeError, match="already closed"):
        await buf.add_word(_make_words(1)[0])


@pytest.mark.asyncio
async def test_resilience_circuit_breaker_and_recovery_zero_loss(caplog):
    """
    Verify circuit opens after consecutive DB failures, retains batches in FIFO fallback,
    fails fast while OPEN, and drains fallback in order upon MongoDB recovery.
    """
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_circuit"
    fake_db.seed_meeting(meeting_id)

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=0.2,
        failure_threshold=3,
        recovery_timeout=0.25,
        db_manager_instance=fake_db,
    )

    # Simulate MongoDB outage
    fake_db.state["fail_writes"] = True

    with caplog.at_level(logging.WARNING):
        await buf.start()
        # Trigger 3 batches of 15 words -> 3 failures -> opens circuit
        for b in range(3):
            await buf.add_words(_make_words(15, offset=b * 15))
            await buf.flush()

        metrics_open = buf.get_metrics()
        assert metrics_open["circuit_state"] == CircuitBreakerState.OPEN.value
        assert metrics_open["fallback_queue_size"] == 45
        assert metrics_open["total_persisted"] == 0
        assert len(fake_db.get_meeting_words(meeting_id)) == 0

        calls_when_opened = fake_db.state["update_calls"]
        # Stream 5 more words while circuit is OPEN -> fail-fast skips DB call
        await buf.add_words(_make_words(5, offset=45))
        await buf.flush()
        assert fake_db.state["update_calls"] == calls_when_opened
        assert buf.get_metrics()["fallback_queue_size"] == 50

        # Restore DB connectivity and wait past recovery_timeout
        fake_db.state["fail_writes"] = False
        await asyncio.sleep(0.30)

        # Stream new words -> Half-Open probe drains [0..49] first, then writes [50..54]
        await buf.add_words(_make_words(5, offset=50))
        total_persisted = await buf.close()

    assert total_persisted == 55
    stored = fake_db.get_meeting_words(meeting_id)
    assert len(stored) == 55
    assert [w["word"] for w in stored] == [f"word_{i}" for i in range(55)]
    assert buf.get_metrics()["circuit_state"] == CircuitBreakerState.CLOSED.value
    assert buf.get_metrics()["fallback_queue_size"] == 0
    assert any("CircuitBreaker OPEN" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_fallback_fifo_capacity_limit_5000_words():
    """Verify fallback queue enforces 5,000-word max FIFO capacity during extended outage."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_cap_5000"
    fake_db.seed_meeting(meeting_id)
    fake_db.state["disconnected"] = True

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=100,
        flush_interval=5.0,
        max_fallback_capacity=5000,
        failure_threshold=1,
        recovery_timeout=10.0,
        db_manager_instance=fake_db,
    )
    await buf.start()

    # Ingest 5,200 words while disconnected -> oldest 200 evicted, newest 5,000 retained
    await buf.add_words(_make_words(5200))
    await buf.flush()

    metrics = buf.get_metrics()
    assert metrics["total_ingested"] == 5200
    assert metrics["fallback_queue_size"] == 5000
    assert metrics["dropped_words_count"] == 200
    assert metrics["total_persisted"] == 0

    # Recover connection and drain via explicit flush
    fake_db.state["disconnected"] = False
    buf._circuit_opened_at = 0.0  # Allow immediate recovery probe
    persisted = await buf.close()

    assert persisted == 5000
    stored = fake_db.get_meeting_words(meeting_id)
    assert len(stored) == 5000
    assert stored[0]["word"] == "word_200"
    assert stored[-1]["word"] == "word_5199"


@pytest.mark.asyncio
async def test_non_blocking_ingestion_under_slow_db():
    """Verify ingestion returns without blocking event loop even with slow MongoDB writes."""
    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_nonblocking"
    fake_db.seed_meeting(meeting_id)
    fake_db.state["latency_s"] = 0.12

    buf = AsyncWordPersistenceBuffer(
        meeting_id=meeting_id,
        batch_size=15,
        flush_interval=1.5,
        db_manager_instance=fake_db,
    )
    await buf.start()

    heartbeat_ticks = 0

    async def heartbeat():
        nonlocal heartbeat_ticks
        for _ in range(5):
            await asyncio.sleep(0.02)
            heartbeat_ticks += 1

    hb_task = asyncio.create_task(heartbeat())

    t0 = time.monotonic()
    await buf.add_words(_make_words(30))
    ingest_elapsed = time.monotonic() - t0

    await hb_task
    total_persisted = await buf.close()

    assert ingest_elapsed < 0.08  # Enqueue stays sub-millisecond despite 0.12s DB write latency
    assert heartbeat_ticks == 5
    assert total_persisted == 30
    assert len(fake_db.get_meeting_words(meeting_id)) == 30


@pytest.mark.asyncio
async def test_validation_dict_input_and_db_manager_reconnect():
    """Verify parameter validation, dict payload coercion, and MongoDBManager.ensure_connected."""
    with pytest.raises(ValueError, match="meeting_id"):
        AsyncWordPersistenceBuffer(meeting_id="   ")
    with pytest.raises(ValueError, match="batch_size"):
        AsyncWordPersistenceBuffer(meeting_id="m1", batch_size=0)
    with pytest.raises(ValueError, match="flush_interval"):
        AsyncWordPersistenceBuffer(meeting_id="m1", flush_interval=0)

    fake_db = FakeAsyncDBManager()
    meeting_id = "mtg_dict"
    fake_db.seed_meeting(meeting_id)

    buf = AsyncWordPersistenceBuffer(meeting_id=meeting_id, db_manager_instance=fake_db)
    await buf.add_word({"word": "EBITDA", "start": 1.0, "end": 1.5})
    assert await buf.close() == 1
    assert fake_db.get_meeting_words(meeting_id)[0]["word"] == "EBITDA"

    # Verify MongoDBManager.ensure_connected gracefully attempts connect when disconnected
    mgr = MongoDBManager()
    assert await mgr.is_connected() is False
    # Connecting to unreachable localhost port or mocked connect fails cleanly without raising
    mgr_connected = await mgr.ensure_connected()
    assert isinstance(mgr_connected, bool)
    await mgr.close()


@pytest.mark.asyncio
async def test_mongo_manager_avoids_motor_truthiness_checks():
    """Verify MongoDBManager never uses truthiness (`if self.client` / `if self.db`) on Motor objects."""

    class _NoBoolMixin:
        def __bool__(self):
            raise NotImplementedError("Truth value testing is not supported by Motor/PyMongo objects.")

    class _StrictCollection(_NoBoolMixin):
        def __init__(self, calls: list):
            self._calls = calls

        async def create_index(self, keys):
            self._calls.append(keys)

    class _StrictDatabase(_NoBoolMixin):
        def __init__(self):
            self.index_calls = []

        def __getitem__(self, name: str):
            return _StrictCollection(self.index_calls)

    class _StrictAdmin(_NoBoolMixin):
        async def command(self, cmd: str):
            assert cmd == "ping"
            return {"ok": 1}

    class _StrictClient(_NoBoolMixin):
        def __init__(self, db_obj):
            self.admin = _StrictAdmin()
            self._db = db_obj
            self.closed = False

        def __getitem__(self, name: str):
            return self._db

        def close(self):
            self.closed = True

    mgr = MongoDBManager()
    strict_db = _StrictDatabase()
    strict_client = _StrictClient(strict_db)
    mgr.client = strict_client
    mgr.db = strict_db
    mgr._is_connected = True

    assert await mgr.is_connected() is True
    await mgr.init_indexes()
    assert len(strict_db.index_calls) == 6
    await mgr.close()
    assert strict_client.closed is True
    assert mgr.client is None and mgr.db is None and mgr._is_connected is False
