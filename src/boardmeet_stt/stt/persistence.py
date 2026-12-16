import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import logging
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Union

from boardmeet_stt.core.db import MongoDBManager, db_manager
from boardmeet_stt.schemas.schemas import WordTimestamp

logger = logging.getLogger("stt_gateway.persistence")

DEFAULT_BATCH_SIZE = 15
DEFAULT_FLUSH_INTERVAL_SEC = 1.5
DEFAULT_MAX_FALLBACK_CAPACITY = 5000
DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_RECOVERY_TIMEOUT_SEC = 5.0


class CircuitBreakerState(str, Enum):
    """Circuit breaker states protecting MongoDB write loops."""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _StopCommand:
    """Internal queue sentinel triggering clean drain and shutdown."""
    pass


@dataclass
class _FlushCommand:
    """Internal queue command synchronizing explicit flush calls."""
    done_event: asyncio.Event


_STOP_SENTINEL = _StopCommand()


class AsyncWordPersistenceBuffer:
    """
    Non-Blocking Async MongoDB Persistence Engine for Word Timestamps (Phase 2.3):

    Buffers live transcribed `WordTimestamp` tokens from Sarvam Saaras v3 and
    flushes them in batches to MongoDB `meetings.raw_words` without blocking the
    FastAPI orchestrator or WebSocket streaming loops.

    Trigger Policies (whichever occurs first):
    - Size-based: Flush immediately once `batch_size` (default 15) words accumulate.
    - Time-based: Flush every `flush_interval` (default 1.5s) from batch onset.
    - Shutdown: Gracefully drains remaining queued and fallback words on `close()`.

    Resilience & Circuit Breaker:
    - Maintains a bounded FIFO fallback queue (default 5,000 words) during MongoDB outages.
    - Opens circuit after consecutive failures to avoid hammering a down database.
    - Half-open recovery drains older fallback batches BEFORE newer words in strict FIFO order.
    """

    def __init__(
        self,
        meeting_id: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        flush_interval: float = DEFAULT_FLUSH_INTERVAL_SEC,
        max_fallback_capacity: int = DEFAULT_MAX_FALLBACK_CAPACITY,
        db_manager_instance: Optional[Any] = None,
        collection_name: str = "meetings",
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        recovery_timeout: float = DEFAULT_RECOVERY_TIMEOUT_SEC,
        upsert_missing: bool = False,
        stt_provider: str = "mock",
    ):
        if not meeting_id or not str(meeting_id).strip():
            raise ValueError("meeting_id must be a non-empty string.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if flush_interval <= 0:
            raise ValueError("flush_interval must be strictly positive.")
        if max_fallback_capacity < 1:
            raise ValueError("max_fallback_capacity must be at least 1.")
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout must be non-negative.")

        self.meeting_id = str(meeting_id).strip()
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.max_fallback_capacity = max_fallback_capacity
        self._db_manager: Union[MongoDBManager, Any] = (
            db_manager_instance if db_manager_instance is not None else db_manager
        )
        self.collection_name = collection_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.upsert_missing = upsert_missing
        self.stt_provider = stt_provider

        self._ingest_queue: Optional[asyncio.Queue[Any]] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._fallback_queue: Deque[WordTimestamp] = deque()

        self._started: bool = False
        self._closed: bool = False
        self._active_batch_len: int = 0

        # Circuit breaker state
        self._circuit_state: CircuitBreakerState = CircuitBreakerState.CLOSED
        self._consecutive_failures: int = 0
        self._circuit_opened_at: Optional[float] = None

        # Telemetry metrics
        self._total_ingested: int = 0
        self._total_persisted: int = 0
        self._dropped_words: int = 0
        self._flush_batches: int = 0
        self._failed_flushes: int = 0

    @property
    def is_active(self) -> bool:
        """Returns True if persistence worker is started and not closed."""
        return self._started and not self._closed

    @property
    def circuit_state(self) -> CircuitBreakerState:
        """Current state of the MongoDB persistence circuit breaker."""
        return self._circuit_state

    async def start(self) -> None:
        """Initialize async queue and start background periodic flusher task."""
        if self._started:
            return
        if self._closed:
            raise RuntimeError(
                f"AsyncWordPersistenceBuffer for meeting '{self.meeting_id}' is closed and cannot restart."
            )

        self._ingest_queue = asyncio.Queue(maxsize=10000)
        self._started = True
        self._worker_task = asyncio.create_task(
            self._flusher_loop(),
            name=f"word_persistence_{self.meeting_id}",
        )
        logger.info(
            f"[{self._utc_now()}] AsyncWordPersistenceBuffer started for meeting '{self.meeting_id}' "
            f"(batch_size={self.batch_size}, flush_interval={self.flush_interval}s, "
            f"fallback_cap={self.max_fallback_capacity})"
        )

    async def add_word(self, word: Union[WordTimestamp, Dict[str, Any]]) -> None:
        """
        Enqueue a single finalized WordTimestamp non-blockingly for batched persistence.
        Auto-starts the background worker if not yet started.
        """
        if self._closed:
            raise RuntimeError(
                f"AsyncWordPersistenceBuffer for meeting '{self.meeting_id}' is already closed."
            )

        if not self._started:
            await self.start()

        word_obj = word if isinstance(word, WordTimestamp) else WordTimestamp(**word)
        assert self._ingest_queue is not None
        await self._ingest_queue.put(word_obj)
        self._total_ingested += 1

    async def add_words(self, words: Sequence[Union[WordTimestamp, Dict[str, Any]]]) -> None:
        """Enqueue a sequence of WordTimestamp objects cleanly in order."""
        if not words:
            return
        for word in words:
            await self.add_word(word)

    async def flush(self) -> int:
        """
        Synchronously wait until all currently queued words have been flushed
        (or moved into fallback if MongoDB is unavailable).
        """
        if not self._started or self._closed:
            if self._fallback_queue:
                await self._drain_or_store([])
            return self._total_persisted

        assert self._ingest_queue is not None
        done_event = asyncio.Event()
        await self._ingest_queue.put(_FlushCommand(done_event=done_event))
        await done_event.wait()
        return self._total_persisted

    async def close(self) -> int:
        """
        Gracefully flush all remaining buffered and queued words and stop the worker.

        Returns:
            Total count of words persisted to MongoDB for this meeting session.
        """
        if self._closed:
            if self._worker_task is not None:
                await self._worker_task
                self._worker_task = None
            return self._total_persisted

        self._closed = True

        if self._started and self._ingest_queue is not None:
            await self._ingest_queue.put(_STOP_SENTINEL)

        if self._worker_task is not None:
            await self._worker_task
            self._worker_task = None
        elif self._fallback_queue:
            await self._drain_or_store([])

        logger.info(
            f"[{self._utc_now()}] AsyncWordPersistenceBuffer closed for meeting '{self.meeting_id}': "
            f"ingested={self._total_ingested}, persisted={self._total_persisted}, "
            f"fallback_remaining={len(self._fallback_queue)}, dropped={self._dropped_words}."
        )
        return self._total_persisted

    async def _flusher_loop(self) -> None:
        """
        Background consumer coordinating size-based (15 words) and time-based (1.5s)
        batch flushes, explicit flush barriers, and clean shutdown draining.
        """
        assert self._ingest_queue is not None
        pending_batch: List[WordTimestamp] = []
        batch_started_at: Optional[float] = None
        last_idle_check_at: float = time.monotonic()

        while True:
            self._active_batch_len = len(pending_batch)

            if pending_batch and batch_started_at is not None:
                elapsed = time.monotonic() - batch_started_at
                timeout = max(0.01, self.flush_interval - elapsed)
            else:
                elapsed = time.monotonic() - last_idle_check_at
                timeout = max(0.01, self.flush_interval - elapsed)

            shutdown_requested = False
            flush_events: List[asyncio.Event] = []

            try:
                item = await asyncio.wait_for(self._ingest_queue.get(), timeout=timeout)
                self._ingest_queue.task_done()

                if isinstance(item, _StopCommand):
                    shutdown_requested = True
                elif isinstance(item, _FlushCommand):
                    flush_events.append(item.done_event)
                else:
                    if not pending_batch:
                        batch_started_at = time.monotonic()
                    pending_batch.append(item)

                # Greedily drain already-queued items up to batch_size (or until barrier/stop)
                while len(pending_batch) < self.batch_size and not self._ingest_queue.empty():
                    extra = self._ingest_queue.get_nowait()
                    self._ingest_queue.task_done()

                    if isinstance(extra, _StopCommand):
                        shutdown_requested = True
                        break
                    elif isinstance(extra, _FlushCommand):
                        flush_events.append(extra.done_event)
                    else:
                        if not pending_batch:
                            batch_started_at = time.monotonic()
                        pending_batch.append(extra)

                # On shutdown, drain EVERY remaining word cleanly from queue
                if shutdown_requested:
                    while not self._ingest_queue.empty():
                        extra = self._ingest_queue.get_nowait()
                        self._ingest_queue.task_done()
                        if isinstance(extra, _FlushCommand):
                            flush_events.append(extra.done_event)
                        elif not isinstance(extra, _StopCommand):
                            pending_batch.append(extra)

                self._active_batch_len = len(pending_batch)
                time_expired = (
                    batch_started_at is not None
                    and (time.monotonic() - batch_started_at) >= self.flush_interval
                )

                should_flush = (
                    len(pending_batch) >= self.batch_size
                    or time_expired
                    or shutdown_requested
                    or bool(flush_events)
                )

                if should_flush:
                    if pending_batch or self._fallback_queue:
                        await self._drain_or_store(pending_batch)
                        pending_batch.clear()
                        self._active_batch_len = 0
                        batch_started_at = None
                    last_idle_check_at = time.monotonic()

                for ev in flush_events:
                    ev.set()

                if shutdown_requested:
                    break

            except asyncio.TimeoutError:
                self._active_batch_len = len(pending_batch)
                if pending_batch or self._fallback_queue:
                    await self._drain_or_store(pending_batch)
                    pending_batch.clear()
                    self._active_batch_len = 0
                    batch_started_at = None
                last_idle_check_at = time.monotonic()

    async def _drain_or_store(self, pending_batch: List[WordTimestamp]) -> bool:
        """
        Persist FIFO fallback queue followed by current `pending_batch` under
        circuit breaker protection. Returns True if DB writes succeeded cleanly.
        """
        if not pending_batch and not self._fallback_queue:
            return True

        # 1. Circuit Breaker gate check
        if self._circuit_state == CircuitBreakerState.OPEN:
            elapsed = time.monotonic() - (self._circuit_opened_at or 0.0)
            if elapsed < self.recovery_timeout:
                if pending_batch:
                    self._enqueue_fallback(
                        pending_batch,
                        reason=f"Circuit OPEN ({self.recovery_timeout - elapsed:.2f}s until probe)",
                    )
                return False

            self._circuit_state = CircuitBreakerState.HALF_OPEN
            logger.info(
                f"[{self._utc_now()}] CircuitBreaker transitioning to HALF_OPEN for meeting "
                f"'{self.meeting_id}' (probing MongoDB recovery...)"
            )

        # 2. Obtain active async MongoDB handle (attempt reconnect if unavailable)
        db = await self._resolve_async_db()
        if db is None:
            self._record_failure("MongoDB async database handle unavailable / disconnected.")
            if pending_batch:
                self._enqueue_fallback(pending_batch, reason="MongoDB disconnected")
            return False

        # 3. Drain fallback backlog FIRST to preserve strict chronological raw_words order
        if self._fallback_queue:
            drain_chunk_size = max(self.batch_size, 100)
            while self._fallback_queue:
                chunk = []
                for idx, w in enumerate(self._fallback_queue):
                    if idx >= drain_chunk_size:
                        break
                    chunk.append(w)

                try:
                    await self._execute_mongo_push(db, chunk)
                except Exception as exc:
                    self._record_failure(f"MongoDB fallback drain failed: {exc}")
                    if pending_batch:
                        self._enqueue_fallback(pending_batch, reason="Fallback drain failure")
                    return False

                for _ in range(len(chunk)):
                    self._fallback_queue.popleft()
                self._total_persisted += len(chunk)
                self._flush_batches += 1

            logger.info(
                f"[{self._utc_now()}] Drained fallback backlog cleanly for meeting '{self.meeting_id}'."
            )

        # 4. Write current batch after fallback backlog is empty
        if pending_batch:
            # Slice into chunks if large explicit drain occurred on shutdown
            chunk_limit = max(self.batch_size, 500)
            for start in range(0, len(pending_batch), chunk_limit):
                batch_slice = pending_batch[start : start + chunk_limit]
                try:
                    await self._execute_mongo_push(db, batch_slice)
                except Exception as exc:
                    self._record_failure(f"MongoDB batch write failed: {exc}")
                    remaining = pending_batch[start:]
                    self._enqueue_fallback(remaining, reason="MongoDB write exception")
                    return False

                self._total_persisted += len(batch_slice)
                self._flush_batches += 1

        self._record_success()
        return True

    async def _resolve_async_db(self) -> Optional[Any]:
        """Resolve Motor/mock async DB handle, invoking ensure_connected if currently None."""
        db = getattr(self._db_manager, "async_db", None)
        if db is not None:
            return db

        ensure_fn = getattr(self._db_manager, "ensure_connected", None)
        if callable(ensure_fn):
            try:
                await ensure_fn()
            except Exception as exc:
                logger.warning(f"[{self._utc_now()}] MongoDB ensure_connected error: {exc}")
            db = getattr(self._db_manager, "async_db", None)
        return db

    async def _execute_mongo_push(self, db: Any, batch_words: List[WordTimestamp]) -> None:
        """Execute batched `$push` with `$each` update query against `meetings.raw_words`."""
        serialized = [w.model_dump() for w in batch_words]
        result = await db[self.collection_name].update_one(
            {"_id": self.meeting_id},
            {"$push": {"raw_words": {"$each": serialized}}},
        )

        matched = getattr(result, "matched_count", None)
        if isinstance(matched, int) and matched == 0:
            if self.upsert_missing:
                now = datetime.now(timezone.utc)
                await db[self.collection_name].update_one(
                    {"_id": self.meeting_id},
                    {
                        "$setOnInsert": {
                            "title": f"Board Meeting ({self.meeting_id})",
                            "status": "recording",
                            "stt_provider": self.stt_provider,
                            "diarized_transcript": [],
                            "exported_files": {},
                            "audio_path": None,
                            "created_at": now,
                        },
                        "$push": {"raw_words": {"$each": serialized}},
                    },
                    upsert=True,
                )
            else:
                logger.warning(
                    f"[{self._utc_now()}] Meeting document '{self.meeting_id}' not found in "
                    f"'{self.collection_name}'; update matched 0 documents."
                )

    def _enqueue_fallback(self, words: Sequence[WordTimestamp], reason: str) -> None:
        """Retain unpersisted words in bounded FIFO fallback queue with overflow tracking."""
        if not words:
            return

        dropped_now = 0
        for word in words:
            if len(self._fallback_queue) >= self.max_fallback_capacity:
                self._fallback_queue.popleft()
                self._dropped_words += 1
                dropped_now += 1
            self._fallback_queue.append(word)

        logger.warning(
            f"[{self._utc_now()}] Persisting delayed ({reason}) for meeting '{self.meeting_id}': "
            f"retained {len(words)} word(s) in FIFO fallback buffer "
            f"(size={len(self._fallback_queue)}/{self.max_fallback_capacity}, total_dropped={self._dropped_words})."
        )
        if dropped_now > 0:
            logger.error(
                f"[{self._utc_now()}] CRITICAL: FIFO fallback capacity ({self.max_fallback_capacity}) "
                f"exceeded for meeting '{self.meeting_id}'! Dropped {dropped_now} oldest word(s)."
            )

    def _record_failure(self, detail: str) -> None:
        """Update circuit breaker failure counters and open circuit when threshold is reached."""
        self._failed_flushes += 1
        self._consecutive_failures += 1

        if self._circuit_state == CircuitBreakerState.HALF_OPEN or (
            self._consecutive_failures >= self.failure_threshold
        ):
            self._circuit_state = CircuitBreakerState.OPEN
            self._circuit_opened_at = time.monotonic()
            logger.warning(
                f"[{self._utc_now()}] CircuitBreaker OPEN for meeting '{self.meeting_id}' "
                f"(failures={self._consecutive_failures}, retry_after={self.recovery_timeout}s): {detail}"
            )
        else:
            logger.warning(
                f"[{self._utc_now()}] MongoDB persistence failure "
                f"({self._consecutive_failures}/{self.failure_threshold}) for meeting '{self.meeting_id}': {detail}"
            )

    def _record_success(self) -> None:
        """Reset failure counters and close circuit upon successful persistence."""
        was_degraded = self._circuit_state != CircuitBreakerState.CLOSED
        self._consecutive_failures = 0
        self._circuit_opened_at = None
        self._circuit_state = CircuitBreakerState.CLOSED
        if was_degraded:
            logger.info(
                f"[{self._utc_now()}] CircuitBreaker CLOSED (recovered) for meeting '{self.meeting_id}'."
            )

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def get_metrics(self) -> Dict[str, Any]:
        """Return operational telemetry for monitoring and unit verification."""
        pending_q = self._ingest_queue.qsize() if self._ingest_queue is not None else 0
        return {
            "meeting_id": self.meeting_id,
            "circuit_state": self._circuit_state.value,
            "total_ingested": self._total_ingested,
            "total_persisted": self._total_persisted,
            "pending_queue_size": pending_q + self._active_batch_len,
            "fallback_queue_size": len(self._fallback_queue),
            "dropped_words_count": self._dropped_words,
            "flush_batches_count": self._flush_batches,
            "failed_flush_count": self._failed_flushes,
            "consecutive_failures": self._consecutive_failures,
        }

    async def __aenter__(self) -> "AsyncWordPersistenceBuffer":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
