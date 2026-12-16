import asyncio
import logging
from typing import AsyncGenerator
from boardmeet_stt.schemas.schemas import WordTimestamp
from boardmeet_stt.stt.base import BaseSTTProvider

logger = logging.getLogger("stt_gateway.mock")

# Realistic Marathi-Hindi-English boardroom sample dialogues for mock testing
MOCK_DIALOGUES = [
    [("Namaskar", 0.3), ("directors", 0.4), ("aaj", 0.2), ("cha", 0.2), ("meeting", 0.3), ("madhe", 0.2), ("aple", 0.2), ("swagat", 0.3), ("aahe", 0.2)],
    [("Let", 0.2), ("us", 0.1), ("review", 0.3), ("the", 0.1), ("Q3", 0.3), ("financial", 0.4), ("performance", 0.4)],
    [("Our", 0.2), ("EBITDA", 0.5), ("has", 0.2), ("grown", 0.3), ("by", 0.1), ("14", 0.3), ("percent", 0.3)],
    [("CASA", 0.4), ("ratio", 0.3), ("is", 0.1), ("holding", 0.3), ("firm", 0.3), ("at", 0.1), ("42", 0.3), ("percent", 0.3)],
    [("NPA", 0.4), ("provisioning", 0.5), ("requirements", 0.5), ("purnapane", 0.4), ("follow", 0.3), ("kelya", 0.3), ("ahet", 0.2)],
    [("Capital", 0.3), ("adequacy", 0.4), ("CRAR", 0.4), ("is", 0.1), ("well", 0.2), ("above", 0.3), ("regulatory", 0.4), ("norms", 0.3)]
]


class MockSarvamProvider(BaseSTTProvider):
    """
    Mock STT Provider for local development & Gate 2 verification.
    Generates realistic word-level timestamps without needing external cloud APIs.
    """

    def __init__(self, meeting_id: str):
        super().__init__(meeting_id)
        self._running = False
        self._current_time = 0.0
        self._queue: asyncio.Queue[WordTimestamp] = asyncio.Queue()
        self._producer_task: asyncio.Task = None
        self.keep_alive_count: int = 0

    async def start_stream(self) -> None:
        self.is_connected = True
        self._running = True
        self._producer_task = asyncio.create_task(self._simulate_transcription())
        logger.info(f"[Mock STT] Stream started for meeting: {self.meeting_id}")

    async def _simulate_transcription(self):
        # Initial brief pause to simulate realistic speaker preparation
        await asyncio.sleep(0.2)
        sentence_idx = 0
        while self._running:
            words = MOCK_DIALOGUES[sentence_idx % len(MOCK_DIALOGUES)]
            sentence_idx += 1

            for word_text, duration in words:
                if not self._running:
                    break
                start_t = round(self._current_time, 2)
                self._current_time += duration
                end_t = round(self._current_time, 2)

                word_obj = WordTimestamp(
                    word=word_text,
                    start=start_t,
                    end=end_t,
                    confidence=0.96
                )
                await self._queue.put(word_obj)
                await asyncio.sleep(duration * 0.5)

            # Pause between sentences
            self._current_time += 0.8
            await asyncio.sleep(0.8)

    async def send_audio_chunk(self, chunk: bytes) -> None:
        """Mock accepts audio bytes without error."""
        pass

    async def receive_events(self) -> AsyncGenerator[WordTimestamp, None]:
        while self._running or not self._queue.empty():
            try:
                word = await asyncio.wait_for(self._queue.get(), timeout=0.1)
                yield word
            except asyncio.TimeoutError:
                continue

    async def send_keep_alive(self) -> None:
        """Keep-alive heartbeat: logs 5-second pulse during silence."""
        self.keep_alive_count += 1
        logger.debug(f"[Mock STT] Keep-alive heartbeat #{self.keep_alive_count} sent for meeting {self.meeting_id}")

    async def stop_stream(self) -> None:
        self._running = False
        self.is_connected = False
        if self._producer_task and not self._producer_task.done():
            self._producer_task.cancel()
            try:
                await self._producer_task
            except asyncio.CancelledError:
                pass
        logger.info(f"[Mock STT] Stream stopped for meeting: {self.meeting_id}")
