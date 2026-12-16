from abc import ABC, abstractmethod
from typing import AsyncGenerator
from boardmeet_stt.schemas.schemas import StreamParseResult, WordTimestamp


class BaseSTTProvider(ABC):
    """
    Abstract Base Class for STT Providers.
    Follows the Adapter Pattern to allow plug-and-play switching between:
    - Mock STT Provider (Local dev & testing)
    - Sarvam AWS Provider (SageMaker Bidirectional Streaming)
    - Sarvam Generic WS Provider (Sarvam Cloud / GCP / Azure / On-Prem WebSocket)
    """

    def __init__(self, meeting_id: str):
        self.meeting_id = meeting_id
        self.is_connected = False
        self.language_code = "hi-IN"

    @abstractmethod
    async def start_stream(self) -> None:
        """Initialize connection/session with STT backend."""
        pass

    @abstractmethod
    async def send_audio_chunk(self, chunk: bytes) -> None:
        """Stream a 16kHz mono 16-bit PCM audio chunk to the STT provider."""
        pass

    @abstractmethod
    async def receive_events(self) -> AsyncGenerator[WordTimestamp, None]:
        """Asynchronously yield transcribed words with start/end timestamps."""
        pass

    async def receive_stream_results(self) -> AsyncGenerator[StreamParseResult, None]:
        """
        Yield structured StreamParseResult objects preserving `is_final` and
        `text_preview` alongside WordTimestamps for UI interim display & DB gating.
        """
        async for word in self.receive_events():
            yield StreamParseResult(
                is_final=True,
                words=[word],
                text_preview=word.word,
            )

    @abstractmethod
    async def stop_stream(self) -> None:
        """Gracefully close STT session."""
        pass

    @abstractmethod
    async def send_keep_alive(self) -> None:
        """
        Send silent dummy PCM bytes (b'\\x00' * 320) every 5s during tea breaks
        or silence to prevent connection timeout.
        """
        pass
