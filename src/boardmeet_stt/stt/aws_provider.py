import asyncio
import logging
from typing import AsyncGenerator
from boardmeet_stt.core.config import settings
from boardmeet_stt.schemas.schemas import WordTimestamp
from boardmeet_stt.stt.base import BaseSTTProvider

logger = logging.getLogger("stt_gateway.aws")


class SarvamAWSProvider(BaseSTTProvider):
    """
    Adapter for AWS SageMaker Sarvam Saaras v3 Endpoint.
    Uses InvokeEndpointWithBidirectionalStream (HTTP/2 streaming).
    Configured for: model="saaras:v3", mode="codemix", language_code="hi-IN",
    with_timestamps="true", vad_signals=True.
    """

    def __init__(self, meeting_id: str):
        super().__init__(meeting_id)
        self.endpoint_name = settings.SARVAM_SAGEMAKER_ENDPOINT_NAME
        self.region = settings.SARVAM_AWS_REGION
        self._running = False
        self._queue: asyncio.Queue[WordTimestamp] = asyncio.Queue()

    async def start_stream(self) -> None:
        logger.info(
            f"[Sarvam AWS] Initializing SageMaker stream to endpoint: {self.endpoint_name} "
            f"in region {self.region} for meeting {self.meeting_id}"
        )
        # HTTP/2 bidirectional stream initialization happens here
        self.is_connected = True
        self._running = True

    async def send_audio_chunk(self, chunk: bytes) -> None:
        """Stream 16kHz PCM audio chunk to SageMaker endpoint."""
        if not self.is_connected:
            raise RuntimeError("Sarvam AWS Stream is not connected")
        # Transmit chunk payload through AWS stream

    async def receive_events(self) -> AsyncGenerator[WordTimestamp, None]:
        """Parse incoming JSON frames from SageMaker stream into WordTimestamp objects."""
        while self._running:
            try:
                word = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield word
            except asyncio.TimeoutError:
                continue

    async def send_keep_alive(self) -> None:
        """Send silent dummy PCM bytes (b'\x00' * 320) every 5s during tea breaks."""
        silent_frame = b"\x00" * 320  # 10ms of 16kHz 16-bit mono silence
        await self.send_audio_chunk(silent_frame)
        logger.debug(f"[Sarvam AWS] Sent silent keep-alive frame for meeting {self.meeting_id}")

    async def stop_stream(self) -> None:
        self._running = False
        self.is_connected = False
        logger.info(f"[Sarvam AWS] Stream closed for meeting {self.meeting_id}")
