import asyncio
import base64
from collections import deque
import json
import logging
import time
from typing import AsyncGenerator, Deque, Optional, Union
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.protocol import State

from boardmeet_stt.core.config import settings
from boardmeet_stt.schemas.schemas import StreamParseResult, WordTimestamp
from boardmeet_stt.stt.base import BaseSTTProvider
from boardmeet_stt.stt.parser import SarvamStreamParser

logger = logging.getLogger("stt_gateway.ws")

DEFAULT_SARVAM_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
SILENT_KEEP_ALIVE_FRAME = b"\x00" * 320  # 10ms of 16kHz 16-bit mono PCM silence


class SarvamGenericWSProvider(BaseSTTProvider):
    """
    Adapter for Sarvam AI Live Streaming WebSocket endpoints
    (Official Sarvam Realtime `speech-to-text-realtime/ws`, Legacy `speech-to-text/ws`,
    or raw binary WebSocket proxies on GCP / Azure / On-Prem deployments).
    """

    def __init__(
        self,
        meeting_id: str,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "saaras:v3",
        language_code: str = "hi-IN",
        mode: Optional[str] = None,
        with_timestamps: bool = True,
        encoding: str = "pcm_s16le",
        sample_rate: int = 16000,
        keep_alive_interval: float = 5.0,
        max_retries: int = 3,
        backoff_base_delay: float = 1.0,
        max_buffered_chunks: int = 500,
        wire_protocol: str = "auto",
    ):
        super().__init__(meeting_id)
        self.base_url = (endpoint_url or settings.SARVAM_ENDPOINT_URL or DEFAULT_SARVAM_WS_URL).strip()
        self._validate_endpoint_url(self.base_url)
        self.api_key = api_key if api_key is not None else settings.SARVAM_API_KEY
        self.model = model
        self.language_code = language_code
        self.mode = mode or settings.SARVAM_MODE
        self.with_timestamps = with_timestamps
        self.encoding = encoding
        self.sample_rate = sample_rate
        self.keep_alive_interval = keep_alive_interval
        self.max_retries = max_retries
        self.backoff_base_delay = backoff_base_delay
        self.wire_protocol = self._resolve_wire_protocol(wire_protocol)

        self._ws: Optional[ClientConnection] = None
        self._running = False
        self._closing = False
        self._result_queue: asyncio.Queue[StreamParseResult] = asyncio.Queue()
        self.parser = SarvamStreamParser()
        self._pending_audio_buffer: Deque[bytes] = deque(maxlen=max_buffered_chunks)

        self._listener_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._send_lock = asyncio.Lock()
        self._reconnect_lock = asyncio.Lock()
        self._last_audio_sent_at: float = 0.0
        self._has_unfinalized_audio: bool = False
        self._final_received_event: Optional[asyncio.Event] = None

        self.keep_alive_count: int = 0
        self.reconnect_count: int = 0

    @staticmethod
    def _validate_endpoint_url(url: str) -> None:
        """Enforce ws/wss WebSocket schemes (and strict wss:// in production) to prevent SSRF."""
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("ws", "wss") or not parsed.netloc:
            raise ValueError(
                f"Invalid STT WebSocket endpoint URL '{url}': expected ws:// or wss:// with host."
            )
        if (settings.APP_ENV or "").strip().lower() == "production" and scheme != "wss":
            raise ValueError(
                f"Insecure WebSocket scheme '{scheme}://' is forbidden in production; use wss://."
            )

    def _resolve_wire_protocol(self, wire_protocol: str) -> str:
        """Select wire framing protocol cleanly based on URL or explicit override."""
        mode = (wire_protocol or "auto").strip().lower()
        if mode != "auto":
            return mode

        url_lower = self.base_url.lower()
        if "api.sarvam.ai" in url_lower:
            if "speech-to-text-realtime" in url_lower:
                return "sarvam_realtime"
            return "sarvam_legacy"
        return "raw_binary"

    @property
    def endpoint_url(self) -> str:
        """Full WebSocket URL with streaming query parameters."""
        return self._build_stream_url()

    def _build_stream_url(self) -> str:
        """Append endpoint-appropriate streaming query parameters onto base URL."""
        parsed = urlparse(self.base_url)
        existing_params = dict(parse_qsl(parsed.query))

        if self.wire_protocol == "sarvam_realtime":
            # Sarvam /speech-to-text-realtime/ws strictly supports saaras:v4 or saaras:v3-realtime
            effective_model = self.model
            if effective_model == "saaras:v3":
                effective_model = settings.SARVAM_MODEL or "saaras:v4"
            stream_params = {
                "language_code": self.language_code,
                "model": effective_model,
                "mode": self.mode,
                "return_timestamps": "true" if self.with_timestamps else "false",
                "encoding": "linear16",
                "sample_rate": str(self.sample_rate),
            }
        elif self.wire_protocol == "sarvam_legacy":
            stream_params = {
                "language-code": self.language_code,
                "model": self.model,
                "mode": self.mode,
                "input_audio_codec": self.encoding,
                "sample_rate": str(self.sample_rate),
                "vad_signals": "true",
            }
        else:
            stream_params = {
                "model": self.model,
                "language_code": self.language_code,
                "with_timestamps": "true" if self.with_timestamps else "false",
                "encoding": self.encoding,
                "sample_rate": str(self.sample_rate),
            }

        merged_params = {**existing_params, **stream_params}
        return urlunparse(parsed._replace(query=urlencode(merged_params)))

    def _build_headers(self) -> Optional[dict[str, str]]:
        """Build WebSocket authentication headers matching the target wire protocol."""
        if not self.api_key:
            return None
        if self.wire_protocol in ("sarvam_realtime", "sarvam_legacy"):
            return {"Api-Subscription-Key": self.api_key}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _format_outgoing_audio(self, chunk: bytes) -> Union[bytes, str]:
        """Serialize raw 16kHz PCM audio chunk for the active wire protocol."""
        if self.wire_protocol == "sarvam_realtime":
            return json.dumps({
                "event": "audio_input",
                "audio": base64.b64encode(chunk).decode("ascii"),
            })
        elif self.wire_protocol == "sarvam_legacy":
            return json.dumps({
                "audio": {
                    "data": base64.b64encode(chunk).decode("ascii"),
                    "sample_rate": self.sample_rate,
                    "encoding": "audio/wav",
                }
            })
        return chunk

    def _is_socket_open(self) -> bool:
        """Verify underlying WebSocket protocol state is actively OPEN."""
        return self._ws is not None and self._ws.state == State.OPEN

    async def _connect_with_retry(self) -> ClientConnection:
        """
        Establish WebSocket connection with exponential backoff retry
        (1s, 2s, 4s delays by default up to max_retries).
        """
        url = self._build_stream_url()
        headers = self._build_headers()
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            if self._closing:
                raise asyncio.CancelledError("Connection cancelled due to stream stop.")

            try:
                logger.info(
                    f"[Sarvam WS] Connecting ({self.wire_protocol}, attempt {attempt + 1}/{self.max_retries + 1}) "
                    f"to {url} for meeting {self.meeting_id}"
                )
                ws = await websockets.connect(
                    url,
                    additional_headers=headers,
                    ping_interval=20.0,
                    ping_timeout=20.0,
                    close_timeout=5.0,
                )
                return ws
            except asyncio.CancelledError:
                raise
            except (OSError, WebSocketException, TimeoutError, Exception) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break

                delay = self.backoff_base_delay * (2 ** attempt)
                logger.warning(
                    f"[Sarvam WS] Connection attempt {attempt + 1} failed ({exc}). "
                    f"Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)

        raise ConnectionError(
            f"[Sarvam WS] Failed to connect after {self.max_retries + 1} attempts "
            f"for meeting {self.meeting_id}: {last_exc}"
        ) from last_exc

    async def start_stream(self) -> None:
        """Establish secure WebSocket session and spawn listener + heartbeat tasks."""
        if self._running and self._is_socket_open():
            return

        self._closing = False
        self._running = True

        try:
            self._ws = await self._connect_with_retry()
        except Exception:
            self._running = False
            self.is_connected = False
            raise

        self.is_connected = True
        self._last_audio_sent_at = time.monotonic()
        self._has_unfinalized_audio = False
        self._final_received_event = asyncio.Event()

        self._listener_task = asyncio.create_task(
            self._listen_events(),
            name=f"sarvam_ws_listener_{self.meeting_id}",
        )
        self._heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(),
            name=f"sarvam_ws_heartbeat_{self.meeting_id}",
        )
        logger.info(f"[Sarvam WS] Live stream started for meeting {self.meeting_id}")

    async def _send_raw_audio_frame(self, chunk: bytes) -> None:
        """Send formatted chunk over open WebSocket."""
        assert self._ws is not None
        if chunk != SILENT_KEEP_ALIVE_FRAME and any(chunk):
            self._has_unfinalized_audio = True
            if self._final_received_event is not None:
                self._final_received_event.clear()
        payload = self._format_outgoing_audio(chunk)
        await self._ws.send(payload)
        self._last_audio_sent_at = time.monotonic()

    async def _flush_pending_buffer(self) -> None:
        """Transmit any queued audio chunks accumulated during a connection drop."""
        async with self._send_lock:
            while self._pending_audio_buffer and self._is_socket_open() and not self._closing:
                chunk = self._pending_audio_buffer[0]
                await self._send_raw_audio_frame(chunk)
                self._pending_audio_buffer.popleft()

    async def _reconnect(self) -> bool:
        """Reconnect WebSocket safely under lock and flush pending audio."""
        if self._closing or not self._running:
            return False

        async with self._reconnect_lock:
            if self._closing or not self._running:
                return False

            if self._is_socket_open():
                self.is_connected = True
                await self._flush_pending_buffer()
                return True

            self.is_connected = False
            if self._ws is not None:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None

            try:
                self._ws = await self._connect_with_retry()
                self.is_connected = True
                self.reconnect_count += 1
                logger.info(
                    f"[Sarvam WS] Reconnected (#{self.reconnect_count}) for meeting {self.meeting_id}; "
                    f"flushing {len(self._pending_audio_buffer)} buffered chunk(s)."
                )
                await self._flush_pending_buffer()
                return True
            except asyncio.CancelledError:
                return False
            except Exception as exc:
                logger.error(f"[Sarvam WS] Reconnection exhausted for meeting {self.meeting_id}: {exc}")
                self.is_connected = False
                self._running = False
                return False

    async def send_audio_chunk(self, chunk: bytes) -> None:
        """
        Stream 16kHz mono PCM chunk over WebSocket.
        Buffers chunks and transparently recovers if the socket drops mid-stream.
        """
        if not self._running and not self.is_connected:
            raise RuntimeError("Sarvam WebSocket is not connected")

        if self._closing:
            raise RuntimeError("Sarvam WebSocket stream is closing")

        if not chunk:
            return

        if not self._is_socket_open():
            self._pending_audio_buffer.append(chunk)
            await self._reconnect()
            return

        sent_ok = False
        sending_current_chunk = False
        async with self._send_lock:
            try:
                while self._pending_audio_buffer and self._is_socket_open():
                    buffered = self._pending_audio_buffer[0]
                    await self._send_raw_audio_frame(buffered)
                    self._pending_audio_buffer.popleft()

                if self._is_socket_open():
                    sending_current_chunk = True
                    await self._send_raw_audio_frame(chunk)
                    sent_ok = True
                else:
                    self._pending_audio_buffer.append(chunk)
            except (ConnectionClosed, WebSocketException, OSError) as exc:
                logger.warning(
                    f"[Sarvam WS] Socket send error ({exc}); buffering chunk for recovery."
                )
                self.is_connected = False
                if sending_current_chunk:
                    self._pending_audio_buffer.appendleft(chunk)
                else:
                    self._pending_audio_buffer.append(chunk)

        if not sent_ok:
            await self._reconnect()

    async def send_keep_alive(self) -> None:
        """Send 10ms dummy silence frame to prevent idle socket timeout during breaks."""
        await self.send_audio_chunk(SILENT_KEEP_ALIVE_FRAME)
        self.keep_alive_count += 1
        logger.debug(
            f"[Sarvam WS] Sent silent keep-alive #{self.keep_alive_count} for meeting {self.meeting_id}"
        )

    async def _heartbeat_loop(self) -> None:
        """Monitor idle duration and dispatch silent keep-alive pulse every 5 seconds."""
        try:
            while self._running and not self._closing:
                elapsed = time.monotonic() - self._last_audio_sent_at
                wait_time = max(0.02, self.keep_alive_interval - elapsed)
                await asyncio.sleep(wait_time)

                if not self._running or self._closing:
                    break

                if time.monotonic() - self._last_audio_sent_at >= self.keep_alive_interval:
                    if self._is_socket_open():
                        try:
                            await self.send_keep_alive()
                        except Exception as exc:
                            logger.warning(f"[Sarvam WS] Keep-alive dispatch failed: {exc}")
        except asyncio.CancelledError:
            logger.debug(f"[Sarvam WS] Heartbeat task cancelled for meeting {self.meeting_id}")

    async def _listen_events(self) -> None:
        """Continuously read server transcription messages and push StreamParseResults."""
        try:
            while self._running and not self._closing:
                if not self._is_socket_open():
                    if not await self._reconnect():
                        break
                    continue

                try:
                    raw_message = await self._ws.recv()  # type: ignore[union-attr]
                    await self._handle_incoming_message(raw_message)
                except ConnectionClosed as exc:
                    if self._closing or not self._running:
                        break
                    close_code = exc.rcvd.code if exc.rcvd else None
                    logger.warning(
                        f"[Sarvam WS] Connection closed unexpectedly (code={close_code}) "
                        f"for meeting {self.meeting_id}. Reconnecting..."
                    )
                    self.is_connected = False
                    if not await self._reconnect():
                        break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        f"[Sarvam WS] Listener error for meeting {self.meeting_id}: {exc}",
                        exc_info=True,
                    )
                    await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            logger.debug(f"[Sarvam WS] Listener task cancelled for meeting {self.meeting_id}")

    async def _handle_incoming_message(self, raw_message: str | bytes) -> None:
        """Parse incoming JSON event payload from Sarvam stream into StreamParseResult queue."""
        result = self.parser.parse_message(raw_message)
        if result.is_final:
            self._has_unfinalized_audio = False
            if self._final_received_event is not None:
                self._final_received_event.set()
        if result.words or result.text_preview:
            await self._result_queue.put(result)

    async def receive_stream_results(self) -> AsyncGenerator[StreamParseResult, None]:
        """Yield structured StreamParseResult objects preserving `is_final` and `text_preview`."""
        while self._running or not self._result_queue.empty():
            try:
                result = await asyncio.wait_for(self._result_queue.get(), timeout=0.1)
                yield result
            except asyncio.TimeoutError:
                continue

    async def receive_events(self) -> AsyncGenerator[WordTimestamp, None]:
        """Asynchronously yield transcribed WordTimestamp events as they arrive."""
        async for result in self.receive_stream_results():
            for word_obj in result.words:
                yield word_obj

    async def stop_stream(self) -> None:
        """Flush pending audio, flush Sarvam server utterance, close WebSocket (code 1000), and cancel tasks."""
        if self._closing and not self._running:
            return

        # Stop heartbeat early without killing _listen_events before flush responses arrive
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            await asyncio.gather(self._heartbeat_task, return_exceptions=True)
            self._heartbeat_task = None

        # Flush any buffered outgoing audio while socket is still open
        if self._is_socket_open() and self._pending_audio_buffer:
            try:
                async with self._send_lock:
                    while self._pending_audio_buffer and self._is_socket_open():
                        await self._send_raw_audio_frame(self._pending_audio_buffer.popleft())
            except Exception as exc:
                logger.debug(f"[Sarvam WS] Flush during stop encountered error: {exc}")

        # Trigger trailing VAD silence + explicit server flush while _listen_events is still active
        if self._is_socket_open() and self.wire_protocol in ("sarvam_realtime", "sarvam_legacy"):
            try:
                async with self._send_lock:
                    if self.wire_protocol == "sarvam_realtime" and self._has_unfinalized_audio and self._is_socket_open():
                        silence_100ms = b"\x00" * 3200
                        for _ in range(12):  # 1.2s exceeds Sarvam's 1000ms VAD silence_duration_ms
                            if not self._is_socket_open():
                                break
                            await self._send_raw_audio_frame(silence_100ms)
                    flush_msg = {"event": "flush"} if self.wire_protocol == "sarvam_realtime" else {"type": "flush"}
                    if self._is_socket_open():
                        await self._ws.send(json.dumps(flush_msg))  # type: ignore[union-attr]

                if self._final_received_event is not None and self._has_unfinalized_audio:
                    try:
                        await asyncio.wait_for(self._final_received_event.wait(), timeout=1.5)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0.25)
            except Exception:
                pass

        self._closing = True
        self._running = False
        self.is_connected = False

        # Close WebSocket gracefully with normal closure code 1000
        if self._ws is not None:
            try:
                await self._ws.close(code=1000, reason="Stream stopped by client")
            except Exception as exc:
                logger.debug(f"[Sarvam WS] Error closing WebSocket cleanly: {exc}")
            self._ws = None

        if self._listener_task is not None and not self._listener_task.done():
            self._listener_task.cancel()
            await asyncio.gather(self._listener_task, return_exceptions=True)
        self._listener_task = None
        logger.info(f"[Sarvam WS] WebSocket stream closed for meeting {self.meeting_id}")
