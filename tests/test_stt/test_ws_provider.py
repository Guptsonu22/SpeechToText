import asyncio
import base64
import json
from typing import List, Tuple
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

import pytest
import websockets
from websockets.asyncio.server import ServerConnection

from boardmeet_stt.stt.factory import get_stt_provider
from boardmeet_stt.stt.ws_provider import (
    SILENT_KEEP_ALIVE_FRAME,
    SarvamGenericWSProvider,
)


@pytest.mark.asyncio
async def test_ws_connection_headers_and_query_params():
    """Verify Sarvam WS client connects with Bearer token and exact Saaras v3 query params."""
    captured_path = None
    captured_headers = None
    captured_close_code = None

    async def handler(ws: ServerConnection):
        nonlocal captured_path, captured_headers, captured_close_code
        captured_path = ws.request.path
        captured_headers = dict(ws.request.headers)
        try:
            async for _ in ws:
                pass
        finally:
            captured_close_code = ws.close_code

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        provider = get_stt_provider(
            "mtg_ws_01",
            "sarvam_ws",
            endpoint_url=f"ws://127.0.0.1:{port}/streaming/transcribe",
            api_key="test-sarvam-key-123",
        )
        assert isinstance(provider, SarvamGenericWSProvider)

        await provider.start_stream()
        assert provider.is_connected is True

        await provider.stop_stream()
        assert provider.is_connected is False

    # Allow server handler cleanup to capture close code
    await asyncio.sleep(0.05)

    assert captured_path is not None
    parsed = urlparse(captured_path)
    qs = parse_qs(parsed.query)

    assert qs["model"] == ["saaras:v3"]
    assert qs["language_code"] == ["hi-IN"]
    assert qs["with_timestamps"] == ["true"]
    assert qs["encoding"] == ["pcm_s16le"]
    assert qs["sample_rate"] == ["16000"]

    # Header keys may be lowercased depending on HTTP parser
    lower_headers = {k.lower(): v for k, v in (captured_headers or {}).items()}
    assert lower_headers.get("authorization") == "Bearer test-sarvam-key-123"
    assert captured_close_code == 1000


@pytest.mark.asyncio
async def test_ws_audio_chunk_transmission_and_transcript_receive():
    """Verify PCM binary audio frames are transmitted and WordTimestamps are received."""
    received_audio: List[bytes] = []

    async def handler(ws: ServerConnection):
        async for message in ws:
            if isinstance(message, bytes):
                received_audio.append(message)
                # Respond with mock Sarvam Saaras v3 word timestamps on first speech chunk
                if len(received_audio) == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "transcript",
                                "is_final": True,
                                "words": [
                                    {"word": "Namaskar", "start": 0.12, "end": 0.64, "confidence": 0.98},
                                    {"word": "EBITDA", "start": 0.70, "end": 1.25, "confidence": 0.96},
                                ],
                            }
                        )
                    )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        provider = SarvamGenericWSProvider(
            meeting_id="mtg_ws_audio",
            endpoint_url=f"ws://127.0.0.1:{port}",
            api_key="key",
            keep_alive_interval=10.0,
        )
        await provider.start_stream()

        chunk1 = b"\x01\x02" * 480  # 30ms PCM
        chunk2 = b"\x03\x04" * 480
        await provider.send_audio_chunk(chunk1)
        await provider.send_audio_chunk(chunk2)

        emitted_words = []
        async for word_obj in provider.receive_events():
            emitted_words.append(word_obj)
            if len(emitted_words) == 2:
                break

        await provider.stop_stream()

    assert received_audio == [chunk1, chunk2]
    assert [w.word for w in emitted_words] == ["Namaskar", "EBITDA"]
    assert emitted_words[0].start == 0.12
    assert emitted_words[0].end == 0.64
    assert emitted_words[1].confidence == 0.96


@pytest.mark.asyncio
async def test_ws_keep_alive_heartbeat_dispatch():
    """Verify silent keep-alive frames (320 zero bytes) fire periodically during silence."""
    received_frames: List[bytes] = []

    async def handler(ws: ServerConnection):
        async for message in ws:
            if isinstance(message, bytes):
                received_frames.append(message)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        # Configure fast 0.1s keep-alive interval for rapid test execution
        provider = SarvamGenericWSProvider(
            meeting_id="mtg_ws_keepalive",
            endpoint_url=f"ws://127.0.0.1:{port}",
            keep_alive_interval=0.1,
        )
        await provider.start_stream()

        # Simulate tea-break silence for ~0.45s without sending speech chunks
        await asyncio.sleep(0.45)
        await provider.stop_stream()

    assert provider.keep_alive_count >= 2
    assert len(received_frames) >= 2
    assert all(frame == SILENT_KEEP_ALIVE_FRAME for frame in received_frames)
    assert len(SILENT_KEEP_ALIVE_FRAME) == 320


@pytest.mark.asyncio
async def test_ws_reconnect_preserves_buffered_audio():
    """Verify automatic reconnect on transient drop without losing buffered audio chunks."""
    connections_seen = 0
    received_per_conn: List[Tuple[int, bytes]] = []
    first_chunk_received = asyncio.Event()

    async def handler(ws: ServerConnection):
        nonlocal connections_seen
        connections_seen += 1
        conn_id = connections_seen
        async for message in ws:
            if isinstance(message, bytes):
                received_per_conn.append((conn_id, message))
                if conn_id == 1:
                    first_chunk_received.set()
                    # Abruptly terminate socket to simulate mid-stream network failure
                    await ws.close(code=1011, reason="Simulated transient drop")
                    break

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        provider = SarvamGenericWSProvider(
            meeting_id="mtg_ws_reconnect",
            endpoint_url=f"ws://127.0.0.1:{port}",
            keep_alive_interval=10.0,
            max_retries=3,
            backoff_base_delay=0.05,
        )
        await provider.start_stream()

        chunk1 = b"\x10\x11" * 160
        chunk2 = b"\x20\x21" * 160
        chunk3 = b"\x30\x31" * 160

        await provider.send_audio_chunk(chunk1)
        await asyncio.wait_for(first_chunk_received.wait(), timeout=2.0)
        # Allow close frame to hit client before sending next chunks
        await asyncio.sleep(0.05)

        # Send remaining chunks across/after drop recovery
        await provider.send_audio_chunk(chunk2)
        await provider.send_audio_chunk(chunk3)
        await asyncio.sleep(0.1)

        await provider.stop_stream()

    assert connections_seen >= 2
    assert provider.reconnect_count >= 1
    received_bytes_in_order = [payload for _, payload in received_per_conn]
    assert chunk1 in received_bytes_in_order
    assert chunk2 in received_bytes_in_order
    assert chunk3 in received_bytes_in_order
    assert received_bytes_in_order.index(chunk2) < received_bytes_in_order.index(chunk3)


@pytest.mark.asyncio
async def test_ws_exponential_backoff_retry_exhaustion():
    """Verify exponential backoff (1x, 2x, 4x) over max 3 retries before failing."""
    # Bind and close socket immediately to obtain an unused ephemeral port
    async with websockets.serve(lambda ws: None, "127.0.0.1", 0) as temp_server:
        unused_port = temp_server.sockets[0].getsockname()[1]

    sleep_delays: List[float] = []
    real_sleep = asyncio.sleep

    async def spy_sleep(delay: float, *args, **kwargs):
        sleep_delays.append(delay)
        await real_sleep(0.01)

    provider = SarvamGenericWSProvider(
        meeting_id="mtg_ws_backoff",
        endpoint_url=f"ws://127.0.0.1:{unused_port}",
        max_retries=3,
        backoff_base_delay=1.0,
    )

    with patch("boardmeet_stt.stt.ws_provider.asyncio.sleep", side_effect=spy_sleep):
        with pytest.raises(ConnectionError, match="Failed to connect after 4 attempts"):
            await provider.start_stream()

    assert sleep_delays == [1.0, 2.0, 4.0]
    assert provider.is_connected is False


@pytest.mark.asyncio
async def test_ws_send_before_start_raises_and_malformed_json_ignored():
    """Verify strict guard before start_stream and resilience against malformed server JSON."""
    provider = SarvamGenericWSProvider(meeting_id="mtg_ws_guard", endpoint_url="ws://127.0.0.1:9999")
    with pytest.raises(RuntimeError, match="not connected"):
        await provider.send_audio_chunk(b"\x00" * 320)

    async def handler(ws: ServerConnection):
        await ws.send("NOT_VALID_JSON{{{")
        await ws.send(json.dumps({"type": "ack"}))
        await ws.send(json.dumps({"word": "CRAR", "start": 2.0, "end": 2.4, "confidence": 0.99}))
        async for _ in ws:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        live_provider = SarvamGenericWSProvider(
            meeting_id="mtg_ws_malformed",
            endpoint_url=f"ws://127.0.0.1:{port}",
            keep_alive_interval=10.0,
        )
        await live_provider.start_stream()

        events = []
        async for w in live_provider.receive_events():
            events.append(w)
            if len(events) == 1:
                break

        await live_provider.stop_stream()

    assert len(events) == 1
    assert events[0].word == "CRAR"


def test_factory_passes_settings_for_sarvam_ws(monkeypatch):
    """Verify get_stt_provider wires settings.SARVAM_ENDPOINT_URL and SARVAM_API_KEY."""
    monkeypatch.setattr("boardmeet_stt.stt.factory.settings.SARVAM_ENDPOINT_URL", "wss://custom.sarvam.example/ws")
    monkeypatch.setattr("boardmeet_stt.stt.factory.settings.SARVAM_API_KEY", "env-secret-token")

    provider = get_stt_provider("mtg_factory_01", "sarvam_ws")
    assert isinstance(provider, SarvamGenericWSProvider)
    assert provider.api_key == "env-secret-token"
    assert provider.endpoint_url.startswith("wss://custom.sarvam.example/ws?")
    assert "model=saaras%3Av3" in provider.endpoint_url


@pytest.mark.asyncio
async def test_ws_sarvam_realtime_wire_protocol_and_stream_results():
    """Verify Sarvam Realtime wire protocol sends Api-Subscription-Key, base64 audio_input, flush, and yields partial+final StreamParseResults."""
    captured_headers = None
    captured_qs = None
    received_json_messages: List[dict] = []

    async def handler(ws: ServerConnection):
        nonlocal captured_headers, captured_qs
        captured_headers = {k.lower(): v for k, v in ws.request.headers.items()}
        captured_qs = parse_qs(urlparse(ws.request.path).query)
        await ws.send(json.dumps({"event": "session.begin", "request_id": "req_1"}))
        async for msg in ws:
            parsed = json.loads(msg)
            received_json_messages.append(parsed)
            if parsed.get("event") == "audio_input":
                await ws.send(json.dumps({"event": "transcript.partial", "utterance_idx": 0, "text": "Namaskar"}))
            elif parsed.get("event") == "flush":
                await ws.send(json.dumps({
                    "event": "transcript.final",
                    "utterance_idx": 0,
                    "text": "Namaskar directors।",
                    "start_s": 0.0,
                    "end_s": 1.2,
                }))

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        provider = SarvamGenericWSProvider(
            meeting_id="mtg_rt_proto",
            endpoint_url=f"ws://127.0.0.1:{port}/speech-to-text-realtime/ws",
            api_key="sarvam-live-key",
            wire_protocol="sarvam_realtime",
            keep_alive_interval=10.0,
        )
        await provider.start_stream()

        chunk = b"\x05\x06" * 160
        await provider.send_audio_chunk(chunk)
        await asyncio.sleep(0.1)
        await provider.stop_stream()

        results = []
        async for res in provider.receive_stream_results():
            results.append(res)

    assert captured_headers.get("api-subscription-key") == "sarvam-live-key"
    assert captured_qs["model"] == ["saaras:v4"]
    assert captured_qs["mode"] == ["codemix"]
    assert captured_qs["return_timestamps"] == ["true"]

    audio_msgs = [m for m in received_json_messages if m.get("event") == "audio_input"]
    flush_msgs = [m for m in received_json_messages if m.get("event") == "flush"]
    assert len(audio_msgs) >= 1
    assert base64.b64decode(audio_msgs[0]["audio"]) == chunk
    assert len(flush_msgs) == 1

    partials = [r for r in results if not r.is_final]
    finals = [r for r in results if r.is_final]
    assert len(partials) >= 1 and partials[0].text_preview == "Namaskar"
    assert len(finals) == 1
    assert [w.word for w in finals[0].words] == ["Namaskar", "directors"]


def test_ws_provider_ssrf_and_prod_wss_enforcement(monkeypatch):
    """Verify non-WS schemes are rejected and ws:// is forbidden when APP_ENV=production."""
    with pytest.raises(ValueError, match="expected ws:// or wss://"):
        SarvamGenericWSProvider(meeting_id="m1", endpoint_url="http://169.254.169.254/latest")

    monkeypatch.setattr("boardmeet_stt.stt.ws_provider.settings.APP_ENV", "production")
    with pytest.raises(ValueError, match="forbidden in production"):
        SarvamGenericWSProvider(meeting_id="m2", endpoint_url="ws://127.0.0.1:8000/ws")

    ok = SarvamGenericWSProvider(meeting_id="m3", endpoint_url="wss://api.sarvam.ai/speech-to-text-realtime/ws")
    assert ok.base_url.startswith("wss://")
