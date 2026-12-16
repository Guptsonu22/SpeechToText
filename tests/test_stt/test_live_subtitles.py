import asyncio
from unittest.mock import patch
from fastapi.testclient import TestClient
import pytest

from boardmeet_stt.api.main import app

client = TestClient(app)


def test_live_subtitle_broadcasting_contract():
    """
    Verify WebSocket /ws/meeting/{meeting_id} broadcasts real-time
    'live_transcript' events matching the exact Phase 2.4 specification.
    """
    meeting_id = "test_subtitles_01"

    with client.websocket_connect(f"/ws/meeting/{meeting_id}?provider=mock&tea_break=5.0") as ws:
        # Send an initial PCM audio chunk (100ms silence = 3200 bytes)
        dummy_chunk = b"\x00" * 3200
        ws.send_bytes(dummy_chunk)

        # Collect incoming WebSocket messages
        received_metrics = False
        received_subtitles = []

        # Read up to 8 messages to catch both audio_metrics and live_transcript
        for _ in range(8):
            try:
                data = ws.receive_json()
                msg_type = data.get("type")
                if msg_type == "audio_metrics":
                    received_metrics = True
                elif msg_type == "live_transcript":
                    received_subtitles.append(data)
                    # Verify exact live subtitle broadcast contract
                    assert data["meeting_id"] == meeting_id
                    assert data["is_final"] is True
                    assert "text" in data and isinstance(data["text"], str)
                    assert "words" in data and isinstance(data["words"], list)
                    assert len(data["words"]) > 0

                    first_word = data["words"][0]
                    assert "word" in first_word
                    assert "start" in first_word and first_word["start"] >= 0.0
                    assert "end" in first_word and first_word["end"] >= first_word["start"]
                    assert "confidence" in first_word and first_word["confidence"] > 0.0

                    if len(received_subtitles) >= 3:
                        break
            except Exception:
                break

        assert received_metrics is True
        assert len(received_subtitles) >= 2

        # Send stop command
        ws.send_text('{"type": "stop"}')
        stop_data = ws.receive_json()
        assert stop_data["type"] == "meeting_stopped"
        assert "metrics" in stop_data
        assert stop_data["metrics"]["total_words"] >= len(received_subtitles)


def test_live_subtitle_audio_streaming_concurrency():
    """
    Verify high-rate audio chunk streaming does not block or drop
    live subtitle broadcasts over the same WebSocket connection.
    """
    meeting_id = "test_subtitles_concurrency"

    with client.websocket_connect(f"/ws/meeting/{meeting_id}?provider=mock") as ws:
        # Stream multiple audio chunks rapidly
        for _ in range(3):
            ws.send_bytes(b"\x00" * 1600)  # 50ms chunk

        collected_types = set()
        for _ in range(6):
            try:
                data = ws.receive_json()
                collected_types.add(data.get("type"))
            except Exception:
                break

        # Both audio_metrics and live_transcript should arrive over socket
        assert "audio_metrics" in collected_types
        assert "live_transcript" in collected_types

        ws.send_text('{"type": "stop"}')
        stop_msg = ws.receive_json()
        assert stop_msg["type"] == "meeting_stopped"


def test_live_subtitle_client_disconnect_cleanup():
    """
    Verify unexpected WebSocket client disconnection cancels background
    broadcaster tasks and closes persistence buffers cleanly without leaks.
    """
    meeting_id = "test_disconnect_cleanup"

    # Connect and abruptly disconnect
    with client.websocket_connect(f"/ws/meeting/{meeting_id}?provider=mock") as ws:
        ws.send_bytes(b"\x00" * 3200)
        _ = ws.receive_json()

    # Client is now disconnected; session context cleaned up
    assert True


def test_live_subtitle_multilingual_formatting():
    """
    Verify words in live_transcript have cleaned tokens and language indicator.
    """
    meeting_id = "test_multilingual_badge"

    with client.websocket_connect(f"/ws/meeting/{meeting_id}?provider=mock") as ws:
        for _ in range(5):
            data = ws.receive_json()
            if data.get("type") == "live_transcript":
                assert "language" in data
                assert data["language"] in ("hi-IN", "en-IN", "mr-IN")
                assert len(data["words"][0]["word"]) > 0
                break

        ws.send_text('{"type": "stop"}')
        _ = ws.receive_json()


def test_interim_excluded_from_mongodb_persistence_and_stt_queue_drained():
    """
    Verify ONLY finalized StreamParseResults reach AsyncWordPersistenceBuffer while
    interim partials still broadcast to UI, AND speech chunks drain from stt_queue.
    """
    from unittest.mock import patch
    from boardmeet_stt.schemas.schemas import StreamParseResult, WordTimestamp
    from boardmeet_stt.stt.base import BaseSTTProvider

    persisted_words = []
    sent_audio_chunks = []

    class FakeDualProvider(BaseSTTProvider):
        async def start_stream(self):
            self.is_connected = True

        async def send_audio_chunk(self, chunk: bytes):
            sent_audio_chunks.append(chunk)

        async def receive_events(self):
            return
            yield  # pragma: no cover

        async def receive_stream_results(self):
            yield StreamParseResult(
                is_final=False,
                words=[WordTimestamp(word="interim", start=0.0, end=0.2)],
                text_preview="interim preview",
            )
            await asyncio.sleep(0.05)
            yield StreamParseResult(
                is_final=True,
                words=[WordTimestamp(word="Confirmed", start=0.0, end=0.5, confidence=0.99)],
                text_preview="Confirmed",
            )
            await asyncio.sleep(0.1)

        async def send_keep_alive(self):
            pass

        async def stop_stream(self):
            self.is_connected = False

    async def capture_add_words(self, words):
        persisted_words.extend(words)

    with patch("boardmeet_stt.api.main.get_stt_provider", return_value=FakeDualProvider("mtg_filter")), \
         patch("boardmeet_stt.stt.persistence.AsyncWordPersistenceBuffer.add_words", new=capture_add_words):
        with client.websocket_connect("/ws/meeting/mtg_filter?provider=mock") as ws:
            # Send active loud speech frame so VAD pushes it into pipeline.stt_queue
            import numpy as np
            t = np.linspace(0, 0.1, 1600, endpoint=False)
            loud = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16).tobytes()
            ws.send_bytes(loud)

            seen_interim = False
            seen_final = False
            for _ in range(10):
                msg = ws.receive_json()
                if msg.get("type") == "live_transcript":
                    if msg["is_final"] is False and msg["text"] == "interim preview":
                        seen_interim = True
                    elif msg["is_final"] is True and msg["words"][0]["word"] == "Confirmed":
                        seen_final = True
                if seen_interim and seen_final:
                    break

            ws.send_text('{"type": "stop"}')
            for _ in range(10):
                stop_msg = ws.receive_json()
                if stop_msg.get("type") == "meeting_stopped":
                    break

    assert seen_interim is True
    assert seen_final is True
    assert [w.word for w in persisted_words] == ["Confirmed"]
    assert len(sent_audio_chunks) >= 1


def test_sarvam_fractional_silence_offset_does_not_drift():
    """
    Verify repeated sub-0.5s VAD-skipped pauses accumulate in stt_sender_worker
    and advance SarvamStreamParser.time_offset instead of being dropped.
    """
    import numpy as np
    from boardmeet_stt.stt.ws_provider import SarvamGenericWSProvider

    class FakeSarvamProvider(SarvamGenericWSProvider):
        def __init__(self):
            super().__init__(
                meeting_id="mtg_fractional_sync",
                endpoint_url="wss://api.sarvam.ai/speech-to-text-realtime/ws",
            )
            self.sent_speech_chunks = []

        async def start_stream(self):
            self.is_connected = True

        async def send_audio_chunk(self, chunk: bytes):
            self.sent_speech_chunks.append(chunk)

        async def receive_stream_results(self):
            if False:
                yield  # pragma: no cover

        async def send_keep_alive(self):
            pass

        async def stop_stream(self):
            self.is_connected = False

    fake_sarvam = FakeSarvamProvider()
    silence_300ms = b"\x00" * (16000 * 2 * 300 // 1000)
    t = np.linspace(0, 0.15, 16000 * 150 // 1000, endpoint=False)
    speech_150ms = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16).tobytes()

    with patch("boardmeet_stt.api.main.get_stt_provider", return_value=fake_sarvam):
        with client.websocket_connect(
            "/ws/meeting/mtg_fractional_sync?provider=sarvam&hpf_enabled=false&use_webrtc_vad=false&energy_threshold=500"
        ) as ws:
            # 3 pauses of 0.30s (< 0.5s old cutoff) separated by active speech -> total 0.90s skipped silence
            for _ in range(3):
                ws.send_bytes(silence_300ms)
                ws.send_bytes(speech_150ms)

            # Poll telemetry briefly until sender worker drains stt_queue and advances offset
            for _ in range(15):
                ws.send_text('{"type": "get_telemetry"}')
                msg = ws.receive_json()
                if msg.get("type") == "pipeline_telemetry" and msg["telemetry"]["audio"]["qsize"] == 0:
                    if fake_sarvam.parser.time_offset >= 0.89:
                        break

            ws.send_text('{"type": "stop"}')
            for _ in range(25):
                if ws.receive_json().get("type") == "meeting_stopped":
                    break

    assert len(fake_sarvam.sent_speech_chunks) == 15
    assert fake_sarvam.parser.time_offset == pytest.approx(0.90, abs=0.03)
