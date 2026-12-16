import numpy as np
from fastapi.testclient import TestClient
from boardmeet_stt.api.main import app

client = TestClient(app)


def test_test_mic_html_endpoint():
    """Verify GET /test-mic serves the full Phase 1 & 2 HTML test bench page."""
    response = client.get("/test-mic")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "BoardMeet 360" in response.text
    assert "Live Test Bench" in response.text
    for elem_id in (
        "providerSelect",
        "languageSelect",
        "vadModeSelect",
        "hpfToggle",
        "webrtcVadToggle",
        "muteBtn",
        "wavFileInput",
        "dspSelfTestBtn",
        "flushDbBtn",
        "inspectDbBtn",
        "pingWsBtn",
    ):
        assert elem_id in response.text


def test_dsp_diagnostics_self_test_endpoint():
    """Verify POST /api/test-bench/dsp-check verifies 48kHz stereo normalization and 100Hz HPF."""
    response = client.post("/api/test-bench/dsp-check")
    assert response.status_code == 200
    data = response.json()
    assert data["normalizer_passed"] is True
    assert data["noise_filter_passed"] is True
    assert data["input_bytes"] == 96000
    assert data["normalized_bytes"] == 16000
    assert data["hum_60hz_attenuation_db"] >= 15.0
    assert abs(data["speech_440hz_delta_db"]) <= 2.0


def test_audio_recording_404_and_path_traversal_guard():
    """Verify missing WAV returns 404 and path-traversal/non-WAV requests return 400."""
    response = client.get("/audio/recording/non_existent_meeting.wav")
    assert response.status_code == 404

    bad_ext = client.get("/audio/recording/secrets.env")
    assert bad_ext.status_code == 400

    traversal = client.get("/audio/recording/..%2F..%2F.env")
    assert traversal.status_code in (400, 404)


def test_websocket_meeting_stream():
    """Verify real-time WebSocket audio streaming, metrics emission, and stop command."""
    meeting_id = "test_bench_ws_01"

    with client.websocket_connect(f"/ws/meeting/{meeting_id}?tea_break=2.0&provider=mock") as ws:
        # 1. Send 100ms dummy PCM audio chunk
        dummy_chunk = b"\x00" * 3200
        ws.send_bytes(dummy_chunk)

        # 2. Receive live audio metrics (allowing interleaved mock live_transcript messages)
        metrics_msg = None
        for _ in range(10):
            data = ws.receive_json()
            if data.get("type") == "audio_metrics":
                metrics_msg = data
                break

        assert metrics_msg is not None
        assert "is_speech" in metrics_msg
        assert "in_tea_break" in metrics_msg
        assert "continuous_silence_s" in metrics_msg
        assert "total_silence_s" in metrics_msg

        # 3. Send stop command
        ws.send_text('{"type": "stop"}')
        stop_data = None
        for _ in range(20):
            msg = ws.receive_json()
            if msg.get("type") == "meeting_stopped":
                stop_data = msg
                break

        assert stop_data is not None
        assert "metrics" in stop_data
        assert stop_data["metrics"]["duration_s"] > 0


def test_websocket_full_bench_controls_telemetry_and_stereo_norm():
    """
    Verify WS endpoint supports native sample_rate/channels normalization,
    live HPF toggle (set_config), ping RTT echo, flush_db, and get_telemetry.
    """
    meeting_id = "test_bench_full_controls"
    # Build 100ms of 48kHz stereo PCM silence (4800 * 2 ch * 2 bytes = 19200 bytes)
    stereo_chunk = np.zeros(4800 * 2, dtype=np.int16).tobytes()

    with client.websocket_connect(
        f"/ws/meeting/{meeting_id}?provider=mock&hpf_enabled=false&vad_mode=3&use_webrtc_vad=false&sample_rate=48000&channels=2&language=mr-IN"
    ) as ws:
        ws.send_bytes(stereo_chunk)

        ws.send_text('{"type": "ping", "ts": 987654}')
        pong_msg = None
        for _ in range(15):
            msg = ws.receive_json()
            if msg.get("type") == "pong":
                pong_msg = msg
                break
        assert pong_msg is not None and pong_msg["ts"] == 987654

        ws.send_text('{"type": "set_config", "hpf_enabled": true, "energy_threshold": 350}')
        telem_msg = None
        for _ in range(15):
            msg = ws.receive_json()
            if msg.get("type") == "pipeline_telemetry":
                telem_msg = msg["telemetry"]
                break
        assert telem_msg is not None
        assert telem_msg["audio"]["hpf_enabled"] is True
        assert telem_msg["audio"]["energy_threshold"] == 350.0
        assert telem_msg["audio"]["input_sample_rate"] == 48000
        assert telem_msg["audio"]["input_channels"] == 2
        assert telem_msg["audio"]["vad_mode"] == 3
        assert telem_msg["stt"]["language"] == "mr-IN"
        assert "circuit_state" in telem_msg["persistence"]

        ws.send_text('{"type": "flush_db"}')
        ws.send_text('{"type": "stop"}')
        stop_data = None
        for _ in range(25):
            msg = ws.receive_json()
            if msg.get("type") == "meeting_stopped":
                stop_data = msg
                break
        assert stop_data is not None
        assert stop_data["metrics"]["duration_s"] > 0
        assert "telemetry" in stop_data["metrics"]


def test_mic_html_native_pcm_and_hardware_dsp_controls():
    """Verify UI streams native AudioContext PCM to backend polyphase resampler and exposes AEC/NS/AGC toggles."""
    response = client.get("/test-mic")
    assert response.status_code == 200
    html = response.text

    for toggle_id in (
        'id="echoCancellationToggle" type="checkbox" checked',
        'id="noiseSuppressionToggle" type="checkbox" checked',
        'id="autoGainControlToggle" type="checkbox" checked',
    ):
        assert toggle_id in html

    assert "buildWsUrl(audioContext.sampleRate, 1)" in html
    assert "getMicAudioConstraints()" in html
    assert "float32ToInt16(inputFloat32)" in html
    assert "const pcm16Bytes = resampleAndConvertToInt16(" not in html

    # Verify Phase 3.2 direct-mic 8s enrollment, blend toggle, verify feedback, and Speakers Mode hints
    for ui_hook in (
        "Record Voice Sample (8s)",
        "recordAndEnrollDirectorSample",
        "enrollCaptureMonitor",
        "blendExistingToggle",
        "Read aloud normally in Hindi/English",
        "Custom Min/Max",
        "minSpeakersInput",
        "maxSpeakersInput",
        "diarizeMissingVoiceBanner",
        "avgConf",
    ):
        assert ui_hook in html


def test_websocket_48khz_mono_raw_forwarding_polyphase_pipeline():
    """Verify WS endpoint accepts native 48kHz mono PCM frames and resamples cleanly to 16kHz WAV."""
    meeting_id = "test_raw_48k_polyphase"
    t = np.linspace(0, 0.2, int(48000 * 0.2), endpoint=False)
    pcm_48k_mono = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16).tobytes()

    with client.websocket_connect(
        f"/ws/meeting/{meeting_id}?provider=mock&sample_rate=48000&channels=1&hpf_enabled=false&use_webrtc_vad=false"
    ) as ws:
        ws.send_bytes(pcm_48k_mono)
        ws.send_text('{"type": "get_telemetry"}')

        telem_msg = None
        for _ in range(15):
            msg = ws.receive_json()
            if msg.get("type") == "pipeline_telemetry":
                telem_msg = msg["telemetry"]
                break

        assert telem_msg is not None
        assert telem_msg["audio"]["input_sample_rate"] == 48000
        assert telem_msg["audio"]["input_channels"] == 1

        ws.send_text('{"type": "stop"}')
        stop_data = None
        for _ in range(25):
            msg = ws.receive_json()
            if msg.get("type") == "meeting_stopped":
                stop_data = msg
                break

        assert stop_data is not None
        assert stop_data["metrics"]["frames"] == 3200
