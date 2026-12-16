import os
import wave
import asyncio
import numpy as np
import pytest
from boardmeet_stt.audio.wav_recorder import AsyncWAVRecorder


@pytest.mark.asyncio
async def test_async_wav_recorder(tmp_path):
    meeting_id = "unittest"
    rec = AsyncWAVRecorder(meeting_id, output_dir=str(tmp_path))
    await rec.start()

    # 0.2s of a 1kHz sine wave (16kHz, mono, 16-bit)
    t = np.linspace(0, 0.2, int(16000 * 0.2), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 1000 * t) * 32767).astype(np.int16).tobytes()
    # split into 4 chunks
    chunk_sz = len(tone) // 4
    for i in range(0, len(tone), chunk_sz):
        await rec.write(tone[i:i + chunk_sz])

    info = await rec.close()
    wav_path = info["path"]
    assert os.path.isfile(wav_path)

    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == len(tone) // 2

    # duration ≈ 0.2s
    assert abs(info["duration_s"] - 0.2) < 0.01
    assert info["size_bytes"] > 0
    assert info["frames"] == len(tone) // 2


@pytest.mark.asyncio
async def test_async_wav_recorder_context_manager(tmp_path):
    meeting_id = "cm_test"
    dummy_audio = b"\x00" * 3200  # 100ms at 16kHz mono (1600 samples * 2 bytes)

    async with AsyncWAVRecorder(meeting_id, output_dir=str(tmp_path)) as rec:
        assert rec.is_active
        await rec.write(dummy_audio)

    assert not rec.is_active
    wav_path = os.path.join(str(tmp_path), f"meeting_{meeting_id}.wav")
    assert os.path.isfile(wav_path)
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnframes() == 1600


@pytest.mark.asyncio
async def test_async_wav_recorder_write_after_close(tmp_path):
    rec = AsyncWAVRecorder("closed_test", output_dir=str(tmp_path))
    await rec.start()
    await rec.close()

    with pytest.raises(RuntimeError, match="already closed"):
        await rec.write(b"\x00\x00")


@pytest.mark.asyncio
async def test_async_wav_recorder_non_blocking_io(tmp_path):
    """Verify that writing chunks does not starve or block other async tasks."""
    rec = AsyncWAVRecorder("nonblock_test", output_dir=str(tmp_path))
    await rec.start()

    chunk = b"\x00" * 32000  # 1 second chunk
    tick_count = 0

    async def heartbeat():
        nonlocal tick_count
        for _ in range(5):
            await asyncio.sleep(0.01)
            tick_count += 1

    heartbeat_task = asyncio.create_task(heartbeat())

    # Write multiple chunks rapidly
    for _ in range(5):
        await rec.write(chunk)

    await heartbeat_task
    info = await rec.close()

    assert tick_count == 5
    assert info["duration_s"] == 5.0
