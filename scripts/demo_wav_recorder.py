import asyncio
import os
import sys
import wave
from pathlib import Path
import numpy as np

# Ensure src/ is in Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from boardmeet_stt.audio.wav_recorder import AsyncWAVRecorder

OUTPUT_DIR = str(ROOT_DIR / "storage" / "temp_audio")


def generate_sound_chunk(duration_sec: float, freq: float = 440.0, sample_rate: int = 16000) -> bytes:
    """Generates a pleasant harmonic tone chunk to simulate audio."""
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    # 440Hz harmonic chord (A4 + A5)
    samples = (
        0.4 * np.sin(2 * np.pi * freq * t) +
        0.2 * np.sin(2 * np.pi * freq * 2 * t)
    ) * 32767
    return samples.astype(np.int16).tobytes()


async def run_live_recording_demo():
    print("=" * 65)
    print("      ASYNC WAV RECORDER - LIVE STREAMING DEMO")
    print("=" * 65)

    meeting_id = "demo_001"
    recorder = AsyncWAVRecorder(meeting_id=meeting_id, output_dir=OUTPUT_DIR)

    print(f"\n[1] Initializing recorder for meeting ID: '{meeting_id}'...")
    await recorder.start()
    print(f"    Target WAV file: {recorder.file_path}")
    print(f"    Recorder active: {recorder.is_active}")

    print("\n[2] Streaming live audio chunks (simulating 3 seconds @ 100ms intervals)...")
    # Stream 30 chunks of 100ms each = 3.0 seconds
    frequencies = [330, 440, 550, 660, 550, 440]
    total_chunks = 30
    for i in range(total_chunks):
        freq = frequencies[(i // 5) % len(frequencies)]
        chunk = generate_sound_chunk(duration_sec=0.1, freq=freq)
        await recorder.write(chunk)
        # Small sleep to simulate live real-time network packets arriving
        await asyncio.sleep(0.05)
        sys.stdout.write(f"\r    >> Streamed chunk {i + 1}/{total_chunks} ({(i + 1) * 0.1:.1f}s audio) [freq: {freq}Hz]")
        sys.stdout.flush()

    print("\n\n[3] Closing recorder gracefully (flushing background queue & writing header)...")
    metrics = await recorder.close()

    print("\n[4] Recording Summary Metrics:")
    print(f"    - File Path    : {metrics['path']}")
    print(f"    - Duration     : {metrics['duration_s']:.2f} seconds")
    print(f"    - File Size    : {metrics['size_bytes']:,} bytes")
    print(f"    - Total Frames : {metrics['frames']:,} samples")

    # Validate file integrity with wave reader
    with wave.open(metrics['path'], "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()

    print("\n[5] WAV Header Inspection:")
    print(f"    - Channels     : {ch} (Expected: 1 mono)")
    print(f"    - Sample Rate  : {sr} Hz (Expected: 16000 Hz)")
    print(f"    - Sample Width : {sw * 8}-bit (Expected: 16-bit)")
    print(f"    - Valid Header : {'PASSED' if (ch == 1 and sr == 16000 and sw == 2) else 'FAILED'}")

    print("\n" + "=" * 65)
    print("SUCCESS! You can listen to the generated file on macOS by running:")
    print(f"    afplay {metrics['path']}")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(run_live_recording_demo())
