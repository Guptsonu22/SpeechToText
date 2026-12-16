import os
import sys
import wave
from pathlib import Path
import numpy as np

# Ensure src/ is in Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from boardmeet_stt.audio.vad import VoiceActivityDetector

OUTPUT_DIR = ROOT_DIR / "storage" / "temp_audio"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000


def generate_vocal_audio(duration_sec: float, f0: float = 300.0) -> bytes:
    """Simulates vocal speech formants."""
    num_samples = int(SAMPLE_RATE * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    signal = (
        np.sin(2 * np.pi * f0 * t) * 8000
        + np.sin(2 * np.pi * (f0 * 2.5) * t) * 5000
        + np.sin(2 * np.pi * (f0 * 5.0) * t) * 3000
    ).astype(np.int16)
    return signal.tobytes()


def generate_room_silence(duration_sec: float) -> bytes:
    """Simulates boardroom silence with natural faint ambient room noise."""
    num_samples = int(SAMPLE_RATE * duration_sec)
    ambient_noise = np.random.normal(0, 15, num_samples).astype(np.int16)
    return ambient_noise.tobytes()


def save_wav(filepath: Path, pcm_bytes: bytes):
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)


def main():
    print("=" * 65)
    print("      BOARDROOM VAD & TEA-BREAK SIMULATION TEST")
    print("=" * 65)

    # 1. Simulate a 10-second Boardroom Meeting Audio:
    # - 0.0s - 2.0s: Director 1 speaking (Opening statement)
    # - 2.0s - 7.0s: 5-second Tea-Break / silence recess
    # - 7.0s - 10.0s: Director 2 resumes speaking
    print("[1/4] Synthesizing 10-second meeting audio segment...")
    director_1 = generate_vocal_audio(2.0, f0=260.0)
    tea_break_silence = generate_room_silence(5.0)
    director_2 = generate_vocal_audio(3.0, f0=340.0)
    full_meeting_audio = director_1 + tea_break_silence + director_2

    # 2. Initialize VAD (Set tea-break threshold to 3.0s for quick demo)
    vad = VoiceActivityDetector(sample_rate=SAMPLE_RATE, tea_break_threshold_sec=3.0)

    # 3. Stream in 100ms chunks (simulating WebSocket packet ingestion)
    chunk_size = 3200  # 100ms = 1600 samples * 2 bytes
    speech_gated_chunks = []

    print("[2/4] Streaming through VAD (30ms frame slicing & classification):\n")

    for offset in range(0, len(full_meeting_audio), chunk_size):
        chunk = full_meeting_audio[offset : offset + chunk_size]
        frames = vad.feed_chunk(chunk)

        for frame in frames:
            metrics = vad.get_metrics()
            tb_indicator = "  <-- ☕ TEA-BREAK DETECTED!" if metrics.in_tea_break else ""
            status_tag = "🗣️  SPEECH " if frame.is_speech else "🤫 SILENCE"
            conf_bar = "█" * int(frame.confidence * 10)

            if frame.is_speech:
                speech_gated_chunks.append(frame.data)

            # Print every ~0.5s for clean readable terminal log
            if int(frame.timestamp_sec * 100) % 51 < 3:
                print(
                    f"  Time: {frame.timestamp_sec:4.2f}s | {status_tag} | "
                    f"Conf: {frame.confidence:4.2f} [{conf_bar:<10}]{tb_indicator}"
                )

    speech_only_audio = b"".join(speech_gated_chunks)

    # 4. Save both WAV files
    print("\n[3/4] Exporting audio comparison files...")
    full_path = OUTPUT_DIR / "meeting_full_simulated.wav"
    speech_path = OUTPUT_DIR / "meeting_speech_only.wav"

    save_wav(full_path, full_meeting_audio)
    save_wav(speech_path, speech_only_audio)

    print(f"  -> Saved Full Audio:   {full_path}")
    print(f"  -> Saved Speech Only:  {speech_path}")

    # 5. Summary metrics
    metrics = vad.get_metrics()
    print("\n[4/4] Summary Session Metrics:")
    print(f"  • Total Audio Duration:   {len(full_meeting_audio) / (SAMPLE_RATE * 2):.1f}s")
    print(f"  • Total Speech Captured:  {metrics.total_speech_sec:.2f}s")
    print(f"  • Total Silence Tracked:  {metrics.total_silence_sec:.2f}s")
    print(f"  • Tea-Breaks Detected:    {metrics.tea_break_count}")
    print("=" * 65)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    main()
