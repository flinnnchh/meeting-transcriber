"""
test_step2.py
-------------
Script pengujian Step 2 — Voice Activity Detection (VAD) & Audio Chunking.
Menguji:
1. Memuat model Silero VAD.
2. Pengujian konversi PCM ke 16kHz float32.
3. Deteksi jeda bicara (speech timestamps) dari file `test_record.wav` hasil Step 1.
4. Pengujian `AudioChunker` dengan streaming data.
"""

import sys
import wave
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from vad.detector import SileroVADDetector, resample_and_mono
from vad.chunker import AudioChunker, SpeechChunk


def test_vad_on_recorded_file():
    print("--------------------------------------------------")
    print("1. Menguji VAD Pada File Audio (test_record.wav)")
    print("--------------------------------------------------")
    
    wav_path = Path(__file__).parent / "test_record.wav"
    if not wav_path.exists():
        print(f"[SKIP] File {wav_path} belum ada. Jalankan test_step1.py terlebih dahulu.")
        return

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    print(f"[VAD Test] Membaca WAV: {channels} ch, {sample_rate} Hz, {len(frames)} bytes")

    # Resample & Downmix ke 16kHz float32
    audio_16k = resample_and_mono(frames, orig_sample_rate=sample_rate, orig_channels=channels)
    print(f"[VAD Test] Hasil konversi 16kHz: {len(audio_16k)} sampel ({len(audio_16k)/16000:.2f} detik)")

    detector = SileroVADDetector(threshold=0.5)
    timestamps = detector.get_speech_timestamps_list(audio_16k)

    print(f"[VAD Test] Terdeteksi {len(timestamps)} segmen bicara:")
    for i, ts in enumerate(timestamps, 1):
        start_sec = ts['start'] / 16000
        end_sec = ts['end'] / 16000
        dur = end_sec - start_sec
        print(f"   Segmen #{i}: [{start_sec:.2f}s - {end_sec:.2f}s] (Durasi: {dur:.2f}s)")

    print("[OK] Tes 1 (VAD Detection) Berhasil!\n")


def test_audio_chunker_stream():
    print("--------------------------------------------------")
    print("2. Menguji AudioChunker Dengan Simulated Streaming")
    print("--------------------------------------------------")
    
    wav_path = Path(__file__).parent / "test_record.wav"
    if not wav_path.exists():
        print(f"[SKIP] File {wav_path} belum ada.")
        return

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        raw_pcm = wf.readframes(wf.getnframes())

    chunker = AudioChunker(
        orig_sample_rate=sample_rate,
        orig_channels=channels,
        max_chunk_duration_sec=5.0,
        min_silence_duration_ms=300
    )

    # Simulasi stream PCM frame per 1024 frame
    frame_bytes = 1024 * channels * 2
    emitted_chunks = []

    for i in range(0, len(raw_pcm), frame_bytes):
        block = raw_pcm[i:i+frame_bytes]
        speech_chunk = chunker.add_pcm_data(block)
        if speech_chunk:
            emitted_chunks.append(speech_chunk)

    # Flush sisa buffer di akhir
    final_chunk = chunker.flush()
    if final_chunk:
        emitted_chunks.append(final_chunk)

    print(f"[Chunker Test] Total {len(emitted_chunks)} SpeechChunk berhasil dibuat dari audio stream:")
    for idx, sc in enumerate(emitted_chunks, 1):
        print(f"   Chunk #{idx}: durasi={sc.duration_sec:.2f}s, total_samples={len(sc.audio_16k)}")

    print("[OK] Tes 2 (AudioChunker) Berhasil!\n")


if __name__ == "__main__":
    print("==================================================")
    print("       TEST SUITE - STEP 2: SILERO VAD & CHUNKER  ")
    print("==================================================")
    
    try:
        test_vad_on_recorded_file()
        test_audio_chunker_stream()
        print("==================================================")
        print(">>> SEMUA PENGUJIAN STEP 2 BERHASIL DILAKUKAN! <<<")
        print("==================================================")
    except Exception as e:
        print(f"\n[FAIL] Pengujian gagal dengan error: {e}", file=sys.stderr)
        sys.exit(1)
