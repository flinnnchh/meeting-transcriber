"""
test_step3.py
-------------
Script pengujian Step 3 — Speech-To-Text (STT) dengan faster-whisper.
Menguji:
1. Inisialisasi WhisperTranscriber.
2. Transkripsi audio dari file `test_record.wav`.
3. Transkripsi perkata/per-chunk hasil VAD.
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

from vad.detector import resample_and_mono
from vad.chunker import AudioChunker
from stt.transcriber import WhisperTranscriber


def test_full_audio_transcription():
    print("--------------------------------------------------")
    print("1. Transkripsi Keseluruhan File Audio (test_record.wav)")
    print("--------------------------------------------------")
    
    wav_path = Path(__file__).parent / "test_record.wav"
    if not wav_path.exists():
        print(f"[SKIP] File {wav_path} tidak ditemukan. Jalankan test_step1.py dulu.")
        return

    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    audio_16k = resample_and_mono(frames, orig_sample_rate=sample_rate, orig_channels=channels)

    # Inisialisasi model 'tiny' untuk kecepatan pengujian, bahasa Indonesia
    transcriber = WhisperTranscriber(model_size="tiny", device="auto", language="id")

    print("[STT Test] Memulai transkripsi...")
    result = transcriber.transcribe(audio_16k)

    print(f"\n[Hasil Transkripsi utuh] (Durasi audio: {result.duration_sec:.2f}s, Inference: {result.inference_time_sec:.2f}s)")
    print(f"Bahasa Terdeteksi : {result.language} ({result.language_probability*100:.1f}%)")
    print(f"Teks Transkrip    : \"{result.text}\"")

    for idx, seg in enumerate(result.segments, 1):
        print(f"   Segmen #{idx} [{seg.start:.2f}s - {seg.end:.2f}s]: {seg.text}")

    print("\n[OK] Tes 1 Berhasil!\n")
    return transcriber, raw_pcm_data(wav_path)


def raw_pcm_data(wav_path: Path):
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())


def test_vad_chunked_transcription(transcriber, wav_info):
    print("--------------------------------------------------")
    print("2. Transkripsi Per-Chunk Hasil VAD (Simulasi Real-time)")
    print("--------------------------------------------------")

    sample_rate, channels, raw_pcm = wav_info

    chunker = AudioChunker(
        orig_sample_rate=sample_rate,
        orig_channels=channels,
        max_chunk_duration_sec=4.0,
        min_silence_duration_ms=300
    )

    frame_bytes = 1024 * channels * 2
    chunks = []

    for i in range(0, len(raw_pcm), frame_bytes):
        sc = chunker.add_pcm_data(raw_pcm[i:i+frame_bytes])
        if sc:
            chunks.append(sc)

    final = chunker.flush()
    if final:
        chunks.append(final)

    print(f"[STT + VAD Test] Memproses {len(chunks)} SpeechChunk dari VAD:")
    total_infer_time = 0.0

    for idx, chunk in enumerate(chunks, 1):
        res = transcriber.transcribe(chunk.audio_16k)
        total_infer_time += res.inference_time_sec
        print(f"   Chunk #{idx} ({chunk.duration_sec:.2f}s audio) -> Inference: {res.inference_time_sec:.3f}s")
        print(f"   Teks: \"{res.text}\"")

    print(f"\n[Summary] Total waktu inferensi untuk {len(chunks)} chunk: {total_infer_time:.3f}s")
    print("[OK] Tes 2 Berhasil!\n")


if __name__ == "__main__":
    print("==================================================")
    print("       TEST SUITE - STEP 3: WHISPER STT           ")
    print("==================================================")
    
    try:
        res = test_full_audio_transcription()
        if res:
            transcriber, wav_info = res
            test_vad_chunked_transcription(transcriber, wav_info)

        print("==================================================")
        print(">>> SEMUA PENGUJIAN STEP 3 BERHASIL DILAKUKAN! <<<")
        print("==================================================")
    except Exception as e:
        print(f"\n[FAIL] Pengujian gagal dengan error: {e}", file=sys.stderr)
        sys.exit(1)
