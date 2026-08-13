"""
test_step1.py
-------------
Script pengujian Step 1 — Audio Loopback Capture.
Menguji:
1. Perekaman audio speaker (WASAPI Loopback) selama 10 detik ke file WAV (test_record.wav).
2. Perekaman streaming (LoopbackCapture) di background thread.
"""

import sys
import time
from pathlib import Path

# Fix stdout encoding for Windows console if needed
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Pastikan module meeting-transcriber dapat diimport
sys.path.insert(0, str(Path(__file__).parent))

from capture.loopback import record_to_file, LoopbackCapture


def test_batch_record():
    print("--------------------------------------------------")
    print("1. Menguji Perekaman Ke File WAV (record_to_file)")
    print("--------------------------------------------------")
    wav_path = Path(__file__).parent / "test_record.wav"
    record_to_file(wav_path, duration_seconds=10.0, verbose=True)
    
    assert wav_path.exists(), "File WAV tidak tercipta!"
    assert wav_path.stat().st_size > 0, "File WAV kosong!"
    print(f"[OK] Tes 1 Berhasil! File: {wav_path.resolve()} ({wav_path.stat().st_size / 1024:.1f} KB)\n")


def test_streaming_record():
    print("--------------------------------------------------")
    print("2. Menguji Streaming Background Thread (LoopbackCapture)")
    print("--------------------------------------------------")
    cap = LoopbackCapture(chunk_size=1024)
    print("[Stream Test] Menjalankan thread capture...")
    cap.start()
    
    time.sleep(1.0) # Beri waktu thread inisialisasi device
    info = cap.device_info
    if info:
        print(f"[Stream Test] Device aktif: {info['name']}")
    
    chunks_received = 0
    start_time = time.time()
    while time.time() - start_time < 3.0:
        chunk = cap.get_chunk(timeout=0.5)
        if chunk:
            chunks_received += 1
            
    cap.stop()
    print(f"[Stream Test] Diterima {chunks_received} chunk audio dalam 3 detik.")
    assert chunks_received > 0, "Tidak ada data audio chunk yang diterima!"
    print("[OK] Tes 2 Berhasil!\n")


if __name__ == "__main__":
    print("==================================================")
    print("       TEST SUITE - STEP 1: AUDIO LOOPBACK       ")
    print("==================================================")
    print("[NOTE] Pastikan ada audio yang sedang diputar (YouTube/Music/Meeting)")
    print("       agar signal audio loopback terdeteksi dengan jelas.\n")
    
    try:
        test_batch_record()
        test_streaming_record()
        print("==================================================")
        print(">>> SEMUA PENGUJIAN STEP 1 BERHASIL DILAKUKAN! <<<")
        print("==================================================")
    except Exception as e:
        print(f"\n[FAIL] Pengujian gagal dengan error: {e}", file=sys.stderr)
        sys.exit(1)
