"""
test_step4.py
-------------
Script pengujian Step 4 — Pipeline Real-time Orchestrator.
Menguji gabungan Step 1, 2, dan 3 dalam satu pipeline async real-time.
"""

import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.orchestrator import RealtimePipeline, LiveTranscriptEvent


def test_realtime_pipeline():
    print("==================================================")
    print("       TEST SUITE - STEP 4: REALTIME PIPELINE     ")
    print("==================================================")
    print("⚠️  Merekam audio speaker selama 10 detik.")
    print("   Putar audio/suara dari YouTube/Meeting jika ingin menguji transkripsi.\n")

    events = []

    def handle_event(ev: LiveTranscriptEvent):
        events.append(ev)
        print(f"   🔥 [LIVE EVENT] [{ev.timestamp_str}] {ev.speaker_id}: \"{ev.text}\" (latency: {ev.latency_sec:.2f}s, infer: {ev.inference_time_sec:.2f}s)")

    pipeline = RealtimePipeline(
        model_size="tiny",
        device="auto",
        language="id",
        on_transcript=handle_event
    )

    print("[Step 4 Test] Menjalankan RealtimePipeline...")
    pipeline.start()

    start_t = time.time()
    dur = 10.0
    while time.time() - start_t < dur:
        remaining = int(dur - (time.time() - start_t))
        print(f"[Step 4 Test] Mendengarkan audio... ({remaining}s tersisa)", end="\r")
        time.sleep(1.0)

    print("\n[Step 4 Test] Menghentikan pipeline...")
    pipeline.stop()

    print(f"\n[Summary Pengujian Step 4]")
    print(f" - Total Event Transkrip Diterima: {len(events)}")
    for idx, ev in enumerate(events, 1):
        print(f"   Event #{idx} [{ev.timestamp_str}]: \"{ev.text}\"")

    print("\n==================================================")
    print(">>> SEMUA PENGUJIAN STEP 4 BERHASIL DILAKUKAN! <<<")
    print("==================================================")


if __name__ == "__main__":
    try:
        test_realtime_pipeline()
    except Exception as e:
        print(f"\n[FAIL] Pengujian Step 4 gagal dengan error: {e}", file=sys.stderr)
        sys.exit(1)
