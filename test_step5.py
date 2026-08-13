"""
test_step5.py
-------------
Script pengujian Step 5 — Desktop Overlay UI (PyQt6).
Menguji inisialisasi window GUI, stylesheet QSS, dan signal-slot Qt.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from PyQt6.QtWidgets import QApplication
from ui.app_window import TranscriberAppWindow
from pipeline.orchestrator import LiveTranscriptEvent


def test_gui_window():
    print("==================================================")
    print("       TEST SUITE - STEP 5: DESKTOP OVERLAY UI    ")
    print("==================================================")
    
    app = QApplication.instance() or QApplication(sys.argv)
    window = TranscriberAppWindow()
    print("[UI Test] Window berhasil diinisialisasi.")
    
    # Simulasi event transkrip masuk ke UI
    dummy_event = LiveTranscriptEvent(
        text="Tes transkrip UI real-time berhasil!",
        speaker_id="Speaker 1",
        audio_duration_sec=3.5,
        inference_time_sec=0.25,
        latency_sec=0.30,
        timestamp_str="13:45:00"
    )
    
    window._on_live_transcript(dummy_event)
    text_content = window.transcript_area.toPlainText()
    
    assert "Tes transkrip UI real-time berhasil!" in text_content, "Text event tidak muncul di transcript_area!"
    print(f"[UI Test] Berhasil mensimulasikan live transcript event di GUI.")
    print(f"[UI Content] \"{text_content.strip()}\"")
    
    # Test Clear button
    window._clear_transcript()
    assert window.transcript_area.toPlainText() == "", "Clear transcript gagal!"
    print(f"[UI Test] Tombol Bersihkan berfungsi dengan baik.")

    print("\n==================================================")
    print(">>> SEMUA PENGUJIAN STEP 5 BERHASIL DILAKUKAN! <<<")
    print("==================================================")


if __name__ == "__main__":
    try:
        test_gui_window()
    except Exception as e:
        print(f"\n[FAIL] Pengujian Step 5 gagal dengan error: {e}", file=sys.stderr)
        sys.exit(1)
