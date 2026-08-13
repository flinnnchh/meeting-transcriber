"""
main.py
-------
Aplikasi utama Local Meeting Transcriber.

Mendukung:
1. Mode Desktop Overlay GUI (default): Tampilan jendela PyQt6 modern yang dapat di-pin di atas Zoom/Gmeet.
2. Mode CLI Terminal (--cli): Tampilan teks sederhana di console.
"""

import sys
import time
import argparse
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))


def run_cli_mode(model_name: str, language: str, device: str):
    from pipeline.orchestrator import RealtimePipeline, LiveTranscriptEvent

    def on_live_transcript(event: LiveTranscriptEvent):
        print(f"[{event.timestamp_str}] {event.speaker_id}: {event.text}  (latency: {event.latency_sec:.2f}s)")

    print("==========================================================")
    print("        LOCAL MEETING TRANSCRIBER - CLI MODE              ")
    print("==========================================================")
    print(f" Model    : {model_name}")
    print(f" Bahasa   : {language}")
    print(f" Device   : {device}")
    print(" (Tekan Ctrl+C untuk menghentikan program)")
    print("==========================================================\n")

    pipeline = RealtimePipeline(
        model_size=model_name,
        device=device,
        language=language,
        on_transcript=on_live_transcript,
    )

    try:
        pipeline.start()
        print(">>> Transkrip real-time muncul di bawah ini <<<\n")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[CLI] Berhenti atas perintah pengguna.")
    finally:
        pipeline.stop()


def main():
    parser = argparse.ArgumentParser(description="Local Meeting Transcriber")
    parser.add_argument("--cli", action="store_true", help="Jalankan dalam mode CLI tanpa GUI")
    parser.add_argument("--model", type=str, default="auto", help="Ukuran model Whisper ('auto', 'tiny', 'base', 'small', 'medium')")
    parser.add_argument("--language", type=str, default="id", help="Kode bahasa default ('id', 'en', None)")
    parser.add_argument("--device", type=str, default="auto", help="Device inferensi ('auto', 'cuda', 'cpu')")

    args = parser.parse_args()

    if args.cli:
        run_cli_mode(args.model, args.language, args.device)
    else:
        from ui.app_window import launch_ui
        launch_ui()


if __name__ == "__main__":
    main()
