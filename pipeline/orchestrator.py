"""
pipeline/orchestrator.py
------------------------
Orchestrator pipeline real-time yang menggabungkan:
1. WASAPI Loopback Capture (Background Thread)
2. Silero VAD Audio Chunker
3. faster-whisper STT Engine

Bekerja secara asinkron dengan callback non-blocking.
"""

import sys
import time
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from capture.loopback import LoopbackCapture
from vad.chunker import AudioChunker, SpeechChunk
from stt.transcriber import WhisperTranscriber, TranscriptionResult, WordToken
from hardware.profiler import detect_hardware, HardwareProfile, RecommendedConfig


@dataclass
class WordStreamEvent:
    """
    Event per-kata yang dikirim saat Whisper mulai streaming hasil.
    is_final=True menandakan kalimat selesai (baris harus dipermanenkan di UI).
    """
    word: str             # Teks satu kata (dengan spasi di depan jika ada)
    chunk_id: int         # ID unik chunk untuk mengelompokkan kata per kalimat
    is_final: bool        # True = kalimat selesai, clear live row
    timestamp_str: str    # Format HH:MM:SS saat chunk dimulai


@dataclass
class LiveTranscriptEvent:
    text: str
    speaker_id: str             # Placeholder untuk Step 6 Diarization
    audio_duration_sec: float
    inference_time_sec: float
    latency_sec: float           # End-to-end latency (dari selesai bicara s/d teks keluar)
    timestamp_str: str           # Format HH:MM:SS


class RealtimePipeline:
    """
    Pipeline pengolahan transkripsi real-time dari speaker output.
    """

    def __init__(
        self,
        model_size: str = "auto",
        device: str = "auto",
        language: str = "id",
        on_transcript: Optional[Callable[[LiveTranscriptEvent], None]] = None,
        on_word: Optional[Callable[[WordStreamEvent], None]] = None,
    ):
        self.language = language
        self.on_transcript = on_transcript
        self.on_word = on_word
        self._hw_profile: Optional[HardwareProfile] = None
        self._chunk_counter = 0  # ID unik per chunk untuk streaming

        # --- Deteksi Hardware & Tentukan Konfigurasi Optimal ---
        if model_size == "auto":
            profile, config = detect_hardware()
            self._hw_profile = profile
            resolved_model  = config.model_size
            resolved_device = config.device
            resolved_compute = config.compute_type
            self._beam_size = config.beam_size
            self._cpu_threads = config.cpu_threads
        else:
            # Mode manual: user memilih model sendiri
            resolved_model   = model_size
            resolved_device  = device
            resolved_compute = "auto"
            self._beam_size  = 1   # Greedy search untuk mode manual (lebih cepat)
            self._cpu_threads = 0  # Auto threads
            print(f"[Pipeline] Mode manual: model='{resolved_model}', device='{resolved_device}'")

        self.model_size = resolved_model
        self.device     = resolved_device

        self.capture = LoopbackCapture(chunk_size=1024)
        self.transcriber = WhisperTranscriber(
            model_size=resolved_model,
            device=resolved_device,
            compute_type=resolved_compute,
            language=language,
            cpu_threads=self._cpu_threads,
            num_workers=1,
            default_beam_size=self._beam_size,
        )

        self._chunker: Optional[AudioChunker] = None
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

    def start(self):
        """Mulai pipeline real-time."""
        if self._running:
            print("[Pipeline] Pipeline sudah berjalan.")
            return

        print("[Pipeline] Memulai audio loopback capture...")
        self.capture.start()

        # Dapatkan info sample rate dan channel dari device loopback
        time.sleep(0.5)
        dev_info = self.capture.device_info or {}
        sample_rate = int(dev_info.get("defaultSampleRate", 44100))
        channels = int(dev_info.get("maxInputChannels", 2))

        print(f"[Pipeline] Device terhubung: {dev_info.get('name', 'Unknown')}")
        print(f"[Pipeline] Config audio: {sample_rate} Hz, {channels} channel(s)")

        self._chunker = AudioChunker(
            orig_sample_rate=sample_rate,
            orig_channels=channels,
            max_chunk_duration_sec=5.0,
            min_silence_duration_ms=350,
        )

        self._running = True
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()
        print("[Pipeline] Pipeline real-time SIAP. Mendengarkan audio speaker...\n")

    def stop(self):
        """Hentikan pipeline real-time."""
        if not self._running:
            return

        print("\n[Pipeline] Menghentikan pipeline...")
        self._running = False
        self.capture.stop()

        if self._worker_thread:
            self._worker_thread.join(timeout=3.0)

        # Process sisa audio di buffer VAD (flush)
        if self._chunker:
            final_chunk = self._chunker.flush()
            if final_chunk:
                self._transcribe_chunk(final_chunk)

        print("[Pipeline] Pipeline berhasil dihentikan.")

    def _process_loop(self):
        while self._running:
            # Ambil chunk PCM mentah dari loopback capture stream
            pcm_bytes = self.capture.get_chunk(timeout=0.2)
            if not pcm_bytes:
                continue

            # Masukkan ke VAD chunker
            speech_chunk = self._chunker.add_pcm_data(pcm_bytes)
            if speech_chunk:
                self._transcribe_chunk(speech_chunk)

    def _transcribe_chunk(self, chunk: SpeechChunk):
        if len(chunk.audio_16k) == 0:
            return

        self._chunk_counter += 1
        chunk_id = self._chunk_counter
        time_str = time.strftime("%H:%M:%S", time.localtime(chunk.start_timestamp))
        t_start = time.time()

        # --- MODE: word streaming ---
        if self.on_word:
            collected_words = []

            for word_token in self.transcriber.transcribe_words(chunk.audio_16k):
                collected_words.append(word_token.word)
                evt = WordStreamEvent(
                    word=word_token.word,
                    chunk_id=chunk_id,
                    is_final=False,
                    timestamp_str=time_str,
                )
                self.on_word(evt)

            # Kirim sinyal selesai agar UI permanenkan baris
            self.on_word(WordStreamEvent(
                word="",
                chunk_id=chunk_id,
                is_final=True,
                timestamp_str=time_str,
            ))

            full_text = "".join(collected_words).strip()
            if not full_text:
                return

            elapsed = time.time() - t_start
            latency = max(0.0, time.time() - chunk.end_timestamp)

            event = LiveTranscriptEvent(
                text=full_text,
                speaker_id="Speaker",
                audio_duration_sec=chunk.duration_sec,
                inference_time_sec=elapsed,
                latency_sec=latency,
                timestamp_str=time_str,
            )
            if self.on_transcript:
                self.on_transcript(event)

        else:
            # --- MODE: fallback non-streaming (on_word tidak di-set) ---
            result = self.transcriber.transcribe(chunk.audio_16k)
            if not result.text.strip():
                return

            now = time.time()
            latency = max(0.0, now - chunk.end_timestamp)

            event = LiveTranscriptEvent(
                text=result.text.strip(),
                speaker_id="Speaker",
                audio_duration_sec=result.duration_sec,
                inference_time_sec=result.inference_time_sec,
                latency_sec=latency,
                timestamp_str=time_str,
            )

            if self.on_transcript:
                self.on_transcript(event)
            else:
                print(f"[{event.timestamp_str}] [Latency: {event.latency_sec:.2f}s | Infer: {event.inference_time_sec:.2f}s] {event.text}")
