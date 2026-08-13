"""
vad/chunker.py
--------------
Dynamic audio chunking berdasarkan Voice Activity Detection (VAD).
Memotong audio streaming menjadi segmen bicara utuh (speech chunks)
berdasarkan jeda keheningan (silence gap), bukan potongan durasi kaku.
"""

import sys
import time
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from .detector import SileroVADDetector, resample_and_mono, TARGET_SAMPLE_RATE

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class SpeechChunk:
    """
    Representasi potongan audio bicara yang siap dikirim ke Whisper.
    """
    audio_16k: np.ndarray       # Array float32 16kHz mono [-1.0, 1.0]
    duration_sec: float         # Durasi chunk dalam detik
    start_timestamp: float      # Time UNIX saat chunk pertama kali dicatat
    end_timestamp: float        # Time UNIX saat chunk diselesaikan


class AudioChunker:
    """
    Memproses stream audio PCM mentah, mendeteksi aktivitas suara (VAD),
    dan menghasilkan `SpeechChunk` ketika pembicara selesai bicara atau
    saat durasi maksimum tercapai.
    """

    def __init__(
        self,
        orig_sample_rate: int = 44100,
        orig_channels: int = 2,
        vad_threshold: float = 0.5,
        min_speech_duration_ms: int = 300,
        min_silence_duration_ms: int = 400,
        max_chunk_duration_sec: float = 6.0,
        min_chunk_duration_sec: float = 1.0,
    ):
        self.orig_sample_rate = orig_sample_rate
        self.orig_channels = orig_channels
        self.max_chunk_duration_sec = max_chunk_duration_sec
        self.min_chunk_duration_sec = min_chunk_duration_sec
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms

        self.vad = SileroVADDetector(threshold=vad_threshold)

        # Ring buffer untuk akumulasi audio float32 (16kHz)
        self._buffer: List[np.ndarray] = []
        self._buffer_samples = 0
        self._first_frame_time: Optional[float] = None

    def add_pcm_data(self, pcm_bytes: bytes) -> Optional[SpeechChunk]:
        """
        Masukkan data PCM mentah dari WASAPI stream.
        Mengevaluasi buffer. Jika terdeteksi jeda bicara (silence)
        atau batas durasi maks tercapai, mengembalikan `SpeechChunk`.

        Returns:
            SpeechChunk jika segmen bicara siap, atau None jika masih menampung.
        """
        if not pcm_bytes:
            return None

        # Konversi PCM mentah ke 16kHz float32 mono
        audio_16k = resample_and_mono(
            pcm_bytes,
            orig_sample_rate=self.orig_sample_rate,
            orig_channels=self.orig_channels,
            target_rate=TARGET_SAMPLE_RATE,
        )

        if len(audio_16k) == 0:
            return None

        now = time.time()
        if self._first_frame_time is None:
            self._first_frame_time = now

        self._buffer.append(audio_16k)
        self._buffer_samples += len(audio_16k)

        current_duration_sec = self._buffer_samples / TARGET_SAMPLE_RATE

        # Evaluasi apakah batas maksimum tercapai
        if current_duration_sec >= self.max_chunk_duration_sec:
            return self._flush_buffer(end_time=now)

        # Jika durasi belum mencapai minimum chunk, simpan dulu
        if current_duration_sec < self.min_chunk_duration_sec:
            return None

        # Jalankan VAD pada seluruh buffer terakumulasi
        combined_audio = np.concatenate(self._buffer)
        timestamps = self.vad.get_speech_timestamps_list(
            combined_audio,
            sampling_rate=TARGET_SAMPLE_RATE,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
        )

        # Jika ada timestamp percakapan dan bagian akhir audio adalah silence
        if timestamps:
            last_speech_end_sample = timestamps[-1]["end"]
            samples_since_last_speech = self._buffer_samples - last_speech_end_sample
            silence_duration_ms = (samples_since_last_speech / TARGET_SAMPLE_RATE) * 1000.0

            # Jika keheningan di akhir sudah melebihi min_silence_duration_ms
            if silence_duration_ms >= self.min_silence_duration_ms:
                return self._flush_buffer(end_time=now)

        return None

    def flush(self) -> Optional[SpeechChunk]:
        """
        Paksa mengosongkan sisa audio di buffer menjadi SpeechChunk (misal saat meeting berhenti).
        """
        if self._buffer_samples == 0:
            return None
        return self._flush_buffer(end_time=time.time())

    def _flush_buffer(self, end_time: float) -> Optional[SpeechChunk]:
        if not self._buffer:
            return None

        combined_audio = np.concatenate(self._buffer)
        start_time = self._first_frame_time or (end_time - len(combined_audio) / TARGET_SAMPLE_RATE)
        duration_sec = len(combined_audio) / TARGET_SAMPLE_RATE

        # Reset state buffer
        self._buffer = []
        self._buffer_samples = 0
        self._first_frame_time = None

        # Abaikan chunk yang terlalu pendek (dibawah min_chunk_duration_sec)
        if duration_sec < 0.3:
            return None

        return SpeechChunk(
            audio_16k=combined_audio,
            duration_sec=duration_sec,
            start_timestamp=start_time,
            end_timestamp=end_time,
        )
