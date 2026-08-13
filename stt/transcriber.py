"""
stt/transcriber.py
------------------
Speech-to-text inference wrapper menggunakan `faster-whisper` (CTranslate2).
Mendukung inferensi cepat pada CPU & GPU (NVIDIA CUDA) dengan deteksi otomatis.
"""

import os
import sys
import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, Generator

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")



@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str
    probability: float


@dataclass
class WordToken:
    """
    Representasi satu kata hasil word_timestamps Whisper.
    """
    word: str           # Teks kata (bisa mengandung spasi di depan)
    start: float        # Detik mulai kata (relatif terhadap chunk)
    end: float          # Detik selesai kata (relatif terhadap chunk)
    probability: float  # Confidence score per kata


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    segments: List[TranscriptionSegment]
    duration_sec: float
    inference_time_sec: float
    words: List[WordToken] = None  # Diisi jika word_timestamps=True


class WhisperTranscriber:
    """
    Wrapper untuk `faster_whisper.WhisperModel`.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        language: Optional[str] = "id",
        cpu_threads: int = 0,
        num_workers: int = 1,
        default_beam_size: int = 1,
    ):
        """
        Args:
            model_size:        Nama model ('tiny', 'base', 'small', 'medium', 'large-v3')
            device:            'auto', 'cuda', atau 'cpu'
            compute_type:      'auto', 'float16', 'int8', 'float32'
            language:          Bahasa default ('id' untuk Indonesia, None untuk auto-detect)
            cpu_threads:       Jumlah thread CPU untuk CTranslate2 (0 = otomatis semua core)
            num_workers:       Jumlah worker untuk data loading paralel
            default_beam_size: Beam size default untuk pencarian Whisper (1 = greedy/tercepat)
        """
        self.model_size = model_size
        self.language = language
        self.model = None
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.default_beam_size = default_beam_size

        self._init_model(device=device, compute_type=compute_type)

    def _init_model(self, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        target_device = device
        target_compute = compute_type

        # Deteksi otomatis device & compute type
        if target_device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    target_device = "cuda"
                else:
                    target_device = "cpu"
            except Exception:
                target_device = "cpu"

        if target_compute == "auto":
            if target_device == "cuda":
                target_compute = "float16"
            else:
                target_compute = "int8"

        print(f"[STT] Memuat model Whisper '{self.model_size}' (device={target_device}, compute_type={target_compute})...")
        start_t = time.time()

        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                self.model = WhisperModel(
                    self.model_size,
                    device=target_device,
                    compute_type=target_compute,
                    cpu_threads=self.cpu_threads,
                    num_workers=self.num_workers,
                )
                print(f"[STT] Model '{self.model_size}' berhasil dimuat dalam {time.time() - start_t:.2f}s.")
                break
            except Exception as e:
                err_str = str(e)
                # Jika error jaringan HuggingFace saat download pertama kali
                if ("disconnected" in err_str.lower() or "connection" in err_str.lower() or "http" in err_str.lower()) and attempt < max_retries:
                    print(f"[STT] Gagal mengunduh file model HuggingFace (percobaan {attempt}/{max_retries}): {e}. Mencoba lagi dalam 3s...")
                    time.sleep(3.0)
                else:
                    if target_device == "cuda":
                        print(f"[STT] Gagal memuat pada CUDA ({e}). Mencoba fallback ke CPU (int8)...")
                        self.model = WhisperModel(
                            self.model_size,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=self.cpu_threads,
                            num_workers=self.num_workers,
                        )
                        print(f"[STT] Fallback ke CPU berhasil dalam {time.time() - start_t:.2f}s.")
                        break
                    else:
                        raise e


    # Frasa yang sering di-hallucinate Whisper saat audio tidak jelas (music, noise, silence)
    _HALLUCINATION_PHRASES: List[str] = [
        "terima kasih kerana menonton",
        "terima kasih telah menonton",
        "thank you for watching",
        "subscribe",
        "like and subscribe",
        "sila subscribe",
        "tolong subscribe",
        "jangan lupa subscribe",
        "semoga bermanfaat",
        "assalamualaikum",
    ]

    def transcribe_words(
        self,
        audio_16k_float32: np.ndarray,
        language: Optional[str] = None,
        beam_size: Optional[int] = None,
    ) -> Generator[WordToken, None, None]:
        """
        Generator yang yield WordToken satu per satu dari hasil Whisper
        dengan word_timestamps=True.

        Digunakan untuk streaming per-kata ke UI secara real-time.
        """
        if len(audio_16k_float32) == 0:
            return

        target_lang = language or self.language
        effective_beam_size = beam_size if beam_size is not None else self.default_beam_size

        segments_generator, _ = self.model.transcribe(
            audio_16k_float32,
            language=target_lang,
            beam_size=effective_beam_size,
            word_timestamps=True,
            vad_filter=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
        )

        for seg in segments_generator:
            # Filter hallucination
            seg_logprob = getattr(seg, "avg_logprob", 0.0)
            if seg_logprob < -1.5:
                continue
            lower_text = (seg.text or "").strip().lower()
            if any(phrase in lower_text for phrase in self._HALLUCINATION_PHRASES):
                continue

            # Yield tiap kata dalam segmen ini
            if seg.words:
                for w in seg.words:
                    word_text = w.word  # faster-whisper includes leading space
                    if word_text.strip():
                        yield WordToken(
                            word=word_text,
                            start=w.start,
                            end=w.end,
                            probability=w.probability,
                        )

    def transcribe(
        self,
        audio_16k_float32: np.ndarray,
        language: Optional[str] = None,
        beam_size: Optional[int] = None,
        vad_filter: bool = False,
    ) -> TranscriptionResult:
        """
        Transkripsi audio float32 16kHz mono [-1.0, 1.0].

        Args:
            audio_16k_float32: Array numpy float32 16kHz
            language:          Kode bahasa (override default)
            beam_size:         Whisper beam size search
            vad_filter:        Internal VAD filter (default False karena sudah pakai Silero VAD)

        Returns:
            TranscriptionResult
        """
        if len(audio_16k_float32) == 0:
            return TranscriptionResult(
                text="",
                language="",
                language_probability=0.0,
                segments=[],
                duration_sec=0.0,
                inference_time_sec=0.0,
            )

        target_lang = language or self.language
        audio_duration = len(audio_16k_float32) / 16000.0
        # Gunakan beam_size dari argumen jika diberikan, jika tidak pakai default dari profil hardware
        effective_beam_size = beam_size if beam_size is not None else self.default_beam_size

        start_time = time.time()

        segments_generator, info = self.model.transcribe(
            audio_16k_float32,
            language=target_lang,
            beam_size=effective_beam_size,
            vad_filter=vad_filter,
            # --- Parameter anti-hallucination ---
            # Jika probabilitas 'tidak ada suara' > threshold, segmen dibuang
            no_speech_threshold=0.6,
            # Jika rata-rata log-prob segmen terlalu rendah, segmen dibuang (terlalu tidak pasti)
            log_prob_threshold=-1.0,
            # Jika rasio kompresi terlalu tinggi (teks repetitif), segmen dibuang
            compression_ratio_threshold=2.4,
            # Jangan kondisikan pada teks sebelumnya untuk menghindari halusinasi berantai
            condition_on_previous_text=False,
        )

        parsed_segments = []
        text_parts = []

        for seg in segments_generator:
            clean_text = seg.text.strip()
            if not clean_text:
                continue

            # Filter hallucination: buang segmen dengan log_prob sangat rendah
            seg_logprob = getattr(seg, "avg_logprob", 0.0)
            if seg_logprob < -1.5:
                continue

            # Filter hallucination: buang frasa palsu yang dikenal
            lower_text = clean_text.lower()
            if any(phrase in lower_text for phrase in self._HALLUCINATION_PHRASES):
                continue

            text_parts.append(clean_text)
            parsed_segments.append(
                TranscriptionSegment(
                    start=seg.start,
                    end=seg.end,
                    text=clean_text,
                    probability=seg_logprob,
                )
            )

        elapsed = time.time() - start_time
        full_text = " ".join(text_parts)

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            language_probability=info.language_probability,
            segments=parsed_segments,
            duration_sec=audio_duration,
            inference_time_sec=elapsed,
            words=None,
        )
