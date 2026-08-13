"""
vad/detector.py
---------------
Voice Activity Detection (VAD) menggunakan Silero VAD.
Mengkonversi audio mentah dari WASAPI (misal 44.1kHz/48kHz, stereo int16)
ke 16kHz float32 mono yang dibutuhkan Silero VAD & Whisper.
"""

import sys
import numpy as np
import scipy.signal
from typing import Tuple, List, Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TARGET_SAMPLE_RATE = 16000  # Silero VAD & Whisper membutuhkan 16kHz


def resample_and_mono(
    pcm_bytes: bytes,
    orig_sample_rate: int,
    orig_channels: int = 2,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """
    Konversi audio PCM int16 mentah (WASAPI) ke array float32 mono (-1.0 s/d 1.0)
    pada sample rate target (16000 Hz).

    Args:
        pcm_bytes:        Bytes PCM int16
        orig_sample_rate: Sample rate asli (misal 44100 atau 48000)
        orig_channels:    Jumlah channel asli (1=mono, 2=stereo)
        target_rate:      Sample rate target (default 16000 Hz)

    Returns:
        np.ndarray: Array 1D float32 normalized [-1.0, 1.0] pada 16kHz.
    """
    if not pcm_bytes:
        return np.array([], dtype=np.float32)

    # Decode bytes int16 ke numpy array
    audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)

    # Ubah ke stereo jika 2 channel lalu ambil rata-rata (downmix to mono)
    if orig_channels > 1:
        # Reshape ke [N, channels]
        audio_int16 = audio_int16.reshape(-1, orig_channels)
        audio_mono = audio_int16.mean(axis=1)
    else:
        audio_mono = audio_int16

    # Normalisasi ke float32 [-1.0, 1.0]
    audio_float = audio_mono.astype(np.float32) / 32768.0

    # Resample ke 16000 Hz jika rate berbeda
    if orig_sample_rate != target_rate and len(audio_float) > 0:
        num_target_samples = int(len(audio_float) * target_rate / orig_sample_rate)
        if num_target_samples > 0:
            audio_float = scipy.signal.resample(audio_float, num_target_samples)

    return audio_float.astype(np.float32)


class SileroVADDetector:
    """
    Wrapper untuk Silero VAD Model.
    Mendukung deteksi probabilitas suara pada audio frame 16kHz float32.
    """

    def __init__(self, threshold: float = 0.5):
        """
        Args:
            threshold: Ambang batas probabilitas (0.0 - 1.0) untuk dianggap suara.
        """
        self.threshold = threshold
        self.model = None
        self.get_speech_timestamps = None
        self._load_model()

    def _load_model(self):
        """Load model silero VAD."""
        print("[VAD] Memuat model Silero VAD...")
        try:
            # Coba via library silero-vad jika tersedia
            import silero_vad
            self.model = silero_vad.load_silero_vad()
            self.get_speech_timestamps = silero_vad.get_speech_timestamps
            print("[VAD] Model Silero VAD berhasil dimuat via silero_vad package.")
        except Exception as e:
            # Fallback ke torch.hub
            print(f"[VAD] Gagal memuat via silero_vad ({e}), mencoba torch.hub...")
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False
            )
            self.model = model
            self.get_speech_timestamps = utils[0]
            print("[VAD] Model Silero VAD berhasil dimuat via torch.hub.")

    def get_speech_timestamps_list(
        self,
        audio_16k_float32: np.ndarray,
        sampling_rate: int = TARGET_SAMPLE_RATE,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 300,
    ) -> List[Dict[str, int]]:
        """
        Deteksi timestamp awal dan akhir percakapan pada segmen audio 16kHz.

        Returns:
            List dict [{'start': sample_idx, 'end': sample_idx}, ...]
        """
        import torch

        if len(audio_16k_float32) == 0:
            return []

        audio_tensor = torch.from_numpy(audio_16k_float32)
        
        timestamps = self.get_speech_timestamps(
            audio_tensor,
            self.model,
            threshold=self.threshold,
            sampling_rate=sampling_rate,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
        )
        return timestamps
