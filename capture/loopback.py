"""
capture/loopback.py
-------------------
Merekam audio dari speaker output (WASAPI loopback) menggunakan pyaudiowpatch.
Menyediakan dua antarmuka:
  - record_to_file()  : rekam N detik langsung ke file .wav
  - LoopbackCapture   : class streaming untuk pipeline real-time (Step 4+)
"""

import sys
import wave
import threading
import queue
from pathlib import Path
from typing import Optional, Callable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


try:
    import pyaudiowpatch as pyaudio
except ImportError as e:
    raise ImportError(
        "pyaudiowpatch belum terinstall.\n"
        "Jalankan: pip install pyaudiowpatch"
    ) from e


# ---------------------------------------------------------------------------
# Helper: cari loopback device dari default speaker
# ---------------------------------------------------------------------------

def get_loopback_device(p: pyaudio.PyAudio) -> dict:
    """
    Mengembalikan info device loopback yang sesuai dengan speaker default.
    Raises RuntimeError jika tidak ditemukan.
    """
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_speakers = p.get_device_info_by_index(
        wasapi_info["defaultOutputDevice"]
    )

    # Jika device default sudah loopback, langsung pakai
    if default_speakers.get("isLoopbackDevice", False):
        return default_speakers

    # Cari versi loopback dari speaker default
    for loopback in p.get_loopback_device_info_generator():
        if default_speakers["name"] in loopback["name"]:
            return loopback

    raise RuntimeError(
        f"Tidak ditemukan loopback device untuk speaker: "
        f"'{default_speakers['name']}'\n"
        "Pastikan audio sedang diputar atau coba jalankan ulang."
    )


# ---------------------------------------------------------------------------
# Fungsi sederhana: rekam ke file WAV
# ---------------------------------------------------------------------------

def record_to_file(
    output_path: str | Path,
    duration_seconds: float = 10.0,
    verbose: bool = True,
) -> Path:
    """
    Rekam audio loopback selama `duration_seconds` detik, simpan ke WAV.

    Args:
        output_path:      Path file .wav output
        duration_seconds: Lama rekaman dalam detik
        verbose:          Print progress ke console

    Returns:
        Path file WAV yang dihasilkan
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    CHUNK = 1024

    p = pyaudio.PyAudio()
    try:
        device = get_loopback_device(p)

        channels     = device["maxInputChannels"]
        sample_rate  = int(device["defaultSampleRate"])
        device_index = device["index"]

        if verbose:
            print(f"[Capture] Device   : {device['name']}")
            print(f"[Capture] Channels : {channels}")
            print(f"[Capture] Rate     : {sample_rate} Hz")
            print(f"[Capture] Durasi   : {duration_seconds} detik")
            print(f"[Capture] Output   : {output_path}")
            print(f"[Capture] Mulai merekam...")

        stream = p.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            frames_per_buffer=CHUNK,
            input=True,
            input_device_index=device_index,
        )

        total_frames = int(sample_rate / CHUNK * duration_seconds)
        frames = []

        for i in range(total_frames):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
            if verbose and (i % (sample_rate // CHUNK) == 0):
                elapsed = i * CHUNK / sample_rate
                print(f"[Capture] {elapsed:.0f}/{duration_seconds:.0f} detik...", end="\r")

        stream.stop_stream()
        stream.close()

        if verbose:
            print(f"\n[Capture] Selesai. Menyimpan ke {output_path}...")

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
            wf.setframerate(sample_rate)
            wf.writeframes(b"".join(frames))

        if verbose:
            size_kb = output_path.stat().st_size / 1024
            print(f"[Capture] File tersimpan ({size_kb:.1f} KB)")

        return output_path

    finally:
        p.terminate()


# ---------------------------------------------------------------------------
# Class streaming: untuk pipeline real-time (dipakai di Step 4+)
# ---------------------------------------------------------------------------

class LoopbackCapture:
    """
    Capture audio loopback secara streaming ke queue.
    Dijalankan di background thread agar tidak memblokir proses lain.

    Penggunaan:
        cap = LoopbackCapture()
        cap.start()
        chunk = cap.get_chunk(timeout=1.0)  # bytes mentah
        cap.stop()
    """

    def __init__(self, chunk_size: int = 1024):
        self.chunk_size = chunk_size
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=100)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._device_info: Optional[dict] = None

    @property
    def device_info(self) -> Optional[dict]:
        """Info device yang digunakan (tersedia setelah start() dipanggil)."""
        return self._device_info

    def start(self):
        """Mulai capture di background thread."""
        if self._thread and self._thread.is_alive():
            raise RuntimeError("LoopbackCapture sudah berjalan.")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Hentikan capture dan tunggu thread selesai."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_chunk(self, timeout: float = 1.0) -> Optional[bytes]:
        """
        Ambil satu chunk audio dari queue.
        Mengembalikan None jika timeout habis tanpa data.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _capture_loop(self):
        p = pyaudio.PyAudio()
        try:
            device = get_loopback_device(p)
            self._device_info = device

            stream = p.open(
                format=pyaudio.paInt16,
                channels=device["maxInputChannels"],
                rate=int(device["defaultSampleRate"]),
                frames_per_buffer=self.chunk_size,
                input=True,
                input_device_index=device["index"],
            )

            while not self._stop_event.is_set():
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                try:
                    self._queue.put_nowait(data)
                except queue.Full:
                    # Buang chunk terlama jika queue penuh (lag)
                    self._queue.get_nowait()
                    self._queue.put_nowait(data)

            stream.stop_stream()
            stream.close()

        finally:
            p.terminate()


if __name__ == "__main__":
    import sys
    test_output = Path(__file__).parent.parent / "test_record.wav"
    print("=== Step 1 Test: WASAPI Audio Loopback Capture ===")
    try:
        record_to_file(test_output, duration_seconds=10.0, verbose=True)
        print(f"\n✅ Sukses! Audio speaker berhasil direkam ke: {test_output.resolve()}")
    except Exception as err:
        print(f"\n❌ Error saat merekam loopback: {err}", file=sys.stderr)

