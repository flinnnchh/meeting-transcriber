# Local Meeting Transcriber

Aplikasi desktop lokal (Windows) untuk merekam audio meeting (Zoom/Gmeet/dll) dan mentranskripsinya secara real-time menggunakan model lokal (Whisper & Silero VAD) tanpa data dikirim ke cloud.

## Struktur Project

```
meeting-transcriber/
├── capture/            # Module audio capture (WASAPI Loopback)
│   ├── __init__.py
│   └── loopback.py     # WASAPI Loopback Capture
├── vad/                # Module Voice Activity Detection & Chunking
│   ├── __init__.py
│   ├── detector.py     # Silero VAD Wrapper & Resampler (16kHz float32)
│   └── chunker.py      # Dynamic audio chunking berdasarkan VAD
├── stt/                # Module Speech-to-Text Transcriber
│   ├── __init__.py
│   └── transcriber.py  # faster-whisper CTranslate2 Wrapper
├── pipeline/           # Module Orchestrator Pipeline Real-time
│   ├── __init__.py
│   └── orchestrator.py # Multi-threaded Realtime Pipeline Manager
├── ui/                 # Module Desktop GUI Overlay (PyQt6)
│   ├── __init__.py
│   ├── styles.py       # Dark theme Glassmorphism QSS styling
│   └── app_window.py   # Modern Always-on-Top GUI Window
├── main.py             # Entrypoint utama (GUI Desktop / CLI)
├── test_step1.py       # Test WASAPI Loopback Audio Capture
├── test_step2.py       # Test Silero VAD & Dynamic Chunker
├── test_step3.py       # Test faster-whisper STT Transcriber
├── test_step4.py       # Test Realtime Pipeline Orchestrator
├── test_step5.py       # Test Desktop Overlay GUI
└── README.md
```

## Fitur Utama

- 🔒 **100% Lokal & Privat**: Semua proses audio-to-text berjalan di perangkat Anda (tanpa koneksi internet/cloud).
- 🔊 **WASAPI Speaker Loopback**: Merekam suara langsung dari speaker output (Zoom, Google Meet, Teams, YouTube, DLL).
- 🎙️ **VAD Intelligent Chunking**: Memotong audio berdasarkan jeda bicara asli (Silero VAD), bukan timer kaku.
- ⚡ **Inferensi Ultra-Cepat**: Menggunakan `faster-whisper` CTranslate2 dengan latency end-to-end ~0.3 detik.
- 🪟 **Desktop Overlay Window (Pin On Top)**: Tampilan GUI modern PyQt6 dark glassmorphism yang dapat di-pin di atas window meeting.

---

## Cara Menjalankan Aplikasi

### 1. Mode Desktop Overlay GUI (Rekomendasi)
Jalankan perintah berikut untuk membuka window GUI:
```bash
python main.py
```
- Centang **Pin On Top** untuk menahan jendela transkrip di atas aplikasi Zoom / Gmeet.
- Klik **▶ Mulai Meeting** untuk memulai transkripsi real-time.
- Gunakan tombol **Salin Teks** atau **Simpan TXT** untuk menyimpan hasil transkrip meeting.

### 2. Mode CLI Terminal
```bash
python main.py --cli --model tiny --language id
```

---

## Panduan Pengujian Module (Step-by-Step)

```bash
python test_step1.py    # Uji coba Loopback Capture 10s ke test_record.wav
python test_step2.py    # Uji coba VAD & Audio Chunking
python test_step3.py    # Uji coba faster-whisper STT Transcriber
python test_step4.py    # Uji coba Pipeline Real-time Orchestrator
python test_step5.py    # Uji coba Desktop Overlay GUI
```
