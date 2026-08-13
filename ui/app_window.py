"""
ui/app_window.py
----------------
Antarmuka GUI Desktop Overlay menggunakan PyQt6.
Menyediakan jendela Always-on-Top untuk Zoom/Google Meet dengan
transkrip real-time berjalan dan kontrol intuitif.
"""

import sys
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QTextEdit,
    QFileDialog,
    QFrame,
    QMessageBox,
)

from .styles import DARK_THEME_QSS
from pipeline.orchestrator import RealtimePipeline, LiveTranscriptEvent, WordStreamEvent


# ---------------------------------------------------------------------------
# Worker Thread untuk mengolah RealtimePipeline di background Qt thread
# ---------------------------------------------------------------------------

class PipelineWorker(QThread):
    transcript_signal = pyqtSignal(object)  # Mengirim LiveTranscriptEvent
    word_signal = pyqtSignal(object)         # Mengirim WordStreamEvent (streaming per-kata)
    status_signal = pyqtSignal(str)          # Mengirim pesan status log
    error_signal = pyqtSignal(str)           # Mengirim pesan error

    def __init__(self, model_size: str = "tiny", language: str = "id", device: str = "auto"):
        super().__init__()
        self.model_size = model_size
        self.language = language
        self.device = device
        self.pipeline = None

    def run(self):
        try:
            self.status_signal.emit("Memuat model Whisper & WASAPI loopback...")
            
            def _on_transcript(event: LiveTranscriptEvent):
                self.transcript_signal.emit(event)

            def _on_word(event: WordStreamEvent):
                self.word_signal.emit(event)

            self.pipeline = RealtimePipeline(
                model_size=self.model_size,
                device=self.device,
                language=self.language,
                on_transcript=_on_transcript,
                on_word=_on_word,
            )
            self.pipeline.start()
            self.status_signal.emit("TRANSCRIBING REALTIME")

            # Loop thread Qt sampai dibatalkan
            while not self.isInterruptionRequested():
                self.msleep(100)

        except Exception as e:
            self.error_signal.emit(str(e))
        finally:
            if self.pipeline:
                self.pipeline.stop()
            self.status_signal.emit("IDLE")

    def stop_pipeline(self):
        self.requestInterruption()
        self.wait(3000)


# ---------------------------------------------------------------------------
# Main Window App GUI
# ---------------------------------------------------------------------------

class TranscriberAppWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker: PipelineWorker = None
        self._live_chunk_id: int = -1       # ID chunk yang sedang di-stream
        self._live_words: list = []          # Akumulasi kata dalam baris live saat ini
        self._live_anchor: int = -1          # Posisi karakter awal baris live di QTextEdit
        self._init_ui()

    def _init_ui(self):
        self.setWindowTitle("Local Meeting Transcriber — Windows Overlay")
        self.resize(650, 500)
        self.setMinimumSize(450, 300)

        # Central Widget & Main Layout
        central_widget = QWidget()
        central_widget.setObjectName("CentralWidget")
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # --- 1. HEADER BAR ---
        header_frame = QFrame()
        header_frame.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(12, 8, 12, 8)

        app_title = QLabel("Local Meeting Transcriber")
        app_title.setObjectName("AppTitle")

        self.status_badge = QLabel("IDLE")
        self.status_badge.setObjectName("StatusBadge")
        self.status_badge.setProperty("active", False)

        header_layout.addWidget(app_title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_badge)
        main_layout.addWidget(header_frame)

        # --- 2. CONTROL CARD ---
        control_card = QFrame()
        control_card.setObjectName("ControlCard")
        control_layout = QHBoxLayout(control_card)
        control_layout.setContentsMargins(8, 6, 8, 6)
        control_layout.setSpacing(8)

        # Model Dropdown
        control_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItem("auto (Rekomendasi)", "auto")
        self.model_combo.addItem("tiny  — Tercepat ", "tiny")
        self.model_combo.addItem("base  — Seimbang ", "base")
        self.model_combo.addItem("small — Akurat", "small")
        self.model_combo.addItem("medium — Terbaik", "medium")
        self.model_combo.setCurrentIndex(0)  # Default: auto
        control_layout.addWidget(self.model_combo)

        # Language Dropdown
        control_layout.addWidget(QLabel("Bahasa:"))
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Indonesia", "id")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("Auto-Detect", None)
        control_layout.addWidget(self.lang_combo)

        # Toggle Always On Top
        self.always_top_cb = QCheckBox("Pin On Top")
        self.always_top_cb.setObjectName("ToggleAlwaysOnTop")
        self.always_top_cb.stateChanged.connect(self._toggle_always_on_top)
        control_layout.addWidget(self.always_top_cb)

        control_layout.addStretch()

        # Start / Stop Button
        self.btn_start = QPushButton("▶ Mulai Meeting")
        self.btn_start.setObjectName("BtnStart")
        self.btn_start.clicked.connect(self._toggle_recording)
        control_layout.addWidget(self.btn_start)

        main_layout.addWidget(control_card)

        # --- 3. TRANSCRIPT DISPLAY AREA ---
        self.transcript_area = QTextEdit()
        self.transcript_area.setObjectName("TranscriptArea")
        self.transcript_area.setReadOnly(True)
        self.transcript_area.setPlaceholderText(
            "Transkrip meeting akan muncul di sini secara real-time...\n"
            "Pastikan speaker/audio meeting sedang menyala."
        )
        main_layout.addWidget(self.transcript_area)

        # --- 4. FOOTER ACTION BAR ---
        footer_layout = QHBoxLayout()

        self.btn_clear = QPushButton("🗑️ Bersihkan")
        self.btn_clear.setObjectName("BtnSecondary")
        self.btn_clear.clicked.connect(self._clear_transcript)

        self.btn_copy = QPushButton("📋 Salin Teks")
        self.btn_copy.setObjectName("BtnSecondary")
        self.btn_copy.clicked.connect(self._copy_transcript)

        self.btn_export = QPushButton("💾 Simpan TXT")
        self.btn_export.setObjectName("BtnSecondary")
        self.btn_export.clicked.connect(self._export_transcript)

        footer_layout.addWidget(self.btn_clear)
        footer_layout.addWidget(self.btn_copy)
        footer_layout.addWidget(self.btn_export)
        footer_layout.addStretch()

        main_layout.addLayout(footer_layout)

        # Set Global Theme QSS
        self.setStyleSheet(DARK_THEME_QSS)

    def _toggle_always_on_top(self, state):
        is_checked = (state == Qt.CheckState.Checked.value) or bool(state)
        flags = self.windowFlags()
        if is_checked:
            self.setWindowFlags(flags | Qt.WindowType.WindowStaysOnTopHint)
        else:
            self.setWindowFlags(flags & ~Qt.WindowType.WindowStaysOnTopHint)
        self.show()

    def _toggle_recording(self):
        if self.worker and self.worker.isRunning():
            # Hentikan perekaman
            self.btn_start.setEnabled(False)
            self.btn_start.setText("Menghentikan...")
            self.worker.stop_pipeline()
            self.worker = None
            self.btn_start.setText("▶ Mulai Meeting")
            self.btn_start.setObjectName("BtnStart")
            self.btn_start.setStyleSheet("")
            self.btn_start.setEnabled(True)
            self._update_status("IDLE", active=False)
            self.model_combo.setEnabled(True)
            self.lang_combo.setEnabled(True)
        else:
            # Mulai perekaman
            selected_model = self.model_combo.currentText()
            selected_lang = self.lang_combo.currentData()

            self.model_combo.setEnabled(False)
            self.lang_combo.setEnabled(False)
            self.btn_start.setText("⏹️ Hentikan")
            self.btn_start.setObjectName("BtnStop")
            self.btn_start.setStyleSheet("")

            self._update_status("MENYIAPKAN...", active=True)

            self.worker = PipelineWorker(
                model_size=self.model_combo.currentData(),
                language=selected_lang,
                device="auto"
            )
            self.worker.transcript_signal.connect(self._on_live_transcript)
            self.worker.word_signal.connect(self._on_word_stream)
            self.worker.status_signal.connect(self._on_status_change)
            self.worker.error_signal.connect(self._on_pipeline_error)
            self.worker.start()

    def _update_status(self, text: str, active: bool = False):
        self.status_badge.setText(text)
        self.status_badge.setProperty("active", active)
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _on_status_change(self, status: str):
        active = (status == "TRANSCRIBING REALTIME")
        self._update_status(status, active=active)

    def _on_live_transcript(self, event: LiveTranscriptEvent):
        # Baris final sudah di-handle oleh _on_word_stream via is_final.
        # Fungsi ini hanya dipakai sebagai log cadangan (on_word tidak aktif).
        pass

    def _on_word_stream(self, event: WordStreamEvent):
        """
        Dipanggil untuk setiap kata streaming dari Whisper.
        - is_final=False: tambah kata ke baris live abu-abu
        - is_final=True:  permanenkan baris menjadi teks putih timecoded
        """
        doc = self.transcript_area.document()

        if event.is_final:
            # Permanenkan baris live menjadi teks final putih + timestamp
            if self._live_words and self._live_chunk_id == event.chunk_id:
                final_text = "".join(self._live_words).strip()
                if final_text:
                    # Hapus baris live berdasarkan anchor yang tersimpan
                    if self._live_anchor >= 0:
                        cursor = self.transcript_area.textCursor()
                        cursor.setPosition(self._live_anchor)
                        cursor.movePosition(
                            cursor.MoveOperation.End,
                            cursor.MoveMode.KeepAnchor
                        )
                        cursor.removeSelectedText()
                        self.transcript_area.setTextCursor(cursor)

                    # Sisipkan baris final (tanpa div margin, pakai newline langsung)
                    cursor = self.transcript_area.textCursor()
                    cursor.movePosition(cursor.MoveOperation.End)
                    # Tambah newline pemisah jika dokumen tidak kosong
                    if doc.characterCount() > 1:
                        cursor.insertText("\n")
                    html_final = (
                        f"<span style='color:#38bdf8;font-weight:bold;'>[{event.timestamp_str}]</span> "
                        f"<span style='color:#a855f7;font-weight:bold;'>Speaker:</span> "
                        f"<span style='color:#f8fafc;'>{final_text}</span>"
                    )
                    cursor.insertHtml(html_final)
                    self.transcript_area.setTextCursor(cursor)

            # Reset state live row
            self._live_words = []
            self._live_chunk_id = -1
            self._live_anchor = -1

        else:
            # Tambah kata baru ke live row
            if event.chunk_id != self._live_chunk_id:
                # Chunk baru mulai — catat posisi anchor sebelum tambah baris
                self._live_chunk_id = event.chunk_id
                self._live_words = []
                # Geser ke akhir dokumen, catat posisi sebagai anchor baris live
                cursor = self.transcript_area.textCursor()
                cursor.movePosition(cursor.MoveOperation.End)
                # Tambah newline pemisah jika dokumen tidak kosong
                if doc.characterCount() > 1:
                    cursor.insertText("\n")
                self._live_anchor = cursor.position()
                self.transcript_area.setTextCursor(cursor)

            self._live_words.append(event.word)
            live_text = "".join(self._live_words).strip()

            # Hapus dari anchor sampai akhir, lalu tulis ulang teks live
            if self._live_anchor >= 0:
                cursor = self.transcript_area.textCursor()
                cursor.setPosition(self._live_anchor)
                cursor.movePosition(
                    cursor.MoveOperation.End,
                    cursor.MoveMode.KeepAnchor
                )
                cursor.removeSelectedText()

                html_live = (
                    f"<span style='color:#94a3b8;font-style:italic;'>"
                    f"<span style='color:#60a5fa;font-size:11px;'>⏺ live</span> "
                    f"{live_text}...</span>"
                )
                cursor.insertHtml(html_live)
                self.transcript_area.setTextCursor(cursor)

        # Auto scroll ke bawah
        scrollbar = self.transcript_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_pipeline_error(self, err_msg: str):
        QMessageBox.critical(self, "Pipeline Error", f"Terjadi kesalahan pada pipeline:\n{err_msg}")
        self._toggle_recording()

    def _clear_transcript(self):
        self.transcript_area.clear()

    def _copy_transcript(self):
        plain_text = self.transcript_area.toPlainText()
        if plain_text:
            QApplication.clipboard().setText(plain_text)
            QMessageBox.information(self, "Tersalin", "Transkrip berhasil disalin ke clipboard.")

    def _export_transcript(self):
        plain_text = self.transcript_area.toPlainText()
        if not plain_text:
            QMessageBox.warning(self, "Kosong", "Tidak ada transkrip untuk disimpan.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Simpan Transkrip Meeting", "transcript_meeting.txt", "Text Files (*.txt)"
        )
        if file_path:
            Path(file_path).write_text(plain_text, encoding="utf-8")
            QMessageBox.information(self, "Tersimpan", f"Transkrip berhasil disimpan ke:\n{file_path}")


def launch_ui():
    app = QApplication(sys.argv)
    window = TranscriberAppWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch_ui()
