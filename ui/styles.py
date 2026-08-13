"""
ui/styles.py
------------
QSS (Qt Style Sheet) styling untuk aplikasi Local Meeting Transcriber.
Desain dark glassmorphism modern dengan kontras tinggi & legibilitas tinggi.
"""

DARK_THEME_QSS = """
/* Main Window Background */
QMainWindow, QWidget#CentralWidget {
    background-color: #0f172a;
    color: #f8fafc;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
}

/* Header Panel */
QFrame#HeaderBar {
    background-color: #1e293b;
    border-bottom: 1px solid #334155;
    border-top-left-radius: 12px;
    border-top-right-radius: 12px;
}

QLabel#AppTitle {
    font-size: 16px;
    font-weight: 700;
    color: #38bdf8;
}

QLabel#StatusBadge {
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 12px;
    background-color: #334155;
    color: #94a3b8;
}

QLabel#StatusBadge[active="true"] {
    background-color: #065f46;
    color: #34d399;
}

/* Controls Box */
QFrame#ControlCard {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px;
}

QComboBox {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 13px;
    min-width: 90px;
}

QComboBox:hover {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

/* Primary Action Buttons */
QPushButton#BtnStart {
    background-color: #0284c7;
    color: #ffffff;
    font-weight: 600;
    font-size: 13px;
    border: none;
    border-radius: 6px;
    padding: 8px 18px;
}

QPushButton#BtnStart:hover {
    background-color: #0369a1;
}

QPushButton#BtnStop {
    background-color: #dc2626;
    color: #ffffff;
    font-weight: 600;
    font-size: 13px;
    border: none;
    border-radius: 6px;
    padding: 8px 18px;
}

QPushButton#BtnStop:hover {
    background-color: #b91c1c;
}

QPushButton#BtnSecondary {
    background-color: #334155;
    color: #e2e8f0;
    font-size: 12px;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 12px;
}

QPushButton#BtnSecondary:hover {
    background-color: #475569;
    color: #ffffff;
}

/* Toggle Always-On-Top Button */
QCheckBox#ToggleAlwaysOnTop {
    color: #cbd5e1;
    font-size: 12px;
    spacing: 6px;
}

QCheckBox#ToggleAlwaysOnTop::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0f172a;
}

QCheckBox#ToggleAlwaysOnTop::indicator:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
}

/* Transcript Display Feed */
QTextEdit#TranscriptArea {
    background-color: #020617;
    color: #f1f5f9;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 12px;
    font-size: 14px;
    line-height: 1.6;
    selection-background-color: #0369a1;
}

/* Scrollbar Styling */
QScrollBar:vertical {
    border: none;
    background-color: #0f172a;
    width: 8px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background-color: #334155;
    border-radius: 4px;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background-color: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
