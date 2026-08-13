"""
Package stt for Speech-To-Text transcription using faster-whisper.
"""
from .transcriber import WhisperTranscriber, TranscriptionResult

__all__ = [
    "WhisperTranscriber",
    "TranscriptionResult",
]
