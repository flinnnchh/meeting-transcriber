"""
Package capture for loopback & mic audio stream acquisition.
"""
from .loopback import record_to_file, LoopbackCapture, get_loopback_device

__all__ = ["record_to_file", "LoopbackCapture", "get_loopback_device"]
