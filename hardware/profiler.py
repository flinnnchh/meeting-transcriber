"""
hardware/profiler.py
--------------------
Auto-deteksi spesifikasi hardware pengguna dan merekomendasikan konfigurasi
Whisper yang paling optimal: model size, beam_size, compute_type, cpu_threads.

Tier Hardware:
  🔴 CPU-Low  : CPU only, RAM < 4 GB         → tiny,  beam=1, int8
  🟡 CPU-Mid  : CPU only, RAM 4–8 GB, ≥4 core → base,  beam=1, int8
  🟢 CPU-High : CPU only, RAM > 8 GB, ≥8 core → small, beam=1, int8
  🔵 GPU-Low  : CUDA, VRAM 2–4 GB            → small, beam=3, float16
  ⭐ GPU-High : CUDA, VRAM > 4 GB            → medium,beam=5, float16
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    """Profil hardware yang terdeteksi pada sistem pengguna."""
    has_cuda: bool
    gpu_name: Optional[str]
    vram_gb: float            # 0.0 jika tidak ada GPU
    cpu_count: int            # Jumlah logical CPU cores
    ram_gb: float             # Total RAM sistem
    tier: str                 # 'CPU-Low', 'CPU-Mid', 'CPU-High', 'GPU-Low', 'GPU-High'
    tier_emoji: str


@dataclass
class RecommendedConfig:
    """Konfigurasi Whisper yang direkomendasikan berdasarkan hardware."""
    model_size: str
    device: str               # 'cpu' atau 'cuda'
    compute_type: str         # 'int8', 'float16', 'float32'
    beam_size: int
    cpu_threads: int
    reason: str               # Penjelasan singkat alasan pemilihan konfigurasi


# ---------------------------------------------------------------------------
# Fungsi Deteksi
# ---------------------------------------------------------------------------

def _get_cuda_info() -> tuple[bool, Optional[str], float]:
    """Cek ketersediaan CUDA dan VRAM GPU (dalam GB)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False, None, 0.0

        gpu_name = torch.cuda.get_device_name(0)
        vram_bytes = torch.cuda.get_device_properties(0).total_memory
        vram_gb = vram_bytes / (1024 ** 3)
        return True, gpu_name, vram_gb
    except Exception:
        return False, None, 0.0


def _get_ram_gb() -> float:
    """Baca total RAM sistem dalam GB."""
    try:
        import psutil
        mem = psutil.virtual_memory()
        return mem.total / (1024 ** 3)
    except ImportError:
        # Fallback jika psutil belum terinstall: baca dari os (Windows)
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulong = ctypes.c_ulong

            class MEMORYSTATUS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", c_ulong),
                    ("dwMemoryLoad", c_ulong),
                    ("dwTotalPhys", c_ulong),
                    ("dwAvailPhys", c_ulong),
                    ("dwTotalPageFile", c_ulong),
                    ("dwAvailPageFile", c_ulong),
                    ("dwTotalVirtual", c_ulong),
                    ("dwAvailVirtual", c_ulong),
                ]

            memstatus = MEMORYSTATUS()
            memstatus.dwLength = ctypes.sizeof(MEMORYSTATUS)
            kernel32.GlobalMemoryStatus(ctypes.byref(memstatus))
            return memstatus.dwTotalPhys / (1024 ** 3)
        except Exception:
            return 4.0  # Asumsi aman jika tidak bisa baca RAM


def _determine_tier(
    has_cuda: bool,
    vram_gb: float,
    cpu_count: int,
    ram_gb: float,
) -> tuple[str, str]:
    """Tentukan tier hardware berdasarkan profil yang dideteksi."""
    if has_cuda:
        if vram_gb > 4.0:
            return "GPU-High", "⭐"
        else:
            return "GPU-Low", "🔵"
    else:
        if ram_gb > 8.0 and cpu_count >= 8:
            return "CPU-High", "🟢"
        elif ram_gb >= 4.0 and cpu_count >= 4:
            return "CPU-Mid", "🟡"
        else:
            return "CPU-Low", "🔴"


def _build_config(tier: str, cpu_count: int) -> RecommendedConfig:
    """Bangun konfigurasi Whisper berdasarkan tier hardware."""
    # Tentukan jumlah thread CPU optimal (minimal 1, maksimal semua core)
    optimal_threads = max(1, min(cpu_count, os.cpu_count() or 4))

    tier_configs = {
        "CPU-Low": RecommendedConfig(
            model_size="tiny",
            device="cpu",
            compute_type="int8",
            beam_size=1,
            cpu_threads=max(1, optimal_threads // 2),
            reason="CPU-only + RAM rendah: tiny + greedy search untuk performa maksimal",
        ),
        "CPU-Mid": RecommendedConfig(
            model_size="base",
            device="cpu",
            compute_type="int8",
            beam_size=1,
            cpu_threads=optimal_threads,
            reason="CPU-only + RAM cukup: base + greedy search untuk keseimbangan akurasi/kecepatan",
        ),
        "CPU-High": RecommendedConfig(
            model_size="small",
            device="cpu",
            compute_type="int8",
            beam_size=1,
            cpu_threads=optimal_threads,
            reason="CPU bertenaga + RAM besar: small + greedy search untuk akurasi lebih tinggi",
        ),
        "GPU-Low": RecommendedConfig(
            model_size="small",
            device="cuda",
            compute_type="float16",
            beam_size=3,
            cpu_threads=2,
            reason="GPU VRAM 2–4 GB: small + float16 untuk inferensi GPU yang cepat dan akurat",
        ),
        "GPU-High": RecommendedConfig(
            model_size="medium",
            device="cuda",
            compute_type="float16",
            beam_size=5,
            cpu_threads=2,
            reason="GPU VRAM >4 GB: medium + float16 untuk akurasi maksimal dengan GPU bertenaga",
        ),
    }

    return tier_configs[tier]


# ---------------------------------------------------------------------------
# Fungsi Publik Utama
# ---------------------------------------------------------------------------

def detect_hardware() -> tuple[HardwareProfile, RecommendedConfig]:
    """
    Deteksi hardware sistem dan kembalikan profil beserta konfigurasi Whisper optimal.

    Returns:
        (HardwareProfile, RecommendedConfig)

    Contoh penggunaan:
        profile, config = detect_hardware()
        print(f"Tier: {profile.tier_emoji} {profile.tier}")
        print(f"Model: {config.model_size}, beam_size={config.beam_size}")
    """
    has_cuda, gpu_name, vram_gb = _get_cuda_info()
    cpu_count = os.cpu_count() or 2
    ram_gb = _get_ram_gb()

    tier, tier_emoji = _determine_tier(has_cuda, vram_gb, cpu_count, ram_gb)

    profile = HardwareProfile(
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        tier=tier,
        tier_emoji=tier_emoji,
    )

    config = _build_config(tier, cpu_count)

    _print_detection_report(profile, config)

    return profile, config


def _print_detection_report(profile: HardwareProfile, config: RecommendedConfig):
    """Cetak laporan deteksi hardware ke console."""
    sep = "=" * 58
    print(sep)
    print("     HARDWARE AUTO-DETECTION REPORT")
    print(sep)
    if profile.has_cuda:
        print(f"  GPU  : {profile.gpu_name}")
        print(f"  VRAM : {profile.vram_gb:.1f} GB")
    else:
        print("  GPU  : Tidak terdeteksi (mode CPU)")
    print(f"  CPU  : {profile.cpu_count} core(s)")
    print(f"  RAM  : {profile.ram_gb:.1f} GB")
    print(f"  Tier : {profile.tier_emoji}  {profile.tier}")
    print(sep)
    print(f"  Model      : {config.model_size}")
    print(f"  Device     : {config.device}")
    print(f"  Compute    : {config.compute_type}")
    print(f"  Beam Size  : {config.beam_size}")
    print(f"  CPU Threads: {config.cpu_threads}")
    print(f"  Alasan     : {config.reason}")
    print(sep + "\n")
