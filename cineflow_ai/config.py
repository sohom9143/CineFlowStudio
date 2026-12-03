"""Centralized configuration and VRAM management for Cineflow AI Studio."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Google Drive & Local Storage Paths
# ---------------------------------------------------------------------------
COLAB_DRIVE_ROOT = "/content/drive/MyDrive"
DEFAULT_BASE_DRIVE_DIR = f"{COLAB_DRIVE_ROOT}/Cineflow_AI"

# Allow overriding via environment variable; if not on Colab and Drive isn't
# mounted, callers can still inspect DEFAULT_BASE_DRIVE_DIR or use local fallback.
BASE_DRIVE_DIR: str = os.environ.get("CINEFLOW_BASE_DIR", DEFAULT_BASE_DRIVE_DIR)

CAST_DIR: str = os.path.join(BASE_DRIVE_DIR, "cast")
KEYFRAMES_DIR: str = os.path.join(BASE_DRIVE_DIR, "keyframes")
AUDIO_DIR: str = os.path.join(BASE_DRIVE_DIR, "audio")
RENDERS_DIR: str = os.path.join(BASE_DRIVE_DIR, "renders")
DATASETS_DIR: str = os.path.join(BASE_DRIVE_DIR, "datasets")

# ---------------------------------------------------------------------------
# Model Paths & Identifiers
# ---------------------------------------------------------------------------
# Configurable path to the existing 29GB LTX-2.3 FP8 model on Google Drive
LTX_MODEL_PATH: str = os.environ.get(
    "CINEFLOW_LTX_MODEL_PATH",
    f"{COLAB_DRIVE_ROOT}/models/ltx-2.3.safetensors",
)
LTX_REPO_ID: str = os.environ.get("CINEFLOW_LTX_REPO_ID", "Lightricks/LTX-Video")

# Keyframe / LoRA base models (T4 15GB VRAM friendly via 4-bit/8-bit quantization)
FLUX_MODEL_ID: str = os.environ.get(
    "CINEFLOW_FLUX_MODEL_ID", "black-forest-labs/FLUX.1-dev"
)
SDXL_MODEL_ID: str = os.environ.get(
    "CINEFLOW_SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0"
)

# Voice cloning / TTS models (Indian languages: Bengali, Hindi, Indian English)
INDICF5_MODEL_ID: str = os.environ.get("CINEFLOW_INDICF5_MODEL_ID", "ai4bharat/IndicF5")
CHATTERBOX_MODEL_ID: str = os.environ.get(
    "CINEFLOW_CHATTERBOX_MODEL_ID", "ResembleAI/chatterbox"
)
INDIC_PARLER_MODEL_ID: str = os.environ.get(
    "CINEFLOW_INDIC_PARLER_MODEL_ID", "ai4bharat/indic-parler-tts"
)

# ---------------------------------------------------------------------------
# Hardware & Precision Defaults (Google Colab Free Tier T4 - 15GB VRAM)
# ---------------------------------------------------------------------------
TARGET_VRAM_GB: float = 15.0
VOICE_SAMPLE_RATE: int = 24000
DEFAULT_TRAIN_RESOLUTION: int = 512
HIGHRES_TRAIN_RESOLUTION: int = 1024

TRAINING_PRESETS = {
    "Fast Test (500 steps)": {
        "max_train_steps": 500,
        "lora_rank": 16,
        "lora_alpha": 16,
        "learning_rate": 1e-4,
        "resolution": 512,
    },
    "Movie Quality (1000 steps)": {
        "max_train_steps": 1000,
        "lora_rank": 32,
        "lora_alpha": 32,
        "learning_rate": 8e-5,
        "resolution": 1024,
    },
}

SHOT_TYPES = [
    "Close-up on Speaker",
    "Over-the-Shoulder (OTS)",
    "Group Wide Shot",
]

SUPPORTED_LANGUAGES = [
    "Bengali",
    "Hindi",
    "Indian English",
]


def get_active_base_dir() -> str:
    """Return the configured Google Drive base directory, or a local fallback if Drive is unmounted."""
    if os.path.exists(COLAB_DRIVE_ROOT) or os.environ.get("CINEFLOW_BASE_DIR"):
        return BASE_DRIVE_DIR
    local_fallback = os.path.join(os.getcwd(), "Cineflow_AI_Data")
    return local_fallback


def get_paths() -> dict[str, str]:
    """Resolve and ensure all runtime directories exist."""
    base = get_active_base_dir()
    paths = {
        "base": base,
        "cast": os.path.join(base, "cast"),
        "keyframes": os.path.join(base, "keyframes"),
        "audio": os.path.join(base, "audio"),
        "renders": os.path.join(base, "renders"),
        "datasets": os.path.join(base, "datasets"),
    }
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return paths


def ensure_directories() -> None:
    """Create all Cineflow AI Studio directories if they do not exist."""
    get_paths()


def flush_vram(stage_name: Optional[str] = None) -> None:
    """Strictly release Python and CUDA VRAM allocations between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass
    gc.collect()
    if stage_name:
        print(f"[Cineflow VRAM] Flushed memory after stage: {stage_name}")
