"""Paths and runtime knobs. All paths derive from the project root."""
from __future__ import annotations

import os
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]   # DATA3888-image-13/
APP_ROOT = PROJECT_ROOT / "app"
DATA_ROOT = PROJECT_ROOT / "Data"
SAVED_MODELS_ROOT = PROJECT_ROOT / "saved_models"
RESULTS_ROOT = PROJECT_ROOT / "results"
DEMO_IMAGES_ROOT = APP_ROOT / "assets" / "demo_images"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 224

# Show a warning when confidence drops below this. Tune with ECE later.
LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("APP_LOW_CONF", "0.50"))
