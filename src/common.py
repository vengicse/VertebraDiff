"""Shared paths, constants and helpers for the VertebraDiff vertebral-fracture pipeline."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("VD_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
OUT = ROOT / "outputs"
FIG = ROOT / "paper" / "figures"
for p in (RAW, PROC, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

NUM_WORKERS = int(os.environ.get("VD_WORKERS", 4))
IMG = 64                      # patch size fed to diffusion model and classifier
N_GRADES = 4                  # Genant 0 (healthy), 1 mild, 2 moderate, 3 severe
GRADE_NAMES = ["G0 healthy", "G1 mild", "G2 moderate", "G3 severe"]
LEVELS = {i + 8: f"T{i + 1}" for i in range(12)} | {i + 20: f"L{i + 1}" for i in range(6)}
HU_WIN = (-250.0, 1250.0)


def level_region(label: int) -> int:
    """0 = upper thoracic (T1-T6), 1 = lower thoracic (T7-T12), 2 = lumbar (L1-L6)."""
    if 8 <= label <= 13:
        return 0
    if 14 <= label <= 19:
        return 1
    return 2


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_dataset():
    """Returns X (N,3,64,64) float32 in [-1,1] and the metadata DataFrame."""
    import pandas as pd
    X = np.load(PROC / "patches.npy").astype(np.float32)
    meta = pd.read_csv(PROC / "meta.csv")
    return X, meta


def load_masks():
    """Anatomy masks M (N,2,64,64) float32 in {0,1}: channel 0 = target vertebra, 1 = neighbouring vertebrae,
    both on the mid-sagittal slice through the target-vertebra centroid."""
    return np.load(PROC / "masks.npy").astype(np.float32)


def is_smoke():
    f = PROC / "SMOKE_DATA"
    return f.exists()
