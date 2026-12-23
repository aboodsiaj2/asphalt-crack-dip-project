"""Access to the CFD photos shipped in data/."""
from __future__ import annotations

from pathlib import Path

import cv2

from .pipeline import load_cfd_gt

ROOT = Path(__file__).resolve().parent.parent
IMAGES, MASKS = ROOT / "data" / "images", ROOT / "data" / "groundTruth"


def names() -> list[str]:
    """The 118 annotated photos, sorted."""
    return sorted(p.stem for p in IMAGES.glob("*.jpg"))


def split(all_names: list[str]) -> tuple[list[str], list[str]]:
    """Fixed development / test halves (alternate photos). Parameters are chosen
    on the development half only."""
    return all_names[0::2], all_names[1::2]


def load(name: str):
    return cv2.imread(str(IMAGES / f"{name}.jpg")), load_cfd_gt(str(MASKS / f"{name}.mat"))
