"""The training target: Orion's ice-thickness image with per-hole values filled in across the foil."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

SIGMA_PX = 10.0
RADIUS_PX = 20.0
STRIDE = 5
NEAR_ZERO_NM = (-10.0, 10.0)


def _interpolate(values: np.ndarray, occupied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    field = gaussian_filter(values, sigma=SIGMA_PX, mode="nearest") / (gaussian_filter(occupied, sigma=SIGMA_PX, mode="nearest") + 1e-8)
    return field, distance_transform_edt(occupied == 0, sampling=(1.0, 1.0)) <= RADIUS_PX


def foil_filter(image: np.ndarray, holes: np.ndarray | None) -> np.ndarray:
    """Replace pixels within 20 px of a measured hole by the Gaussian interpolation of the hole values; elsewhere,
    smooth near-zero pixels the same way from a strided sample of themselves."""
    g = image.astype(np.float32, copy=False)
    height, width = g.shape
    values_a = np.zeros((height, width), dtype=np.float32)
    occupied_a = np.zeros((height, width), dtype=np.float32)
    if holes is not None and len(holes):
        points = np.asarray(holes, dtype=np.float32)
        xs = np.clip(np.round(points[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.round(points[:, 1]).astype(int), 0, height - 1)
        np.add.at(values_a, (ys, xs), points[:, 2])
        np.add.at(occupied_a, (ys, xs), 1.0)
    field_a, mask_a = _interpolate(values_a, occupied_a) if np.any(occupied_a) else (np.zeros_like(g), np.zeros_like(g, dtype=bool))
    selected = (g >= NEAR_ZERO_NM[0]) & (g <= NEAR_ZERO_NM[1])
    strided = np.zeros_like(selected)
    strided[::STRIDE, ::STRIDE] = selected[::STRIDE, ::STRIDE]
    values_b = np.where(strided, g, 0.0).astype(np.float32)
    field_b, mask_b = _interpolate(values_b, strided.astype(np.float32)) if np.any(strided) else (np.zeros_like(g), np.zeros_like(g, dtype=bool))
    out = g.copy()
    out[mask_a] = field_a[mask_a]
    only_b = ~mask_a & mask_b
    out[only_b] = field_b[only_b]
    return out


def read_hole_table(path: str | Path) -> np.ndarray:
    """X, Y (Orion image pixels) and ``ice_from_I0/I`` (nm) of an Orion ``*_inference.csv``."""
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(text.splitlines(), dialect=csv.Sniffer().sniff(text.splitlines()[0])))
    if not rows:
        return np.zeros((0, 3), dtype=np.float32)
    return np.array([[float(r["X"]), float(r["Y"]), float(r["ice_from_I0/I"])] for r in rows], dtype=np.float32)


@dataclass(frozen=True)
class ThicknessTile:
    working_nm: np.ndarray
    working_support: np.ndarray


def load_thickness_tile(thickness_path: str | Path, table_path: str | Path | None, working_shape_yx: tuple[int, int]) -> ThicknessTile:
    """Foil-filtered Orion thickness of one tile, oriented like the MRC and area-resized to the working grid."""
    holes = read_hole_table(table_path) if table_path is not None and Path(table_path).exists() else None
    oriented = np.fliplr(np.rot90(foil_filter(np.load(thickness_path).astype(np.float32), holes), 1))
    finite = np.isfinite(oriented)
    height, width = working_shape_yx
    working = cv2.resize(np.where(finite, oriented, 0.0).astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    coverage = cv2.resize(finite.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    support = coverage > 0.999
    return ThicknessTile(np.where(support, working / np.maximum(coverage, 1e-6), np.nan).astype(np.float32), support)
