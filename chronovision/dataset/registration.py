"""Per-square camera-to-EM registration from the bar edges of the square opening.

Each side of the opening is located as the median, along the side, of the first half-level crossing from bar to
opening, in the camera mean and in the raw EM.  Per axis, the shift is the difference of the opening centres when
both sides are found, a single side corrected by the recording's median width difference when only one is, and
zero (the global transform) otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SEARCH_PX = 16
MIN_ROWS_FRACTION = 0.4
MAX_SIDE_SPREAD_PX = 3.0
MIN_STEP_FRACTION = 0.35
MIN_SQUARES_FOR_WIDTH = 10


@dataclass(frozen=True)
class SideEdges:
    left: float | None
    right: float | None
    top: float | None
    bottom: float | None


@dataclass(frozen=True)
class SquareShift:
    dx: float
    dy: float
    method_x: str
    method_y: str

    @property
    def applied(self) -> bool:
        return self.method_x != "global" or self.method_y != "global"


def _profiles(image: np.ndarray, valid: np.ndarray, side: int, context: int, which: str):
    lo, hi = context + int(0.15 * side), context + side - int(0.15 * side)
    offsets = np.arange(-min(SEARCH_PX, context - 1), SEARCH_PX + 1)
    if which == "left":
        cols = context + offsets
        return image[lo:hi][:, cols], valid[lo:hi][:, cols], offsets
    if which == "right":
        cols = context + side - 1 - offsets
        return image[lo:hi][:, cols], valid[lo:hi][:, cols], offsets
    rows = context + offsets if which == "top" else context + side - 1 - offsets
    return image[rows][:, lo:hi].T, valid[rows][:, lo:hi].T, offsets


def side_edges(image: np.ndarray, valid: np.ndarray, side: int, context: int, smooth: float = 1.0) -> SideEdges:
    """Opening boundary per side (crop coordinates of the dark bar to bright opening step), None where unclear."""
    blurred = cv2.GaussianBlur(np.where(valid, image, 0.0).astype(np.float32), (0, 0), smooth)
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), smooth)
    image = np.where(weight > 0.5, blurred / np.maximum(weight, 1e-6), 0.0)
    valid = weight > 0.5
    contrast = float(np.percentile(image[valid], 90) - np.percentile(image[valid], 10)) if valid.any() else 0.0
    results = {}
    for which in ("left", "right", "top", "bottom"):
        profiles, ok, offsets = _profiles(image, valid, side, context, which)
        usable = ok.all(axis=1)
        results[which] = None
        if usable.mean() < MIN_ROWS_FRACTION:
            continue
        positions = []
        for row in profiles[usable]:
            bar, opening = np.percentile(row, 10), np.percentile(row, 90)
            if opening - bar < MIN_STEP_FRACTION * contrast:
                continue
            level = 0.5 * (bar + opening)
            crossing = np.flatnonzero((row[:-1] < level) & (row[1:] >= level))
            if crossing.size:
                k = crossing[0]
                positions.append(offsets[k] + (level - row[k]) / max(row[k + 1] - row[k], 1e-6))
        if len(positions) < MIN_ROWS_FRACTION * len(profiles):
            continue
        positions = np.asarray(positions)
        median = float(np.median(positions))
        if 1.48 * float(np.median(np.abs(positions - median))) <= MAX_SIDE_SPREAD_PX:
            results[which] = median
    def near(value):
        return None if value is None else context + value

    def far(value):
        return None if value is None else context + side - 1 - value

    return SideEdges(near(results["left"]), far(results["right"]), near(results["top"]), far(results["bottom"]))


def mean_camera(crops: np.ndarray, valid: np.ndarray, min_count: int = 3) -> tuple[np.ndarray, np.ndarray]:
    total = (crops.astype(np.float64) * valid).sum(axis=0)
    count = valid.sum(axis=0)
    return np.where(count >= min_count, total / np.maximum(count, 1), 0.0).astype(np.float32), count >= min_count


def width_difference(pairs: list[tuple[SideEdges, SideEdges]]) -> tuple[float, float]:
    """Recording median of EM minus camera opening width per axis."""
    dx = [(em.right - em.left) - (cam.right - cam.left) for cam, em in pairs if None not in (cam.left, cam.right, em.left, em.right)]
    dy = [(em.bottom - em.top) - (cam.bottom - cam.top) for cam, em in pairs if None not in (cam.top, cam.bottom, em.top, em.bottom)]
    return (float(np.median(dx)) if len(dx) >= MIN_SQUARES_FOR_WIDTH else 0.0), (float(np.median(dy)) if len(dy) >= MIN_SQUARES_FOR_WIDTH else 0.0)


def _axis(cam_lo, cam_hi, em_lo, em_hi, width, names):
    if None not in (cam_lo, cam_hi, em_lo, em_hi):
        return 0.5 * (em_lo + em_hi) - 0.5 * (cam_lo + cam_hi), "both sides"
    if cam_lo is not None and em_lo is not None:
        return em_lo - cam_lo + 0.5 * width, names[0]
    if cam_hi is not None and em_hi is not None:
        return em_hi - cam_hi - 0.5 * width, names[1]
    return 0.0, "global"


def square_shift(camera: SideEdges, em: SideEdges, widths: tuple[float, float]) -> SquareShift:
    dx, method_x = _axis(camera.left, camera.right, em.left, em.right, widths[0], ("left side", "right side"))
    dy, method_y = _axis(camera.top, camera.bottom, em.top, em.bottom, widths[1], ("top side", "bottom side"))
    return SquareShift(float(dx), float(dy), method_x, method_y)


def shift_matrix(dx: float, dy: float) -> np.ndarray:
    """Pre-multiplied onto a plane -> crop matrix, the crop samples at ``u + (dx, dy)``."""
    return np.asarray([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]])
