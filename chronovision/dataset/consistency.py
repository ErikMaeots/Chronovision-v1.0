"""Camera-vs-EM consistency: mask target pixels where the grid changed between the recording and EM imaging.

Contamination (EM flat black where the camera saw light) and foil broken after the recording (EM flat vacuum where
the camera saw foil) are masked.  Squares whose camera image shows a liquid surface-tension pattern are exempt from
the contamination mask: that liquid became the thick ice seen in EM.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BLACK_REL = 0.05
VACUUM_REL = 0.85
BLACK_TEXTURE = 0.01
VACUUM_TEXTURE = 0.05
TEXTURE_WINDOW_UM = 2.0
SAMPLES_PER_CROP_PX = 8
BAR_BAND_PX = 4
MIN_PATCH_PX = 12
LIQUID_PATTERN_MIN = 0.12
LIQUID_EXEMPTION_EM_BLACK = 0.85
LIQUID_PATTERN_STRONG = 0.45
LIQUID_SYMMETRY_MIN = 0.75


@dataclass(frozen=True)
class CameraLevels:
    bar: float
    foil: float
    empty: float

    @property
    def sees_light(self) -> float:
        return 0.5 * (self.bar + self.foil)

    @property
    def sees_vacuum(self) -> float:
        return 0.5 * (self.foil + self.empty)


def vacuum_level(raw_tile: np.ndarray) -> float:
    return float(np.percentile(raw_tile, 99.5))


def em_class_fractions(raw_tile: np.ndarray, vacuum: float, crop_to_raw: np.ndarray, size: int, pixel_size_m: float):
    """Per crop pixel: fractions of flat-black, flat-vacuum and inside-tile EM samples, and the mean I / vacuum."""
    samples = SAMPLES_PER_CROP_PX
    fine = size * samples
    to_crop = np.asarray([[1.0 / samples, 0.0, 0.5 / samples - 0.5], [0.0, 1.0 / samples, 0.5 / samples - 0.5], [0.0, 0.0, 1.0]])
    fine_to_raw = crop_to_raw @ to_crop
    image = cv2.warpPerspective(raw_tile.astype(np.float32), fine_to_raw, (fine, fine), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=np.nan)
    inside = np.isfinite(image)
    rel = np.where(inside, image, 0.0) / vacuum
    window = max(3, int(round(TEXTURE_WINDOW_UM * 1e-6 / (pixel_size_m * float(np.hypot(*fine_to_raw[:2, 0])))))) | 1
    mean = cv2.blur(rel, (window, window))
    texture = np.sqrt(np.maximum(cv2.blur(rel * rel, (window, window)) - mean * mean, 0.0))
    black = inside & (rel <= BLACK_REL) & (texture < BLACK_TEXTURE)
    vacuum_flat = inside & (rel >= VACUUM_REL) & (texture < VACUUM_TEXTURE)

    def area(mask):
        return cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

    return area(black), area(vacuum_flat), area(inside), area(rel)


def interior_mask(size: int, side: int, context: int, inset: int = 0) -> np.ndarray:
    mask = np.zeros((size, size), bool)
    mask[context + inset : context + side - inset, context + inset : context + side - inset] = True
    return mask


def camera_levels(camera_means, camera_seen, black_fractions, vacuum_fractions, side: int, context: int) -> CameraLevels:
    """Recording-level camera brightness of bars, foil and empty holes."""
    size = camera_means[0].shape[0]
    ring = ~interior_mask(size, side, context)
    inner = interior_mask(size, side, context, BAR_BAND_PX)
    bars, foil, everything = [], [], []
    for camera, seen, black, vacuum in zip(camera_means, camera_seen, black_fractions, vacuum_fractions):
        bars.append(camera[ring & seen & (black >= 0.5)])
        foil.append(camera[inner & seen & (black < 0.5) & (vacuum < 0.5)])
        everything.append(camera[seen])
    foil_level = float(np.median(np.concatenate(foil)))
    empty = max(float(np.percentile(np.concatenate(everything), 99.9)), 3.0 * foil_level)
    return CameraLevels(float(np.median(np.concatenate(bars))), foil_level, empty)


def _symmetrised(camera_mean: np.ndarray, camera_seen: np.ndarray, side: int, context: int, inset: int = 6):
    core = (slice(context + inset, context + side - inset),) * 2
    image = cv2.GaussianBlur(camera_mean.astype(np.float32), (0, 0), 1.0)[core]
    seen = camera_seen[core]
    views = [np.rot90(image, k) for k in range(4)] + [np.rot90(image.T, k) for k in range(4)]
    common = np.logical_and.reduce([np.rot90(seen, k) for k in range(4)] + [np.rot90(seen.T, k) for k in range(4)])
    if common.mean() < 0.3:
        return None
    return image[common], np.mean(views, axis=0)[common]


def _keep_patches(mask: np.ndarray, min_area: int = MIN_PATCH_PX) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


@dataclass(frozen=True)
class Consistency:
    contamination: np.ndarray
    broken_after: np.ndarray
    liquid_pattern: bool

    @property
    def usable(self) -> np.ndarray:
        return ~(self.contamination | self.broken_after)


def consistency(camera_mean: np.ndarray, camera_seen: np.ndarray, black: np.ndarray, vacuum_flat: np.ndarray, side: int, context: int,
                levels: CameraLevels) -> Consistency:
    size = camera_mean.shape[0]
    inner = interior_mask(size, side, context)
    away_from_bars = interior_mask(size, side, context, BAR_BAND_PX)
    black_interior = (black >= 0.5) & inner & camera_seen
    em_vacuum = (vacuum_flat >= 0.5) & inner & camera_seen
    light = camera_mean > levels.sees_light
    seeds = _keep_patches(black_interior & away_from_bars & light)
    grow = cv2.dilate(seeds.astype(np.uint8), np.ones((2 * BAR_BAND_PX + 1,) * 2, np.uint8)) > 0
    contamination = seeds | (grow & black_interior & light)
    parts = _symmetrised(camera_mean, camera_seen, side, context)
    score = float("nan") if parts is None else float(parts[1].std() / max(np.median(parts[1]), 1e-6))
    symmetry = float("nan") if parts is None else float(parts[1].var() / max(parts[0].var(), 1e-9))
    seen_inner = inner & camera_seen
    em_black_fraction = float(black_interior[seen_inner].mean()) if seen_inner.any() else 0.0
    strong = bool(np.isfinite(score) and score >= LIQUID_PATTERN_STRONG and symmetry >= LIQUID_SYMMETRY_MIN)
    pattern = strong or bool(np.isfinite(score) and score >= LIQUID_PATTERN_MIN and em_black_fraction >= LIQUID_EXEMPTION_EM_BLACK)
    liquid = pattern and (bool(contamination.any()) or em_black_fraction >= LIQUID_EXEMPTION_EM_BLACK)
    if liquid:
        contamination = np.zeros_like(contamination)
    return Consistency(contamination, _keep_patches(em_vacuum & ~(camera_mean > levels.sees_vacuum)), liquid)
