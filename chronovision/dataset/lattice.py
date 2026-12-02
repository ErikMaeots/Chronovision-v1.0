"""Grid-square lattices: centre detection, integer indexing and lattice-to-lattice transforms."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

PLAUSIBLE_PITCH_PX = (80.0, 130.0)


@dataclass(frozen=True)
class LatticeFit:
    origin: np.ndarray
    basis: np.ndarray  # columns: the two lattice vectors
    indices: np.ndarray
    points: np.ndarray
    residuals: np.ndarray
    inlier: np.ndarray

    @property
    def pitch(self) -> float:
        return float(np.linalg.norm(self.basis, axis=0).mean())

    def summary(self) -> dict:
        r = np.hypot(*self.residuals[self.inlier].T)
        return {"origin_xy": self.origin.tolist(), "basis_columns_xy": self.basis.tolist(), "detected": int(len(self.points)),
                "indexed": int(self.inlier.sum()), "residual_rms_px": float(np.sqrt((r**2).mean())), "residual_max_px": float(r.max())}


def autocorrelation_pitch(image: np.ndarray, valid: np.ndarray, low: float = 60.0, high: float = 200.0) -> float:
    height, width = image.shape
    size = min(1024, height, width)
    y0, x0 = (height - size) // 2, (width - size) // 2
    crop = np.where(valid, image, 0.0)[y0 : y0 + size, x0 : x0 + size].astype(np.float64)
    crop -= crop.mean()
    crop *= np.outer(np.hanning(size), np.hanning(size))
    spectrum = np.fft.fft2(crop)
    correlation = np.fft.fftshift(np.real(np.fft.ifft2(spectrum * np.conj(spectrum))))
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(yy - size // 2, xx - size // 2)
    peak = np.unravel_index(np.argmax(np.where((radius > low) & (radius < high), correlation, -np.inf)), correlation.shape)
    return float(radius[peak])


def robust_pitch(image: np.ndarray, valid: np.ndarray) -> float:
    """Autocorrelation pitch, retried on the log image when implausible (a bright background can pick the diagonal)."""
    for candidate in (image, np.log1p(np.clip(image, 0.0, None))):
        pitch = autocorrelation_pitch(candidate, valid)
        if PLAUSIBLE_PITCH_PX[0] <= pitch <= PLAUSIBLE_PITCH_PX[1]:
            return pitch
    raise ValueError(f"no plausible grid pitch found (last estimate {pitch:.1f} px)")


def detect_square_centers(image: np.ndarray, valid: np.ndarray, pitch: float, log: bool = False) -> np.ndarray:
    """Centroids of whole, square openings brighter than their surroundings."""
    values = np.where(valid, image, 0.0).astype(np.float32)
    if log:
        values = np.log1p(np.clip(values, 0.0, None))
    values = cv2.GaussianBlur(values, (0, 0), 2.0)
    window = int(round(2.0 * pitch)) | 1
    weight = valid.astype(np.float32)
    box = (window, window)
    local = cv2.boxFilter(values * weight, -1, box, normalize=False) / np.maximum(cv2.boxFilter(weight, -1, box, normalize=False), 1.0)
    kernel = max(3, int(pitch * 0.08)) | 1
    foreground = cv2.morphologyEx(((values > local) & valid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(foreground, 8)
    centers = []
    for label in range(1, count):
        x0, y0, box_w, box_h, area = stats[label]
        if not 0.25 * pitch**2 <= area <= 0.85 * pitch**2:
            continue
        ys, xs = np.nonzero(labels[y0 : y0 + box_h, x0 : x0 + box_w] == label)
        side_a, side_b = cv2.minAreaRect(np.column_stack([xs + x0, ys + y0]).astype(np.float32))[1]
        short, long = min(side_a, side_b), max(side_a, side_b)
        if short < 0.5 * pitch or long > 0.95 * pitch or long / max(short, 1.0) > 1.3 or area / (side_a * side_b) < 0.80:
            continue
        if not valid[max(0, y0 - 3) : y0 + box_h + 3, max(0, x0 - 3) : x0 + box_w + 3].all():
            continue
        centers.append(centroids[label])
    return np.asarray(centers, dtype=np.float64).reshape(-1, 2)


def _basis_from_neighbours(points: np.ndarray, pitch: float) -> np.ndarray:
    differences = points[None, :, :] - points[:, None, :]
    lengths = np.hypot(differences[..., 0], differences[..., 1])
    vectors = differences[(lengths > 0.75 * pitch) & (lengths < 1.25 * pitch)]
    angles = np.mod(np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])), 180.0)
    histogram, edges = np.histogram(angles, bins=180, range=(0.0, 180.0))
    first = edges[np.argmax(histogram)] + 0.5
    basis = []
    for target in (first, first + 90.0):
        near = np.abs((angles - target + 90.0) % 180.0 - 90.0) < 15.0
        direction = np.array([np.cos(np.radians(target)), np.sin(np.radians(target))])
        chosen = vectors[near]
        chosen = np.where((chosen @ direction < 0.0)[:, None], -chosen, chosen)
        basis.append(np.median(chosen, axis=0))
    return np.column_stack(basis)


def index_lattice(points: np.ndarray, pitch: float) -> LatticeFit:
    """Integer lattice indices, fitted outward from the centre of the detections."""
    basis = _basis_from_neighbours(points, pitch)
    seed = points[np.argmin(np.hypot(*(points - points.mean(axis=0)).T))]
    origin = seed.copy()
    for radius in (2.5, 4, 6, 9, 13, 18, 25, 40):
        fractional = np.linalg.solve(basis, (points - origin).T).T
        indices = np.rint(fractional)
        keep = (np.hypot(*(points - seed).T) <= radius * pitch) & (np.hypot(*(fractional - indices).T) < 0.25)
        coefficients, *_ = np.linalg.lstsq(np.column_stack([np.ones(keep.sum()), indices[keep]]), points[keep], rcond=None)
        origin, basis = coefficients[0], coefficients[1:].T
    indices = np.rint(np.linalg.solve(basis, (points - origin).T).T).astype(int)
    for _ in range(2):
        residuals = points - (origin + indices @ basis.T)
        inlier = np.hypot(*residuals.T) < 0.15 * pitch
        coefficients, *_ = np.linalg.lstsq(np.column_stack([np.ones(inlier.sum()), indices[inlier]]), points[inlier], rcond=None)
        origin, basis = coefficients[0], coefficients[1:].T
    residuals = points - (origin + indices @ basis.T)
    inlier = np.hypot(*residuals.T) < 0.15 * pitch
    occupancy = Counter(tuple(index) for index, ok in zip(indices, inlier) if ok)
    inlier &= np.array([occupancy[tuple(index)] == 1 for index in indices])
    return LatticeFit(origin, basis, indices, points, residuals, inlier)


def lattice_affine(camera: LatticeFit, atlas: LatticeFit, correspondence: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Affine map taking camera lattice site ``k`` to atlas site ``correspondence @ k + offset``."""
    linear = atlas.basis @ correspondence @ np.linalg.inv(camera.basis)
    translation = atlas.origin + atlas.basis @ offset - linear @ camera.origin
    return np.vstack([np.column_stack([linear, translation]), [0.0, 0.0, 1.0]])


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(points)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def fit_affine(source: np.ndarray, target: np.ndarray, rejection_sigma: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([source, np.ones(len(source))])
    keep = np.ones(len(source), dtype=bool)
    for _ in range(5):
        coefficients, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        residuals = np.hypot(*(design @ coefficients - target).T)
        updated = residuals < rejection_sigma * np.sqrt((residuals[keep] ** 2).mean())
        if (updated == keep).all():
            break
        keep = updated
    return np.vstack([coefficients.T, [0.0, 0.0, 1.0]]), residuals, keep
