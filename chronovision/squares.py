"""Grid squares: detection on a mean projection, crop geometry and frame selection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .canvas import Canvas

CONTEXT_PX = 10
MODEL_SIZE = 128
DETECTOR_DIVISOR = 8.0
MIN_INTERIOR_VALID = 0.60
MIN_MOTION_PX = 8.0
MAX_SPEED_PX = 40.0


@dataclass(frozen=True)
class SquareGeometry:
    """One grid square: its quad on a reference plane (stabilised canvas or atlas) and the plane -> crop homography."""

    square_id: int
    cell: tuple[int, int]
    side: int
    quad: np.ndarray
    to_crop: np.ndarray
    tile: int = -1
    tile_coverage: float = 1.0

    @property
    def expanded(self) -> int:
        return self.side + 2 * CONTEXT_PX

    @property
    def model_offset(self) -> int:
        """Offset of the expanded crop on the model input."""
        return (MODEL_SIZE - self.expanded) // 2


def quad_side(quad: np.ndarray) -> float:
    return 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[0]))


def _canonicalize_angle(theta: float) -> float:
    """Lattice angle folded into (-45, 45] degrees."""
    theta = ((theta + np.pi / 2) % np.pi) - np.pi / 2
    if theta > np.pi / 4:
        theta -= np.pi / 2
    if theta <= -np.pi / 4:
        theta += np.pi / 2
    return float(theta)


def _convex_hull(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) <= 1:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(origin, left, right) -> float:
        return float((left[0] - origin[0]) * (right[1] - origin[1]) - (left[1] - origin[1]) * (right[0] - origin[0]))

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(np.asarray(lower[-2]), np.asarray(lower[-1]), point) <= 0:
            lower.pop()
        lower.append((float(point[0]), float(point[1])))
    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(np.asarray(upper[-2]), np.asarray(upper[-1]), point) <= 0:
            upper.pop()
        upper.append((float(point[0]), float(point[1])))
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float32)


def _minimum_area_angle(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    hull = _convex_hull(points)
    if len(hull) < 2:
        return 0.0
    best_area, best_theta = math.inf, 0.0
    for index in range(len(hull)):
        dx, dy = hull[(index + 1) % len(hull)] - hull[index]
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            continue
        ux, uy = dx / length, dy / length
        u = hull[:, 0] * ux + hull[:, 1] * uy
        v = hull[:, 0] * -uy + hull[:, 1] * ux
        width, height = float(np.ptp(u)), float(np.ptp(v))
        theta = math.atan2(float(uy), float(ux))
        if height > width:
            theta += np.pi / 2
        if width * height < best_area:
            best_area, best_theta = width * height, theta
    return float(((best_theta + np.pi / 2) % np.pi) - np.pi / 2)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return 0.0
    if np.all(weights == 0):
        return float(np.median(values))
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1] + 1e-9
    return float(values[order][np.argmax(cumulative >= 0.5)])


def find_grid_squares(image: np.ndarray, threshold: float = 20.0, min_pixels: int = 300, max_pixels: int = 8000) -> tuple[np.ndarray, list]:
    """Square openings as quads (TL, TR, BL, BR) and their lattice cells, from an image of the grid (camera intensity / 8)."""
    source = np.asarray(image, dtype=np.float32)
    mask = ndimage.binary_erosion(ndimage.binary_dilation(source > threshold, iterations=2), iterations=2)
    labels, count = ndimage.label(mask)
    if not count:
        return np.empty((0, 4, 2), np.float32), []
    label_ids = np.arange(1, count + 1, dtype=np.int32)
    sizes = ndimage.sum(np.ones_like(labels, dtype=np.int32), labels, label_ids)
    labels, count = ndimage.label(np.isin(labels, label_ids[(sizes >= min_pixels) & (sizes <= max_pixels)]))
    if not count:
        return np.empty((0, 4, 2), np.float32), []

    height, width = source.shape
    label_ids = np.arange(1, count + 1, dtype=np.int32)
    areas = np.asarray(ndimage.sum(np.ones_like(labels, dtype=np.float32), labels, label_ids), dtype=np.float32)
    angles, weights = [], []
    for index, label in enumerate(label_ids):
        component = labels == label
        ys, xs = np.where(component & ~ndimage.binary_erosion(component, iterations=1))
        if len(xs) < 3 or areas[index] <= 0:
            continue
        angles.append(_minimum_area_angle(np.column_stack([xs, ys]).astype(np.float32)))
        weights.append(float(areas[index]))
    if angles:
        angle_values = np.asarray(angles, dtype=np.float64)
        weight_values = np.asarray(weights, dtype=np.float64)
        weight_values = (weight_values / (np.median(weight_values) + 1e-9)) ** 1.2
        weight_values = np.clip(weight_values, np.quantile(weight_values, 0.05), np.quantile(weight_values, 0.95))
        cosine, sine = np.sum(weight_values * np.cos(2 * angle_values)), np.sum(weight_values * np.sin(2 * angle_values))
        theta = _canonicalize_angle(0.0 if cosine == 0 and sine == 0 else 0.5 * math.atan2(sine, cosine))
    else:
        theta = 0.0
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)

    centers_xy = np.asarray(ndimage.center_of_mass(np.ones_like(labels, dtype=np.float32), labels, label_ids), dtype=np.float32)[:, ::-1]
    u = centers_xy[:, 0] * ux + centers_xy[:, 1] * uy
    v = centers_xy[:, 0] * vx + centers_xy[:, 1] * vy
    interior = np.zeros(count, dtype=bool)
    extents = np.zeros(count, dtype=np.float32)
    for index, label in enumerate(label_ids):
        ys, xs = np.where(labels == label)
        interior[index] = not (xs.min() <= 2 or ys.min() <= 2 or xs.max() >= width - 3 or ys.max() >= height - 3)
        extents[index] = min(float(np.ptp(xs * ux + ys * uy)), float(np.ptp(xs * vx + ys * vy)))
    anchors = interior & (areas >= (np.quantile(areas, 0.5) if len(areas) else 0.0))
    if not np.any(anchors):
        anchors = interior.copy()
    anchor_uv = np.column_stack([u[anchors], v[anchors]])

    if len(anchor_uv) < 2:
        spacing = 1.0
    else:
        delta_u = np.abs(anchor_uv[:, 0, None] - anchor_uv[:, 0])
        delta_v = np.abs(anchor_uv[:, 1, None] - anchor_uv[:, 1])
        distance = delta_u**2 + delta_v**2
        np.fill_diagonal(distance, np.inf)
        neighbours = min(6, max(1, len(anchor_uv) - 1))
        nearest = np.argpartition(distance, kth=neighbours, axis=1)[:, :neighbours]
        du_values, dv_values = [], []
        for index in range(len(anchor_uv)):
            local_u, local_v = delta_u[index, nearest[index]], delta_v[index, nearest[index]]
            along_u = local_u <= local_v
            if np.any(along_u):
                du_values.append(local_u[along_u])
            if np.any(~along_u):
                dv_values.append(local_v[~along_u])
        du = np.concatenate(du_values) if du_values else np.asarray([1.0])
        dv = np.concatenate(dv_values) if dv_values else np.asarray([1.0])
        du, dv = du[du > 1e-3], dv[dv > 1e-3]
        scale_u = np.median(du) if len(du) else np.mean(dv)
        scale_v = np.median(dv) if len(dv) else np.mean(du)
        spacing = float(max((scale_u + scale_v) * 0.5, 1.0))

    anchor_weights, anchor_u, anchor_v = areas[anchors], u[anchors], v[anchors]
    origin_u = _weighted_median(anchor_u - np.rint(anchor_u / spacing) * spacing, anchor_weights)
    origin_v = _weighted_median(anchor_v - np.rint(anchor_v / spacing) * spacing, anchor_weights)
    n_indices = np.rint((u - origin_u) / spacing).astype(np.int32)
    m_indices = np.rint((v - origin_v) / spacing).astype(np.int32)
    cells, inverse = np.unique(np.column_stack([n_indices, m_indices]), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    centers: list[np.ndarray] = []
    for cell_index, (cell_n, cell_m) in enumerate(cells):
        members = np.where(inverse == cell_index)[0]
        anchor_members = members[anchors[members]]
        interior_members = members[interior[members]]
        if len(anchor_members):
            centers.append(centers_xy[anchor_members[np.argmax(areas[anchor_members])]])
        elif len(interior_members):
            centers.append(centers_xy[interior_members[np.argmax(areas[interior_members])]])
        else:
            cell_u, cell_v = origin_u + float(cell_n) * spacing, origin_v + float(cell_m) * spacing
            centers.append(np.asarray([cell_u * ux + cell_v * vx, cell_u * uy + cell_v * vy]))
    side_candidates = extents[interior]
    half = max(float(np.median(side_candidates) * 0.98) if len(side_candidates) else 0.85 * spacing, 1.0) / 2.0
    offsets = np.asarray([[-half, -half], [half, -half], [-half, half], [half, half]], dtype=np.float32)
    rotation = np.asarray([[ux, -uy], [uy, ux]], dtype=np.float32)
    quads = np.asarray([offsets @ rotation.T + center[None, :] for center in centers], dtype=np.float32)
    return quads, cells.tolist()


def to_crop_matrix(quad: np.ndarray, side: int, context: int = CONTEXT_PX) -> np.ndarray:
    """Quad (TL, TR, BL, BR) -> a square of ``side`` px with ``context`` px of border."""
    c = float(context)
    destination = np.asarray([[c, c], [c + side - 1, c], [c, c + side - 1], [c + side - 1, c + side - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), destination).astype(np.float64)


def place(crop: np.ndarray, offset: int) -> np.ndarray:
    """An expanded crop placed on the model input, zero elsewhere."""
    placed = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=crop.dtype)
    placed[offset : offset + crop.shape[0], offset : offset + crop.shape[1]] = crop
    return placed


def camera_matrix(square: SquareGeometry, camera_to_plane: np.ndarray, canvas: Canvas, frame: int) -> np.ndarray:
    """Raw frame pixel -> expanded crop pixel."""
    return square.to_crop @ camera_to_plane @ canvas.raw_to_canvas(frame)


def crop_canvas_coordinates(square: SquareGeometry, camera_to_plane: np.ndarray) -> np.ndarray:
    """Canvas (x, y) of every expanded-crop pixel, shape (E, E, 2)."""
    size = square.expanded
    yy, xx = np.mgrid[:size, :size]
    mapped = np.c_[xx.ravel(), yy.ravel(), np.ones(size * size)] @ np.linalg.inv(square.to_crop @ camera_to_plane).T
    return (mapped[:, :2] / mapped[:, 2:]).reshape(size, size, 2)


def camera_valid(canvas_xy: np.ndarray, offset: np.ndarray, frame_shape_yx: tuple[int, int]) -> np.ndarray:
    height, width = frame_shape_yx
    raw = canvas_xy - offset
    return (raw[..., 0] >= 0) & (raw[..., 0] <= width - 1) & (raw[..., 1] >= 0) & (raw[..., 1] <= height - 1)


def camera_crop(raw: np.ndarray, square: SquareGeometry, camera_to_plane: np.ndarray, canvas: Canvas, frame: int,
                canvas_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Model input (128 x 128, native intensity, 0 outside the camera view) and the view mask of the expanded crop."""
    crop = cv2.warpPerspective(raw, camera_matrix(square, camera_to_plane, canvas, frame), (square.expanded, square.expanded),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid = camera_valid(canvas_xy, canvas.offsets[frame], raw.shape)
    return place(np.clip(np.rint(np.where(valid, crop, 0.0)), 0, 4095), square.model_offset), valid


def frame_speed(offsets: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Camera speed (px/frame) from the neighbouring measured poses."""
    steps = np.hypot(*np.diff(offsets, axis=0).T)
    pair = measured[1:] & measured[:-1]
    both = np.c_[np.r_[np.nan, np.where(pair, steps, np.nan)], np.r_[np.where(pair, steps, np.nan), np.nan]]
    count = np.isfinite(both).sum(axis=1)
    return np.where(count > 0, np.nansum(both, axis=1) / np.maximum(count, 1), np.nan)


def select_frames(squares: list[SquareGeometry], camera_to_plane: np.ndarray, canvas: Canvas, frame_shape_yx: tuple[int, int],
                  measured: np.ndarray) -> list[tuple[int, int, float]]:
    """(square_id, frame, interior fraction in view) for frames that show >= 60% of the square, move <= 40 px/frame
    and have moved >= 8 px since the previous kept frame of that square."""
    height, width = frame_shape_yx
    measured = measured & (frame_speed(canvas.offsets, measured) <= MAX_SPEED_PX)
    selected: list[tuple[int, int, float]] = []
    for square in squares:
        inner = slice(CONTEXT_PX, CONTEXT_PX + square.side)
        interior = crop_canvas_coordinates(square, camera_to_plane)[inner, inner].reshape(-1, 2)
        raw = interior[None, :, :] - canvas.offsets[:, None, :]
        fractions = ((raw[..., 0] >= 0) & (raw[..., 0] <= width - 1) & (raw[..., 1] >= 0) & (raw[..., 1] <= height - 1)).mean(axis=1)
        fractions = np.where(measured, fractions, 0.0)
        last_offset = None
        for frame in np.flatnonzero(fractions >= MIN_INTERIOR_VALID):
            offset = canvas.offsets[frame]
            if last_offset is not None and math.hypot(*(offset - last_offset)) < MIN_MOTION_PX:
                continue
            selected.append((square.square_id, int(frame), float(fractions[frame])))
            last_offset = offset
    return selected
