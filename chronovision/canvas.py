"""Stabilised recordings: frame poses on a common canvas and the mean projection."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Recording


@dataclass(frozen=True)
class Canvas:
    """Raw pixel ``u`` of frame ``i`` lies at canvas position ``u + offsets[i]``."""

    offsets: np.ndarray
    width: int
    height: int

    def raw_to_canvas(self, frame: int) -> np.ndarray:
        matrix = np.eye(3)
        matrix[:2, 2] = self.offsets[frame]
        return matrix


def canvas_from_poses(poses: np.ndarray, frame_shape_yx: tuple[int, int], measured: np.ndarray) -> Canvas:
    offsets = poses - poses[measured].min(axis=0)
    height, width = frame_shape_yx
    return Canvas(offsets, int(np.ceil(offsets[measured, 0].max())) + width, int(np.ceil(offsets[measured, 1].max())) + height)


def load_canvas(stabilization: str | Path, recording: Recording) -> tuple[Canvas, np.ndarray]:
    """The canvas of a stabilisation folder and the per-frame flag that the pose was measured."""
    path = Path(stabilization) / "poses.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [row["source_file"] for row in rows] != [frame.name for frame in recording.frames]:
        raise ValueError(f"{path} does not belong to the recording {recording.directory}")
    poses = np.array([[float(row["pose_x"]), float(row["pose_y"])] for row in rows])
    measured = np.array([row.get("measured", "1") == "1" for row in rows], dtype=bool)
    if not measured.any():
        raise ValueError(f"no frame of {recording.directory} has a measured pose")
    return canvas_from_poses(poses, recording.read(0).shape, measured), measured


def mean_projection(recording: Recording, canvas: Canvas, frames) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the frames placed on the canvas (bilinear) and the per-pixel coverage."""
    total = np.zeros((canvas.height, canvas.width), dtype=np.float64)
    count = np.zeros((canvas.height, canvas.width), dtype=np.float64)
    for index in frames:
        frame = recording.read(index).astype(np.float32)
        matrix = canvas.raw_to_canvas(index)[:2].astype(np.float32)
        total += cv2.warpAffine(frame, matrix, (canvas.width, canvas.height), flags=cv2.INTER_LINEAR)
        count += cv2.warpAffine(np.ones_like(frame), matrix, (canvas.width, canvas.height), flags=cv2.INTER_LINEAR)
    projection = np.where(count > 0.999, total / np.maximum(count, 1e-6), 0.0).astype(np.float32)
    return projection, count
