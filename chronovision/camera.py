"""High-speed camera recordings: a folder of consecutively numbered 16-bit TIFF frames holding 12-bit values."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Recording:
    directory: Path
    frames: tuple[Path, ...]

    def __len__(self) -> int:
        return len(self.frames)

    def read(self, index: int) -> np.ndarray:
        return read_frame(self.frames[index])


def open_recording(directory: str | Path) -> Recording:
    directory = Path(directory)
    frames = tuple(sorted(directory.glob("*.tif*"), key=_frame_number))
    if not frames:
        raise FileNotFoundError(f"no TIFF frames in {directory}")
    numbers = [_frame_number(path) for path in frames]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise ValueError(f"frame numbers in {directory} are not consecutive")
    return Recording(directory, frames)


def read_frame(path: str | Path) -> np.ndarray:
    """Native 12-bit camera values (0-4095) as uint16, from a frame that stores them in the upper 12 bits."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    image = np.squeeze(image)
    if image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError(f"expected a 2-D uint16 frame, got {image.shape} {image.dtype} in {path}")
    if np.any(image & 0x000F):
        raise ValueError(f"{path} does not hold 12-bit values in the upper bits")
    return np.right_shift(image, 4)


def _frame_number(path: Path) -> int:
    match = re.search(r"(\d+)\.tiff?$", path.name)
    if not match:
        raise ValueError(f"cannot parse a frame number from {path.name}")
    return int(match.group(1))
