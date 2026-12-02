"""Training items from an assembled dataset: one camera frame of one grid square and the square's thickness target.

``valid`` marks pixels with camera view, thickness support and a camera-consistent target; nothing else contributes to
losses or metrics.  ``interior`` is the square opening; the 10 px context ring around it is valid but not scored.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..squares import CONTEXT_PX, MODEL_SIZE
from .losses import TARGET_MAX_NM


def unpack_bits(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed), axis=-1).astype(bool)


@dataclass
class Square:
    recording: int
    square_id: int
    split: str
    offset: int
    side: int
    samples: np.ndarray


class RecordingArrays:
    """Lazily memory-mapped arrays of one recording (safe to pickle into data-loader workers)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._arrays: dict[str, np.ndarray] = {}

    def __getstate__(self):
        return {"folder": self.folder, "_arrays": {}}

    def array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = np.load(self.folder / f"{name}.npy", mmap_mode="r")
        return self._arrays[name]


class DatasetIndex:
    """Recordings, squares by split and the camera rows of every square."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        names = list(self.manifest["recordings"])
        self.recordings = [RecordingArrays(self.root / name) for name in names]
        with (self.root / "squares_index.csv").open(encoding="utf-8") as handle:
            split_of = {(row["recording"], int(row["square_id"])): row["split"] for row in csv.DictReader(handle)}
        self.squares: list[Square] = []
        for r, name in enumerate(names):
            with (self.root / name / "squares.csv").open(encoding="utf-8") as handle:
                geometry = {int(row["square_id"]): row for row in csv.DictReader(handle)}
            by_square: dict[int, list[int]] = {}
            with (self.root / name / "samples.csv").open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    by_square.setdefault(int(row["square_id"]), []).append(int(row["sample"]))
            for sid, samples in sorted(by_square.items()):
                g = geometry[sid]
                self.squares.append(Square(r, sid, split_of[(name, sid)], int(g["model_offset_px"]), int(g["side_px"]), np.asarray(samples)))
        test = {s.recording for s in self.squares if s.split == "test"}
        if any(s.recording in test and s.split in ("train", "val") for s in self.squares):
            raise ValueError("a test recording contributes train or val squares")

    def split(self, name: str) -> list[Square]:
        return [s for s in self.squares if s.split == name]


def masks_for(square: Square, size: int = MODEL_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Interior and expanded-crop masks of a square on the model input."""
    interior = np.zeros((size, size), bool)
    expanded = np.zeros((size, size), bool)
    o, side = square.offset, square.side
    interior[o + CONTEXT_PX : o + CONTEXT_PX + side, o + CONTEXT_PX : o + CONTEXT_PX + side] = True
    expanded[o : o + side + 2 * CONTEXT_PX, o : o + side + 2 * CONTEXT_PX] = True
    return interior, expanded


def load_item(dataset: DatasetIndex, square: Square, sample: int) -> dict[str, np.ndarray]:
    recording = dataset.recordings[square.recording]
    camera = np.asarray(recording.array("camera")[sample], dtype=np.float32)
    camera_valid = unpack_bits(recording.array("camera_valid_packed")[sample])
    target = np.asarray(recording.array("thickness_nm")[square.square_id], dtype=np.float32)
    target_valid = np.asarray(recording.array("thickness_valid")[square.square_id]) & np.asarray(recording.array("target_consistent")[square.square_id])
    interior, expanded = masks_for(square, camera.shape[0])
    valid = camera_valid & target_valid & expanded
    return {"camera": camera, "target": np.nan_to_num(target, nan=0.0), "valid": valid, "interior": interior & valid}


class PairDataset(Dataset):
    """Items addressed as (square position, camera row); the camera is normalised with ``mean`` and ``std``."""

    def __init__(self, dataset: DatasetIndex, squares: list[Square], mean: float, std: float, augment: bool, items: list[tuple[int, int]] | None = None):
        self.dataset, self.squares = dataset, squares
        self.mean, self.std, self.augment = float(mean), float(std), augment
        self.items = items

    def __len__(self) -> int:
        return len(self.items) if self.items is not None else sum(len(s.samples) for s in self.squares)

    def __getitem__(self, key):
        position, sample = self.items[key] if self.items is not None else key
        item = load_item(self.dataset, self.squares[position], sample)
        stack = np.stack([item["camera"], item["target"], item["valid"].astype(np.float32), item["interior"].astype(np.float32)])
        if self.augment:
            rng = np.random.default_rng()
            stack = np.rot90(stack, int(rng.integers(4)), axes=(1, 2))
            if rng.random() < 0.5:
                stack = stack[:, :, ::-1]
            if rng.random() < 0.5:
                stack = stack[:, ::-1, :]
        stack = np.ascontiguousarray(stack)
        return {"input": torch.from_numpy(((stack[0:1] - self.mean) / self.std).astype(np.float32)), "target": torch.from_numpy(stack[1:2]),
                "valid": torch.from_numpy(stack[2:3]), "interior": torch.from_numpy(stack[3:4]), "square": torch.tensor(position)}


class HierarchicalSampler(Sampler):
    """A recording with probability proportional to sqrt(its squares), then a square and a frame uniformly."""

    def __init__(self, squares: list[Square], length: int, seed: int = 0):
        self.squares, self.length, self.seed, self.epoch = squares, int(length), int(seed), 0
        by_recording: dict[int, list[int]] = {}
        for position, square in enumerate(squares):
            by_recording.setdefault(square.recording, []).append(position)
        self.members = [np.asarray(by_recording[r]) for r in sorted(by_recording)]
        weights = np.sqrt([len(m) for m in self.members])
        self.probabilities = weights / weights.sum()

    def __len__(self) -> int:
        return self.length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        for r in rng.choice(len(self.members), size=self.length, p=self.probabilities):
            position = int(rng.choice(self.members[r]))
            samples = self.squares[position].samples
            yield position, int(samples[rng.integers(len(samples))])


def evaluation_items(squares: list[Square], frames_per_square: int) -> list[tuple[int, int]]:
    """Up to ``frames_per_square`` evenly spaced frames of every square."""
    items = []
    for position, square in enumerate(squares):
        picks = np.linspace(0, len(square.samples) - 1, min(frames_per_square, len(square.samples))).astype(int)
        items.extend((position, int(square.samples[k])) for k in picks)
    return items


def normalisation(dataset: DatasetIndex, squares: list[Square], frames: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean and std of valid camera pixels and of valid targets (clamped to 0-600 nm) over random training frames."""
    rng = np.random.default_rng(seed)
    cameras, targets = [], []
    for _ in range(frames):
        square = squares[int(rng.integers(len(squares)))]
        item = load_item(dataset, square, int(square.samples[rng.integers(len(square.samples))]))
        cameras.append(item["camera"][item["valid"]][::4])
        targets.append(np.clip(item["target"][item["valid"]], 0.0, TARGET_MAX_NM)[::4])
    camera, target = np.concatenate(cameras), np.concatenate(targets)
    return {"mean_input": float(camera.mean()), "std_input": float(camera.std()), "mean_target": float(target.mean()), "std_target": float(target.std())}
