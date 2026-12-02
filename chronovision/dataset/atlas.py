"""EPU atlas tiles (MRC + XML) stitched by stage position onto a working grid."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import KDTree

MRC_DTYPES = {0: np.dtype("i1"), 1: np.dtype("<i2"), 2: np.dtype("<f4"), 6: np.dtype("<u2"), 12: np.dtype("<f2")}
DEFAULT_SCALE = 8.83


@dataclass(frozen=True)
class MrcHeader:
    nx: int
    ny: int
    nz: int
    mode: int
    mx: int
    cella_x_angstrom: float
    data_offset: int


@dataclass(frozen=True)
class AtlasTile:
    index: int
    name: str
    mrc_path: Path
    thickness_path: Path | None
    table_path: Path | None
    working_top_left_xy: tuple[int, int]
    raw_shape_yx: tuple[int, int]
    working_shape_yx: tuple[int, int]


@dataclass(frozen=True)
class StitchedAtlas:
    mosaic_working: np.ndarray
    tiles: tuple[AtlasTile, ...]
    scale_factor: float
    pixel_size_m: float


def read_mrc_header(path: str | Path) -> MrcHeader:
    with Path(path).open("rb") as handle:
        raw = handle.read(1024)
    if len(raw) != 1024:
        raise ValueError(f"incomplete MRC header: {path}")
    integers = np.frombuffer(raw, dtype="<i4", count=256)
    floats = np.frombuffer(raw, dtype="<f4", count=256)
    nx, ny, nz, mode = (int(integers[k]) for k in range(4))
    if mode not in MRC_DTYPES:
        raise ValueError(f"unsupported MRC mode {mode} in {path}")
    return MrcHeader(nx, ny, nz, mode, int(integers[7]), float(floats[10]), 1024 + int(integers[23]))


def read_mrc(path: str | Path) -> np.ndarray:
    header = read_mrc_header(path)
    mapped = np.memmap(path, dtype=MRC_DTYPES[header.mode], mode="r", offset=header.data_offset, shape=(header.nz, header.ny, header.nx), order="C")
    image = np.asarray(mapped).mean(axis=0) if header.nz != 1 else np.asarray(mapped[0])
    return image.astype(np.float32, copy=False)


def read_stage_xy(path: str | Path) -> tuple[float, float]:
    def local(tag: str) -> str:
        return re.sub(r"^\{.*\}", "", tag)

    root = ET.parse(path).getroot()
    stage = next((e for e in root.iter() if local(e.tag) == "stage"), None)
    position = next((e for e in stage.iter() if local(e.tag) == "Position"), None) if stage is not None else None
    if position is None:
        raise ValueError(f"no stage position in {path}")
    values = {local(e.tag): float(e.text) for e in position.iter() if local(e.tag) in {"X", "Y"} and e.text is not None}
    return values["X"], values["Y"]


def _grid_correct(xs: np.ndarray, ys: np.ndarray, neighbours: int = 6, spacing_factor: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Rotate stage positions so the tile grid is axis-aligned."""
    points = np.column_stack([xs, ys]).astype(float)
    points -= points.mean(axis=0)
    distances, indices = KDTree(points).query(points, k=neighbours)
    vectors = points[indices[:, 1:].ravel()] - points.repeat(neighbours - 1, axis=0)
    vectors = vectors[np.linalg.norm(vectors, axis=1) < spacing_factor * np.median(distances[:, 1])]
    histogram, edges = np.histogram(np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), np.pi), bins=360)
    theta = float(edges[np.argmax(histogram)])
    cosine, sine = np.cos(-theta), np.sin(-theta)
    corrected = points @ np.array([[cosine, -sine], [sine, cosine]]).T
    return corrected[:, 0], corrected[:, 1]


def _related_path(directory: Path, index: int, suffix: str) -> Path | None:
    matches = list(directory.glob(f"Tile_*_{index}_*{suffix}"))
    return matches[0].resolve() if len(matches) == 1 else None


def stitch_atlas(atlas_directory: str | Path, orion_directory: str | Path, scale_factor: float = DEFAULT_SCALE) -> StitchedAtlas:
    """Tiles placed by their rectified stage positions; ``scale_factor`` raw MRC pixels per working pixel."""
    atlas_root, orion_root = Path(atlas_directory).resolve(), Path(orion_directory).resolve()
    paths = sorted(atlas_root.glob("Tile*.mrc"), key=lambda path: path.name)
    if not paths:
        raise FileNotFoundError(f"no Tile*.mrc in {atlas_root}")
    headers = [read_mrc_header(path) for path in paths]
    if len({(h.nx, h.ny, h.mode) for h in headers}) != 1:
        raise ValueError("atlas tiles differ in size or MRC mode")
    stage = np.asarray([read_stage_xy(path.with_suffix(".xml")) for path in paths], dtype=np.float64)
    xs, ys = _grid_correct(stage[:, 0], stage[:, 1])
    pixel_size_m = float(headers[0].cella_x_angstrom / headers[0].mx * 1e-10)
    tile_h, tile_w = headers[0].ny, headers[0].nx
    max_x, max_y = float(np.max(xs)), float(np.max(ys))
    raw_top_left = [(int(round((max_y - y) / pixel_size_m)), int(round((max_x - x) / pixel_size_m))) for x, y in zip(xs, ys)]
    working_w, working_h = int(round(tile_w / scale_factor)), int(round(tile_h / scale_factor))
    positions = [(int(round(x / scale_factor)), int(round(y / scale_factor))) for x, y in raw_top_left]
    mosaic = np.zeros((max(y + working_h for _, y in positions), max(x + working_w for x, _ in positions)), dtype=np.float32)
    tiles = []
    for path, header, (x, y) in zip(paths, headers, positions):
        mosaic[y : y + working_h, x : x + working_w] = cv2.resize(read_mrc(path), (working_w, working_h), interpolation=cv2.INTER_AREA)
        match = re.search(r"_(\d+)_\d+$", path.stem)
        if not match:
            raise ValueError(f"cannot read the tile index from {path.name} (expected Tile_<id>_<index>_<atlas id>.mrc)")
        index = int(match.group(1))
        tiles.append(AtlasTile(index, path.stem, path, _related_path(orion_root / "raw_data", index, "_I0Image.npy"),
                               _related_path(orion_root / "output_tables", index, "_inference.csv"), (x, y), (header.ny, header.nx), (working_h, working_w)))
    return StitchedAtlas(mosaic, tuple(tiles), float(scale_factor), pixel_size_m)


def atlas_metadata(atlas: StitchedAtlas) -> dict:
    return {"scale_factor_raw_per_working_px": atlas.scale_factor, "pixel_size_m_raw": atlas.pixel_size_m, "working_shape_yx": list(atlas.mosaic_working.shape),
            "tiles": [{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(tile).items()} for tile in atlas.tiles]}
