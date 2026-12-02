"""Find which atlas a recording shows, and where, from non-periodic square content.

Camera and atlas are indexed onto their own grid-square lattices.  Per lattice cell, the camera gets minus the
predicted mean ice thickness and the atlas minus the median Orion thickness.  The two cell maps are compared under all
8 lattice symmetries at every whole-square offset (Spearman correlation).  With several candidate atlases, the scores
of the others form the null; when the camera shows enough broken squares (much brighter than foil), they must land on
flat-vacuum atlas squares.  The accepted placement gives the seed camera -> atlas transform for chronovision-align.
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull
from scipy.stats import hypergeom, rankdata

from ..camera import open_recording
from ..canvas import load_canvas
from ..model import gate, load_predictor, resolve_device
from ..squares import CONTEXT_PX, MODEL_SIZE
from .atlas import DEFAULT_SCALE, read_mrc, stitch_atlas
from .consistency import TEXTURE_WINDOW_UM, VACUUM_REL, VACUUM_TEXTURE, vacuum_level
from .lattice import PLAUSIBLE_PITCH_PX, LatticeFit, autocorrelation_pitch, detect_square_centers, index_lattice, lattice_affine
from .thickness import load_thickness_tile

CELL_HALF = 0.28
CELL_SAMPLES = 9
EXPECTED_PITCH_PX = 103.5
MIN_OVERLAP = 0.9
MIN_Z = 3.0
MIN_ATLAS_MARGIN = 0.05
MIN_OFFSET_MARGIN = 0.05
BROKEN_CAMERA_FACTOR = 4.0
BROKEN_ATLAS_FRACTION = 0.5
MIN_BROKEN_FOR_EVIDENCE = 5
MIN_BROKEN_MINUS_LOG10_P = 3.0
BATCH_SIZE = 128
SIGNED_PERMUTATIONS = [np.array(m) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
                                             [[1, 0], [0, -1]], [[-1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]])]


@dataclass(frozen=True)
class CellMap:
    lattice: LatticeFit
    i0: int
    j0: int
    values: np.ndarray

    def at(self, ij: np.ndarray) -> np.ndarray:
        out = np.full(len(ij), np.nan)
        a, b = ij[:, 0] - self.i0, ij[:, 1] - self.j0
        inside = (a >= 0) & (a < self.values.shape[0]) & (b >= 0) & (b < self.values.shape[1])
        out[inside] = self.values[a[inside], b[inside]]
        return out


@dataclass(frozen=True)
class Match:
    score: float
    permutation: np.ndarray
    offset: np.ndarray
    overlap: int
    second_offset_score: float
    mirrored: bool


def _cell_grid() -> np.ndarray:
    offsets = np.linspace(-CELL_HALF, CELL_HALF, CELL_SAMPLES)
    du, dv = np.meshgrid(offsets, offsets, indexing="ij")
    return np.stack([du.ravel(), dv.ravel()], axis=1)


def cell_features(image: np.ndarray, valid: np.ndarray, lattice: LatticeFit) -> CellMap:
    """Mean of ``image`` over the inner part of every lattice cell fully inside the image and ``valid``."""
    height, width = image.shape
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], float)
    ij = np.linalg.solve(lattice.basis, (corners - lattice.origin).T).T
    imin, imax, jmin, jmax = int(np.floor(ij[:, 0].min())), int(np.ceil(ij[:, 0].max())), int(np.floor(ij[:, 1].min())), int(np.ceil(ij[:, 1].max()))
    grid = _cell_grid()
    values = np.full((imax - imin + 1, jmax - jmin + 1), np.nan)
    for a, i in enumerate(range(imin, imax + 1)):
        for b, j in enumerate(range(jmin, jmax + 1)):
            points = lattice.origin + (np.array([i, j]) + grid) @ lattice.basis.T
            coords = np.vstack([points[:, 1], points[:, 0]])
            inside = (coords[0] >= 0) & (coords[0] <= height - 1) & (coords[1] >= 0) & (coords[1] <= width - 1)
            if inside.mean() < 1.0 or map_coordinates(valid.astype(np.float32), coords, order=0).mean() < 1.0:
                continue
            values[a, b] = map_coordinates(image.astype(np.float32), coords, order=1).mean()
    return CellMap(lattice, imin, jmin, values)


def lattice_cells(image: np.ndarray, valid: np.ndarray, log: bool = False) -> CellMap:
    """Lattice of the square openings and the mean intensity per cell, restricted to the region of detected squares."""
    features = np.log1p(np.clip(image, 0, None)) if log else image
    pitch = autocorrelation_pitch(features, valid)
    if not PLAUSIBLE_PITCH_PX[0] <= pitch <= PLAUSIBLE_PITCH_PX[1]:
        pitch = EXPECTED_PITCH_PX
    lattice = index_lattice(detect_square_centers(image, valid, pitch, log=log), pitch)
    cells = cell_features(features, valid, lattice)
    indices = lattice.indices[lattice.inlier]
    hull = PolygonPath(indices[ConvexHull(indices).vertices])
    ii, jj = np.meshgrid(np.arange(cells.values.shape[0]) + cells.i0, np.arange(cells.values.shape[1]) + cells.j0, indexing="ij")
    inside = hull.contains_points(np.c_[ii.ravel(), jj.ravel()], radius=0.5).reshape(ii.shape)
    return CellMap(lattice, cells.i0, cells.j0, np.where(inside, cells.values, np.nan))


def cell_statistic(image: np.ndarray, cells: CellMap, statistic=np.median, min_finite: float = 0.8) -> CellMap:
    lattice, grid = cells.lattice, _cell_grid()
    filled = np.nan_to_num(image, nan=0.0).astype(np.float32)
    finite = np.isfinite(image).astype(np.float32)
    values = np.full(cells.values.shape, np.nan)
    for a, b in np.argwhere(np.isfinite(cells.values)):
        points = lattice.origin + (np.array([a + cells.i0, b + cells.j0]) + grid) @ lattice.basis.T
        coords = np.vstack([points[:, 1], points[:, 0]])
        ok = map_coordinates(finite, coords, order=0) > 0.5
        if ok.mean() >= min_finite:
            values[a, b] = float(statistic(map_coordinates(filled, coords, order=1)[ok]))
    return CellMap(lattice, cells.i0, cells.j0, values)


def _paste(shape, tile, image: np.ndarray, total: np.ndarray, count: np.ndarray) -> None:
    x, y = tile.working_top_left_xy
    h, w = image.shape
    ys, xs = slice(max(0, y), min(shape[0], y + h)), slice(max(0, x), min(shape[1], x + w))
    part = image[ys.start - y : ys.stop - y, xs.start - x : xs.stop - x]
    ok = np.isfinite(part)
    total[ys, xs][ok] += part[ok]
    count[ys, xs][ok] += 1


def atlas_features(atlas_dir: str | Path, orion_dir: str | Path, scale: float = DEFAULT_SCALE) -> dict[str, CellMap]:
    """Atlas cell maps: lattice (log intensity), minus the median Orion thickness, and the flat-vacuum fraction."""
    atlas = stitch_atlas(atlas_dir, orion_dir, scale)
    mosaic = atlas.mosaic_working
    cells = lattice_cells(mosaic, mosaic > 0, log=True)
    shape = mosaic.shape
    total, count = np.zeros(shape), np.zeros(shape)
    for tile in atlas.tiles:
        if tile.thickness_path is not None:
            _paste(shape, tile, load_thickness_tile(tile.thickness_path, tile.table_path, tile.working_shape_yx).working_nm, total, count)
    thickness = cell_statistic(np.where(count > 0, total / np.maximum(count, 1), np.nan), cells, np.median, 0.8)
    total, count = np.zeros(shape), np.zeros(shape)
    window = max(3, int(round(TEXTURE_WINDOW_UM * 1e-6 / atlas.pixel_size_m))) | 1
    for tile in atlas.tiles:
        raw = read_mrc(tile.mrc_path).astype(np.float32)
        rel = raw / vacuum_level(raw)
        mean = cv2.blur(rel, (window, window))
        texture = np.sqrt(np.maximum(cv2.blur(rel * rel, (window, window)) - mean * mean, 0.0))
        flat = ((rel >= VACUUM_REL) & (texture < VACUUM_TEXTURE)).astype(np.float32)
        height, width = tile.working_shape_yx
        _paste(shape, tile, cv2.resize(flat, (width, height), interpolation=cv2.INTER_AREA), total, count)
    vacuum = cell_statistic(np.where(count > 0, total / np.maximum(count, 1), np.nan), cells, np.mean, 1.0)
    return {"cells": cells, "thickness": CellMap(cells.lattice, cells.i0, cells.j0, -thickness.values), "vacuum": vacuum}


def camera_thickness(recording, canvas, measured: np.ndarray, cells: CellMap, predictor, frames_per_cell: int = 4) -> CellMap:
    """Minus the predicted mean ice thickness per camera cell (median over a few frames)."""
    lattice = cells.lattice
    side = int(round(0.66 * lattice.pitch))
    size = side + 2 * CONTEXT_PX
    e1 = lattice.basis[:, 0] / np.linalg.norm(lattice.basis[:, 0])
    e2 = lattice.basis[:, 1] / np.linalg.norm(lattice.basis[:, 1])
    height, width = recording.read(0).shape
    offset = (MODEL_SIZE - size) // 2
    crops, owners = [], []
    for i, j in np.argwhere(np.isfinite(cells.values)) + (cells.i0, cells.j0):
        centre = lattice.origin + lattice.basis @ np.array([i, j])
        corners = centre + (np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * (size / 2 + 2)) @ np.c_[e1, e2].T
        raw = corners[None] - canvas.offsets[:, None]
        in_view = ((raw[..., 0] >= 0) & (raw[..., 0] <= width - 1) & (raw[..., 1] >= 0) & (raw[..., 1] <= height - 1)).all(axis=1)
        frames = np.flatnonzero(in_view & measured)
        for frame in frames[np.linspace(0, len(frames) - 1, min(frames_per_cell, len(frames))).astype(int)] if len(frames) else []:
            corner = centre - canvas.offsets[frame] - (size - 1) / 2 * (e1 + e2)
            crops.append((int(frame), np.array([[e1[0], e2[0], corner[0]], [e1[1], e2[1], corner[1]]])))
            owners.append((int(i), int(j)))
    by_frame: dict[int, list[int]] = {}
    for k, (frame, _) in enumerate(crops):
        by_frame.setdefault(frame, []).append(k)
    inputs = np.zeros((len(crops), MODEL_SIZE, MODEL_SIZE), np.float32)
    for frame, rows in by_frame.items():
        image = recording.read(frame).astype(np.float32)
        for k in rows:
            inputs[k, offset : offset + size, offset : offset + size] = cv2.warpAffine(image, crops[k][1], (size, size),
                                                                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    core = slice(offset + CONTEXT_PX + int(0.1 * side), offset + CONTEXT_PX + side - int(0.1 * side))
    per_cell: dict[tuple[int, int], list[float]] = {}
    for start in range(0, len(inputs), BATCH_SIZE):
        thickness, probability = predictor.thickness_and_probability(inputs[start : start + BATCH_SIZE])
        predictions = gate(thickness.mean(1), probability.mean(1), predictor.map_gate)
        for owner, prediction in zip(owners[start : start + BATCH_SIZE], predictions):
            per_cell.setdefault(owner, []).append(float(np.mean(prediction[core, core])))
    values = np.full_like(cells.values, np.nan)
    for (i, j), thicknesses in per_cell.items():
        values[i - cells.i0, j - cells.j0] = -float(np.median(thicknesses))
    return CellMap(lattice, cells.i0, cells.j0, values)


def match(camera: CellMap, atlas: CellMap, min_overlap: float = MIN_OVERLAP) -> Match | None:
    """Best signed permutation and offset by Spearman correlation of the cell maps over their overlap."""
    observed = np.argwhere(np.isfinite(camera.values))
    if len(observed) < 20:
        return None
    cam_ij = observed + (camera.i0, camera.j0)
    cam_rank = rankdata(camera.values[tuple(observed.T)])
    best = None
    for permutation in SIGNED_PERMUTATIONS:
        mapped = cam_ij @ permutation.T
        lo = np.array([atlas.i0, atlas.j0]) - mapped.max(axis=0)
        hi = np.array([atlas.i0, atlas.j0]) + np.array(atlas.values.shape) - mapped.min(axis=0)
        scores = {}
        for ki in range(lo[0], hi[0] + 1):
            for kj in range(lo[1], hi[1] + 1):
                values = atlas.at(mapped + (ki, kj))
                ok = np.isfinite(values)
                if ok.mean() < min_overlap:
                    continue
                a, b = cam_rank[ok], rankdata(values[ok])
                if a.std() and b.std():
                    scores[(ki, kj)] = float(np.corrcoef(a, b)[0, 1])
        if not scores:
            continue
        top = max(scores, key=scores.get)
        others = [v for k, v in scores.items() if max(abs(k[0] - top[0]), abs(k[1] - top[1])) > 1]
        mirrored = bool(np.linalg.det(atlas.lattice.basis @ permutation @ np.linalg.inv(camera.lattice.basis)) < 0)
        candidate = Match(scores[top], permutation, np.array(top), int(np.isfinite(atlas.at(mapped + top)).sum()), max(others, default=-1.0), mirrored)
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def broken_evidence(camera_intensity: CellMap, atlas_vacuum: CellMap, permutation: np.ndarray, offset: np.ndarray) -> dict:
    """Hypergeometric -log10 p that the camera's broken squares land on flat-vacuum atlas squares."""
    observed = np.argwhere(np.isfinite(camera_intensity.values))
    values = camera_intensity.values[tuple(observed.T)]
    broken = values > BROKEN_CAMERA_FACTOR * np.median(values)
    vacuum = atlas_vacuum.at((observed + (camera_intensity.i0, camera_intensity.j0)) @ np.asarray(permutation).T + offset)
    on_atlas = np.isfinite(vacuum)
    atlas_broken = on_atlas & (np.nan_to_num(vacuum) >= BROKEN_ATLAS_FRACTION)
    n, k, total = int((broken & on_atlas).sum()), int(atlas_broken.sum()), int(on_atlas.sum())
    hits = int((broken & atlas_broken).sum())
    p = float(hypergeom.sf(hits - 1, total, k, n)) if n and hits else 1.0
    return {"camera_broken": n, "atlas_broken": k, "overlap": total, "hits": hits, "minus_log10_p": -float(np.log10(max(p, 1e-300)))}


def decide(camera: CellMap, camera_intensity: CellMap, atlases: dict[str, dict]) -> dict:
    scores = {name: m for name, m in ((name, match(camera, features["thickness"])) for name, features in atlases.items()) if m is not None}
    if not scores:
        return {"sample": None, "accepted": False, "reason": "no atlas could be compared", "scores": {}}
    order = sorted(scores, key=lambda name: -scores[name].score)
    best = scores[order[0]]
    problems, decision = [], {"sample": order[0], "scores": scores, "offset_margin": float(best.score - best.second_offset_score)}
    if len(order) >= 3:
        others = np.array([scores[name].score for name in order[1:]])
        decision["z_vs_other_atlases"] = float((best.score - others.mean()) / max(others.std(), 1e-6))
        decision["margin_vs_next_atlas"] = float(best.score - others.max())
        if decision["z_vs_other_atlases"] < MIN_Z:
            problems.append(f"z {decision['z_vs_other_atlases']:.1f} < {MIN_Z}")
        if decision["margin_vs_next_atlas"] < MIN_ATLAS_MARGIN:
            problems.append(f"atlas margin {decision['margin_vs_next_atlas']:.3f} < {MIN_ATLAS_MARGIN}")
    elif len(atlases) > 1:
        problems.append("too few atlases could be compared")
    if decision["offset_margin"] < MIN_OFFSET_MARGIN:
        problems.append(f"offset margin {decision['offset_margin']:.3f} < {MIN_OFFSET_MARGIN}")
    broken = broken_evidence(camera_intensity, atlases[order[0]]["vacuum"], best.permutation, best.offset)
    if broken["camera_broken"] >= MIN_BROKEN_FOR_EVIDENCE and broken["minus_log10_p"] < MIN_BROKEN_MINUS_LOG10_P:
        problems.append(f"broken squares disagree ({broken['hits']}/{broken['camera_broken']} on broken atlas squares)")
    return {**decision, "broken_squares": broken, "accepted": not problems, "reason": "; ".join(problems) or "ok"}


def load_atlases(candidates: dict[str, dict], cache: Path | None, scale: float) -> dict[str, dict]:
    """Atlas features of every candidate, from ``cache`` when they were computed before from the same folders and scale."""
    atlases = {}
    for name, paths in candidates.items():
        source = {"atlas": paths["atlas"], "orion": paths["orion"], "scale": scale}
        cached = cache / f"{name}.pkl" if cache else None
        if cached is not None and cached.exists():
            stored = pickle.loads(cached.read_bytes())
            if stored.get("source") != source:
                raise ValueError(f"{cached} holds the features of other atlas folders or another scale; use a new --cache folder")
            atlases[name] = stored["features"]
            continue
        atlases[name] = atlas_features(paths["atlas"], paths["orion"], scale)
        if cached is not None:
            cache.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(pickle.dumps({"source": source, "features": atlases[name]}))
        print(f"atlas features: {name}", flush=True)
    return atlases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, required=True, help="folder with the recording's TIFF frames")
    parser.add_argument("--stabilization", type=Path, required=True, help="the recording's stabilisation folder")
    parser.add_argument("--candidates", type=Path, required=True,
                        help='JSON {"<sample>": {"atlas": "<EPU atlas folder>", "orion": "<Orion result folder>"}, ...}; relative paths are relative '
                             "to the JSON file")
    parser.add_argument("--model", type=Path, required=True, help="weights/ensemble.json")
    parser.add_argument("--output", type=Path, required=True, help="new folder for pairing.json")
    parser.add_argument("--cache", type=Path, help="folder for atlas features, reused across recordings")
    parser.add_argument("--atlas-scale", type=float, default=DEFAULT_SCALE, help="raw atlas pixels per working pixel (default: %(default)s)")
    parser.add_argument("--accept", action="store_true", help="accept the best placement although the gate refused it (after checking it by eye)")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    candidates = {name: {key: str((args.candidates.parent / folder).resolve()) for key, folder in paths.items()}
                  for name, paths in json.loads(args.candidates.read_text(encoding="utf-8")).items()}
    recording = open_recording(args.recording)
    canvas, measured = load_canvas(args.stabilization, recording)
    projection = np.load(args.stabilization / "mean_projection.npy")
    valid = cv2.erode((projection > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    camera_cells = lattice_cells(projection, valid)
    predictor = load_predictor(args.model, resolve_device())
    camera = camera_thickness(recording, canvas, measured, camera_cells, predictor)
    atlases = load_atlases(candidates, args.cache, args.atlas_scale)
    decision = decide(camera, camera_cells, atlases)
    accepted_by = "gate" if decision["accepted"] else ("user" if args.accept and decision["sample"] is not None else None)
    ranked = sorted(decision["scores"].items(), key=lambda kv: -kv[1].score)
    result = {"recording": str(recording.directory), **{k: v for k, v in decision.items() if k != "scores"}, "accepted": accepted_by is not None,
              "accepted_by": accepted_by,
              "scores": [{"sample": name, "score": m.score, "permutation": m.permutation.tolist(), "offset": m.offset.tolist(), "mirrored": m.mirrored,
                          "overlap": m.overlap, "best_other_offset_score": m.second_offset_score} for name, m in ranked]}
    if decision["sample"] is not None:
        best = decision["scores"][decision["sample"]]
        seed = lattice_affine(camera_cells.lattice, atlases[decision["sample"]]["cells"].lattice, best.permutation, best.offset)
        result.update({"atlas": candidates[decision["sample"]]["atlas"], "orion": candidates[decision["sample"]]["orion"], "atlas_scale": args.atlas_scale,
                       "seed_camera_to_atlas": seed.tolist(), "handedness": "mirrored" if best.mirrored else "proper"})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pairing.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    summary = {k: result.get(k) for k in ("sample", "accepted", "accepted_by", "reason", "z_vs_other_atlases", "offset_margin", "handedness")}
    print(json.dumps(summary, default=float))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
