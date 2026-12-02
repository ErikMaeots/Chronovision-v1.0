"""Export camera/thickness training pairs of one stabilised, atlas-aligned recording, one grid square at a time.

Camera crops come from the raw frames through one homography (raw -> canvas -> atlas -> crop). The thickness target
of a square comes from the one atlas tile covering most of its interior, shifted per square by the bar-edge
registration. Masks mark the camera view, the thickness support and camera-EM consistency; masked pixels are 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..camera import open_recording
from ..canvas import load_canvas
from ..squares import (CONTEXT_PX, DETECTOR_DIVISOR, MODEL_SIZE, SquareGeometry, camera_crop, crop_canvas_coordinates, find_grid_squares, frame_speed, place,
                       quad_side, select_frames, to_crop_matrix)
from .atlas import StitchedAtlas, atlas_metadata, read_mrc, stitch_atlas
from .consistency import camera_levels, consistency, em_class_fractions, vacuum_level
from .registration import SideEdges, mean_camera, shift_matrix, side_edges, square_shift, width_difference
from .thickness import ThicknessTile, load_thickness_tile

MIN_TILE_INTERIOR = 0.50
MIN_USABLE_INTERIOR = 0.30
EM_EDGE_CONTEXT_PX = 26


def _translation(x: float, y: float) -> np.ndarray:
    return np.asarray([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def choose_tile(matrix: np.ndarray, side: int, atlas: StitchedAtlas) -> tuple[int, float]:
    """The tile with an Orion thickness image covering most of the square interior, and that fraction."""
    yy, xx = np.mgrid[:side, :side] + CONTEXT_PX
    mapped = np.c_[xx.ravel(), yy.ravel(), np.ones(side * side)] @ np.linalg.inv(matrix).T
    points = mapped[:, :2] / mapped[:, 2:]
    best = (-1, 0.0)
    for position, tile in enumerate(atlas.tiles):
        if tile.thickness_path is None or not Path(tile.thickness_path).exists():
            continue
        x, y = tile.working_top_left_xy
        height, width = tile.working_shape_yx
        coverage = float(((points[:, 0] >= x) & (points[:, 0] <= x + width - 1) & (points[:, 1] >= y) & (points[:, 1] <= y + height - 1)).mean())
        if coverage > best[1]:
            best = (position, coverage)
    return best


def square_geometries(quads: np.ndarray, cells: list, atlas: StitchedAtlas) -> tuple[list[SquareGeometry], list[dict]]:
    if not len(quads):
        raise ValueError("no grid squares detected on the mean projection")
    side = int(round(quad_side(quads[0])))
    if side + 2 * CONTEXT_PX > MODEL_SIZE:
        raise ValueError(f"grid square side {side} px plus context exceeds the {MODEL_SIZE} px model input")
    squares, dropped = [], []
    for quad, cell in zip(quads, cells):
        matrix = to_crop_matrix(quad, side)
        position, coverage = choose_tile(matrix, side, atlas)
        if coverage < MIN_TILE_INTERIOR:
            dropped.append({"cell": cell, "reason": f"best atlas tile covers only {coverage:.0%} of the interior"})
            continue
        squares.append(SquareGeometry(len(squares), (int(cell[0]), int(cell[1])), side, quad.astype(np.float64), matrix, position, coverage))
    if not squares:
        raise ValueError(f"none of the {len(quads)} squares lies at least {MIN_TILE_INTERIOR:.0%} inside one atlas tile with an Orion result")
    return squares, dropped


def thickness_crop(square: SquareGeometry, atlas: StitchedAtlas, tile: ThicknessTile,
                   refinement: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    matrix = (np.eye(3) if refinement is None else refinement) @ square.to_crop @ _translation(*atlas.tiles[square.tile].working_top_left_xy)
    size = (square.expanded, square.expanded)
    values = cv2.warpPerspective(np.nan_to_num(tile.working_nm, nan=0.0), matrix, size, flags=cv2.INTER_LINEAR)
    support = cv2.warpPerspective(tile.working_support.astype(np.float32), matrix, size, flags=cv2.INTER_LINEAR) > 0.999
    return np.where(support, values, 0.0).astype(np.float32), support


def crop_to_raw(to_crop: np.ndarray, atlas: StitchedAtlas, tile: int) -> np.ndarray:
    """Crop pixel -> raw MRC pixel of a tile."""
    info = atlas.tiles[tile]
    (working_h, working_w), (raw_h, raw_w) = info.working_shape_yx, info.raw_shape_yx
    return np.diag([raw_w / working_w, raw_h / working_h, 1.0]) @ np.linalg.inv(to_crop @ _translation(*info.working_top_left_xy))


def export_pairs(recording, canvas, measured, camera_to_atlas: np.ndarray, atlas: StitchedAtlas, squares: list[SquareGeometry], output: Path,
                 progress=print) -> dict:
    frame_shape = recording.read(0).shape
    count = len(squares)
    tiles: dict[int, ThicknessTile] = {}
    for square in squares:
        if square.tile not in tiles:
            info = atlas.tiles[square.tile]
            tiles[square.tile] = load_thickness_tile(info.thickness_path, info.table_path, info.working_shape_yx)
    progress(f"thickness for {count} squares from {len(tiles)} tiles")

    selected = select_frames(squares, camera_to_atlas, canvas, frame_shape, measured)
    progress(f"selected {len(selected)} square-frame samples")
    shape = (len(selected), MODEL_SIZE, MODEL_SIZE)
    camera = np.lib.format.open_memmap(output / "camera.npy", mode="w+", dtype=np.uint16, shape=shape)
    valid_bits = np.lib.format.open_memmap(output / "camera_valid_packed.npy", mode="w+", dtype=np.uint8, shape=(*shape[:2], MODEL_SIZE // 8))
    by_frame: dict[int, list[int]] = {}
    for row, (_, frame, _) in enumerate(selected):
        by_frame.setdefault(frame, []).append(row)
    canvas_xy = {square.square_id: crop_canvas_coordinates(square, camera_to_atlas) for square in squares}
    for k, frame in enumerate(sorted(by_frame)):
        raw = recording.read(frame).astype(np.float32)
        for row in by_frame[frame]:
            square = squares[selected[row][0]]
            crop, valid = camera_crop(raw, square, camera_to_atlas, canvas, frame, canvas_xy[square.square_id])
            camera[row] = crop.astype(np.uint16)
            valid_bits[row] = np.packbits(place(valid, square.model_offset), axis=1)
        if k % 200 == 0:
            progress(f"camera crops: frame {k + 1}/{len(by_frame)}")
    camera.flush()
    valid_bits.flush()
    rows_by_square: dict[int, list[int]] = {}
    for row, (square_id, _, _) in enumerate(selected):
        rows_by_square.setdefault(square_id, []).append(row)

    camera_means, camera_seen, camera_edges, em_edges = {}, {}, {}, {}
    for square in squares:
        sid, o, e = square.square_id, square.model_offset, square.expanded
        rows = rows_by_square.get(sid, [])
        if rows:
            crops = np.asarray(camera[rows], dtype=np.float32)[:, o : o + e, o : o + e]
            valid = np.unpackbits(np.asarray(valid_bits[rows]), axis=-1).astype(bool)[:, o : o + e, o : o + e]
            camera_means[sid], camera_seen[sid] = mean_camera(crops, valid)
            camera_edges[sid] = side_edges(camera_means[sid], camera_seen[sid], square.side, CONTEXT_PX)
        else:
            camera_means[sid], camera_seen[sid] = np.zeros((e, e), np.float32), np.zeros((e, e), bool)
            camera_edges[sid] = SideEdges(None, None, None, None)
    by_tile: dict[int, list[SquareGeometry]] = {}
    for square in squares:
        by_tile.setdefault(square.tile, []).append(square)
    for position, group in by_tile.items():
        raw_tile = read_mrc(atlas.tiles[position].mrc_path).astype(np.float32)
        vacuum = vacuum_level(raw_tile)
        for square in group:
            wide = to_crop_matrix(square.quad, square.side, EM_EDGE_CONTEXT_PX)
            _, _, inside, relative = em_class_fractions(raw_tile, vacuum, crop_to_raw(wide, atlas, position), square.side + 2 * EM_EDGE_CONTEXT_PX,
                                                        atlas.pixel_size_m)
            found = side_edges(relative, inside > 0.99, square.side, EM_EDGE_CONTEXT_PX)
            offset = EM_EDGE_CONTEXT_PX - CONTEXT_PX
            em_edges[square.square_id] = SideEdges(*(None if v is None else v - offset for v in (found.left, found.right, found.top, found.bottom)))
    widths = width_difference([(camera_edges[s.square_id], em_edges[s.square_id]) for s in squares])
    shifts = {s.square_id: square_shift(camera_edges[s.square_id], em_edges[s.square_id], widths) for s in squares}
    refinements = {sid: shift_matrix(shift.dx, shift.dy) for sid, shift in shifts.items()}
    thickness = np.zeros((count, MODEL_SIZE, MODEL_SIZE), dtype=np.float32)
    thickness_valid = np.zeros((count, MODEL_SIZE, MODEL_SIZE), dtype=bool)
    for square in squares:
        refinement = refinements[square.square_id] if shifts[square.square_id].applied else None
        values, support = thickness_crop(square, atlas, tiles[square.tile], refinement)
        thickness[square.square_id] = place(values, square.model_offset)
        thickness_valid[square.square_id] = place(support, square.model_offset)

    black, vacuum_flat = {}, {}
    for position, group in by_tile.items():
        raw_tile = read_mrc(atlas.tiles[position].mrc_path).astype(np.float32)
        vacuum = vacuum_level(raw_tile)
        for square in group:
            black[square.square_id], vacuum_flat[square.square_id], _, _ = em_class_fractions(
                raw_tile, vacuum, crop_to_raw(refinements[square.square_id] @ square.to_crop, atlas, position), square.expanded, atlas.pixel_size_m)
    seen = [s.square_id for s in squares if s.square_id in rows_by_square]
    levels = camera_levels([camera_means[k] for k in seen], [camera_seen[k] for k in seen], [black[k] for k in seen], [vacuum_flat[k] for k in seen],
                           squares[0].side, CONTEXT_PX)
    target_consistent = np.zeros((count, MODEL_SIZE, MODEL_SIZE), dtype=bool)
    square_rows = []
    for square in squares:
        sid, o, e = square.square_id, square.model_offset, square.expanded
        result = consistency(camera_means[sid], camera_seen[sid], black[sid], vacuum_flat[sid], square.side, CONTEXT_PX, levels)
        target_consistent[sid] = place(result.usable, o)
        inner = (slice(CONTEXT_PX, CONTEXT_PX + square.side),) * 2
        support = thickness_valid[sid][o : o + e, o : o + e]
        usable_interior = float((support & result.usable)[inner].mean())
        shift, kept = shifts[sid], len(rows_by_square.get(sid, []))
        square_rows.append({
            "square_id": sid, "cell_n": square.cell[0], "cell_m": square.cell[1], "tile_index": atlas.tiles[square.tile].index,
            "tile_interior_coverage": round(square.tile_coverage, 4), "side_px": square.side, "expanded_px": e, "model_offset_px": o,
            "center_x": float(square.quad[:, 0].mean()), "center_y": float(square.quad[:, 1].mean()),
            "interior_thickness_support": round(float(support[inner].mean()), 4), "refine_dx": round(shift.dx, 3), "refine_dy": round(shift.dy, 3),
            "refine_method_x": shift.method_x, "refine_method_y": shift.method_y, "liquid_pattern": int(result.liquid_pattern),
            "contamination_fraction": round(float(result.contamination[inner].mean()), 4),
            "broken_after_fraction": round(float(result.broken_after[inner].mean()), 4),
            "usable_interior_fraction": round(usable_interior, 4), "kept_frames": kept,
            "train_usable": int(kept > 0 and usable_interior >= MIN_USABLE_INTERIOR),
        })
    np.save(output / "thickness_nm.npy", thickness)
    np.save(output / "thickness_valid.npy", thickness_valid)
    np.save(output / "target_consistent.npy", target_consistent)

    kept_index = {sid: 0 for sid in range(count)}
    speed = frame_speed(canvas.offsets, measured)
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "square_id", "frame", "kept_index_in_square", "source_file", "canvas_offset_x", "canvas_offset_y",
                         "interior_camera_valid", "speed_px_per_frame"])
        for row, (square_id, frame, fraction) in enumerate(selected):
            offset = canvas.offsets[frame]
            writer.writerow([row, square_id, frame, kept_index[square_id], recording.frames[frame].name, f"{offset[0]:.3f}", f"{offset[1]:.3f}",
                             f"{fraction:.4f}", f"{speed[frame]:.2f}"])
            kept_index[square_id] += 1
    with (output / "squares.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(square_rows[0]))
        writer.writeheader()
        writer.writerows(square_rows)
    return {"squares": count, "samples": len(selected), "train_usable_squares": sum(r["train_usable"] for r in square_rows),
            "train_usable_samples": sum(r["kept_frames"] for r in square_rows if r["train_usable"]),
            "registration_axes_from_edges": {"x": sum(s.method_x != "global" for s in shifts.values()),
                                             "y": sum(s.method_y != "global" for s in shifts.values())},
            "liquid_pattern_squares": sum(r["liquid_pattern"] for r in square_rows),
            "camera_levels": {"bar": levels.bar, "foil": levels.foil, "empty": levels.empty}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export training pairs for one stabilised, atlas-aligned recording.")
    parser.add_argument("--recording", type=Path, required=True, help="folder with the recording's TIFF frames")
    parser.add_argument("--stabilization", type=Path, required=True, help="the recording's stabilisation folder")
    parser.add_argument("--alignment", type=Path, required=True, help="alignment.json from chronovision-align")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the pairs")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.monotonic()
    recording = open_recording(args.recording)
    canvas, measured = load_canvas(args.stabilization, recording)
    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    if alignment.get("failures"):
        raise ValueError(f"{args.alignment} is a rejected alignment: {alignment['failures']}")
    camera_to_atlas = np.asarray(alignment["camera_to_atlas"], dtype=np.float64)
    atlas = stitch_atlas(alignment["atlas"], alignment["orion"], alignment["atlas_scale"])
    height, width = atlas.mosaic_working.shape
    warped = cv2.warpPerspective(np.load(args.stabilization / "mean_projection.npy") / DETECTOR_DIVISOR, camera_to_atlas, (width, height))
    quads, cells = find_grid_squares(warped)
    squares, dropped = square_geometries(quads, cells, atlas)
    print(f"detected {len(quads)} squares; {len(squares)} inside one atlas tile", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = export_pairs(recording, canvas, measured, camera_to_atlas, atlas, squares, args.output, progress=lambda message: print(message, flush=True))
    geometry = [{"square_id": s.square_id, "cell": list(s.cell), "tile_position": s.tile, "side_px": s.side, "atlas_quad_xy": s.quad.tolist(),
                 "atlas_to_crop": s.to_crop.tolist()} for s in squares]
    (args.output / "square_geometry.json").write_text(json.dumps({"squares": geometry, "dropped": dropped}, indent=1), encoding="utf-8")
    (args.output / "export.json").write_text(json.dumps({
        "recording": str(recording.directory), "frames": len(recording), "alignment": str(args.alignment.resolve()),
        "camera_to_atlas_working": camera_to_atlas.tolist(), "sample": alignment.get("sample"), "atlas": atlas_metadata(atlas), "summary": summary,
        "seconds": round(time.monotonic() - started)}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
