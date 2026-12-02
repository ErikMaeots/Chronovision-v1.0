"""Predict ice thickness for every grid square of a high-speed camera recording.

The recording is stabilised, grid squares are detected on its mean projection and each square is cropped from up
to --frames-per-square frames, as in training. Maps average the members per frame, take the mean ice probability and
the (lower) median thickness over frames and are gated with the model's map gate; per-square statistics pool every
frame of every member, each gated with the statistics gate.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .camera import open_recording
from .canvas import load_canvas
from .model import ICE_NM, RANGE_NM, gate, load_predictor, resolve_device
from .squares import (CONTEXT_PX, DETECTOR_DIVISOR, MODEL_SIZE, SquareGeometry, camera_crop, crop_canvas_coordinates, find_grid_squares, quad_side,
                      select_frames, to_crop_matrix)
from .stabilize import stabilize_recording

LOW_NM, HIGH_NM = RANGE_NM
BIN_EDGES = np.arange(LOW_NM, HIGH_NM + 5.0, 5.0)


def detect_squares(projection: np.ndarray) -> tuple[list[SquareGeometry], dict]:
    quads, cells = find_grid_squares(projection / DETECTOR_DIVISOR)
    if not len(quads):
        raise ValueError("no grid squares detected on the mean projection")
    side = int(round(float(np.median([quad_side(q) for q in quads]))))
    if side + 2 * CONTEXT_PX > MODEL_SIZE:
        raise ValueError(f"grid square side {side} px plus context exceeds the {MODEL_SIZE} px model input")
    squares = [SquareGeometry(k, (int(c[0]), int(c[1])), side, q.astype(np.float64), to_crop_matrix(q, side)) for k, (q, c) in enumerate(zip(quads, cells))]
    return squares, {"detected": len(quads), "side_px": side}


def choose_frames(selected: list[tuple[int, int, float]], per_square: int) -> list[tuple[int, int]]:
    """Up to ``per_square`` frames per square, evenly spread over its eligible frames."""
    by_square: dict[int, list[int]] = {}
    for square_id, frame, _ in selected:
        by_square.setdefault(square_id, []).append(frame)
    chosen = []
    for square_id, frames in by_square.items():
        chosen.extend((square_id, frames[k]) for k in np.linspace(0, len(frames) - 1, min(per_square, len(frames))).astype(int))
    return chosen


def combine_frames(thickness: np.ndarray, probability: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel lower median thickness and mean ice probability over the frames that saw the pixel (NaN if none)."""
    count = valid.sum(axis=0)
    ordered = np.sort(np.where(valid, thickness, np.nan), axis=0)
    median = np.take_along_axis(ordered, (np.maximum(count, 1) - 1)[None] // 2, axis=0)[0]
    with np.errstate(all="ignore"):
        mean_probability = np.where(count > 0, np.nansum(np.where(valid, probability, 0.0), axis=0) / np.maximum(count, 1), np.nan)
    return np.where(count > 0, median, np.nan).astype(np.float32), mean_probability.astype(np.float32)


def square_statistics(interior: np.ndarray, frames: np.ndarray) -> dict:
    """Statistics of the gated per-frame values pooled over a square's interior; histogram counts are averaged over
    the frames and members."""
    values = frames[np.isfinite(frames)]
    in_range = values[(values >= LOW_NM) & (values <= HIGH_NM)]
    row = {
        "seen_fraction": float(np.isfinite(interior).mean()),
        "ice_fraction": float(np.mean(values >= ICE_NM)) if values.size else float("nan"),
        "thin_ice_fraction_15_150nm": float(in_range.size / values.size) if values.size else float("nan"),
        "thick_fraction_above_150nm": float(np.mean(values > HIGH_NM)) if values.size else float("nan"),
    }
    for name, q in (("p10", 10), ("median", 50), ("p90", 90)):
        row[f"{name}_nm_15_150"] = float(np.percentile(in_range, q)) if in_range.size else float("nan")
    row["mean_nm_15_150"] = float(in_range.mean()) if in_range.size else float("nan")
    row["histogram"] = np.histogram(in_range, bins=BIN_EDGES)[0] / len(frames)
    return row


def paste(mosaic: np.ndarray, expanded_map: np.ndarray, square: SquareGeometry) -> None:
    """Place a square's map (expanded-crop frame, NaN outside its interior) back onto the canvas."""
    e = square.expanded
    corners = np.c_[np.array([[0, 0], [e - 1, 0], [0, e - 1], [e - 1, e - 1]], float), np.ones(4)] @ np.linalg.inv(square.to_crop).T
    corners = corners[:, :2] / corners[:, 2:]
    x0, y0 = np.floor(corners.min(axis=0)).astype(int) - 1
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, mosaic.shape[1]), min(y1, mosaic.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    shift = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
    window = cv2.warpPerspective(expanded_map, square.to_crop @ shift, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    np.copyto(mosaic[y0:y1, x0:x1], window, where=np.isfinite(window))


def render(mosaic: np.ndarray, path: Path, vmax: float = 300.0) -> None:
    image = cv2.applyColorMap(np.clip(np.nan_to_num(mosaic, nan=0.0) / vmax * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    image[~np.isfinite(mosaic)] = (128, 128, 128)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"cannot encode {path}")
    encoded.tofile(path)


def write_csv(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, required=True, help="folder with the recording's TIFF frames")
    parser.add_argument("--model", type=Path, required=True, help="ensemble manifest (weights/ensemble.json) or a member checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the results")
    parser.add_argument("--stabilization", type=Path, help="reuse a stabilisation folder (poses.csv, mean_projection.npy)")
    parser.add_argument("--frames-per-square", type=int, default=16, help="default: %(default)s, the number the gates were tuned for")
    parser.add_argument("--batch-size", type=int, default=64, help="crops per GPU batch (default: %(default)s)")
    parser.add_argument("--device", default="cuda", help="default: %(default)s if available, else cpu")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.monotonic()
    device = resolve_device(args.device)
    recording = open_recording(args.recording)
    predictor = load_predictor(args.model, device)
    stabilization = args.stabilization
    if stabilization is None:
        stabilization = args.output / "stabilization"
        stabilize_recording(recording.directory, stabilization, str(device))
    canvas, measured = load_canvas(stabilization, recording)
    squares, detection = detect_squares(np.load(Path(stabilization) / "mean_projection.npy"))
    print(f"{detection['detected']} squares detected, side {detection['side_px']} px", flush=True)
    chosen = choose_frames(select_frames(squares, np.eye(3), canvas, recording.read(0).shape, measured), args.frames_per_square)
    if not chosen:
        raise ValueError(f"no grid square is at least 60% in view in any frame of {recording.directory}")

    canvas_xy = {s.square_id: crop_canvas_coordinates(s, np.eye(3)) for s in squares}
    by_frame: dict[int, list[int]] = {}
    for square_id, frame in chosen:
        by_frame.setdefault(frame, []).append(square_id)
    per_square: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    batch, keys = [], []

    def flush() -> None:
        if not batch:
            return
        thickness, probability = predictor.thickness_and_probability(np.stack(batch))
        for k, (square_id, valid) in enumerate(keys):
            o, e = squares[square_id].model_offset, squares[square_id].expanded
            per_square.setdefault(square_id, []).append((thickness[k, :, o : o + e, o : o + e], probability[k, :, o : o + e, o : o + e], valid))
        batch.clear()
        keys.clear()

    for count, frame in enumerate(sorted(by_frame)):
        raw = recording.read(frame).astype(np.float32)
        for square_id in by_frame[frame]:
            crop, valid = camera_crop(raw, squares[square_id], np.eye(3), canvas, frame, canvas_xy[square_id])
            batch.append(crop.astype(np.float32))
            keys.append((square_id, valid))
            if len(batch) == args.batch_size:
                flush()
        if count % 200 == 0:
            print(f"frames {count + 1}/{len(by_frame)}", flush=True)
    flush()

    mosaic = np.full((canvas.height, canvas.width), np.nan, np.float32)
    rows, histograms, maps = [], [], {}
    for square in squares:
        frames = per_square.get(square.square_id)
        if not frames:
            continue
        thickness = np.stack([f[0] for f in frames])
        probability = np.stack([f[1] for f in frames])
        valid = np.stack([f[2] for f in frames])
        median, mean_probability = combine_frames(thickness.mean(1), probability.mean(1), valid)
        inner = slice(CONTEXT_PX, CONTEXT_PX + square.side)
        interior = gate(median, mean_probability, predictor.map_gate)[inner, inner]
        per_frame = np.where(valid[:, None], gate(thickness, probability, predictor.stats_gate), np.nan)[:, :, inner, inner]
        stats = square_statistics(interior, per_frame.reshape(-1, square.side, square.side))
        histogram = stats.pop("histogram")
        centre = square.quad.mean(axis=0)
        rows.append({"square_id": square.square_id, "cell_n": square.cell[0], "cell_m": square.cell[1], "centre_x": round(float(centre[0]), 1),
                     "centre_y": round(float(centre[1]), 1), "frames": len(frames), **{k: round(v, 4) for k, v in stats.items()}})
        histograms.append([square.square_id, *np.round(histogram, 1).tolist()])
        maps[f"square_{square.square_id}_thickness_nm"] = interior
        maps[f"square_{square.square_id}_ice_probability"] = mean_probability[inner, inner]
        expanded = np.full((square.expanded, square.expanded), np.nan, np.float32)
        expanded[inner, inner] = interior
        paste(mosaic, expanded, square)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "squares.csv", list(rows[0]), [list(r.values()) for r in rows])
    write_csv(args.output / "histograms.csv", ["square_id", *[f"{a:.0f}-{b:.0f}nm" for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])]], histograms)
    np.savez_compressed(args.output / "square_maps.npz", **maps)
    np.save(args.output / "grid_thickness_nm.npy", mosaic)
    render(mosaic, args.output / "grid_thickness.png")
    run = {"version": __version__, "recording": str(recording.directory.resolve()), "stabilization": str(Path(stabilization).resolve()),
           "model": predictor.source, "map_gate": predictor.map_gate, "stats_gate": predictor.stats_gate, "frames_per_square": args.frames_per_square,
           "detection": detection, "squares_predicted": len(rows), "crops": len(chosen), "seconds": round(time.monotonic() - started)}
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "squares": len(rows), "crops": len(chosen), "seconds": run["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
