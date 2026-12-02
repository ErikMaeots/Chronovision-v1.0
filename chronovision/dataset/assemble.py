"""Assemble the training dataset from pair exports, split by physical grid square.

test: every square of the test recording(s).  val: about 20% of the train-usable squares of every other recording, in
seeded random blocks of 3 x 3 atlas lattice cells.  train: the remaining train-usable squares.  Squares that are not
train-usable are listed as excluded.  All frames of a square stay in one split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

from ..model import sha256_file

ARRAYS = ("camera.npy", "camera_valid_packed.npy", "thickness_nm.npy", "thickness_valid.npy", "target_consistent.npy")
METADATA = ("samples.csv", "squares.csv", "square_geometry.json", "export.json")
SPLITS = ("train", "val", "test", "excluded")


def recording_number(name: str) -> int:
    """Trailing number of a recording name (grid12 -> 12), else a stable hash; it seeds the recording's split."""
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else zlib.crc32(name.encode())


def assign_splits(squares: list[dict], test: bool, val_fraction: float, block: int, seed) -> dict[int, str]:
    if test:
        return {int(s["square_id"]): "test" for s in squares}
    usable = [s for s in squares if s["train_usable"] == "1"]
    blocks: dict[tuple[int, int], list[int]] = {}
    for s in usable:
        blocks.setdefault((int(s["cell_n"]) // block, int(s["cell_m"]) // block), []).append(int(s["square_id"]))
    order = sorted(blocks)
    np.random.default_rng(seed).shuffle(order)
    val: set[int] = set()
    for key in order:
        if len(val) >= val_fraction * len(usable):
            break
        val.update(blocks[key])
    return {int(s["square_id"]): ("excluded" if s["train_usable"] != "1" else "val" if int(s["square_id"]) in val else "train") for s in squares}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports", type=Path, required=True, help="folder with one <recording>/pairs export per recording")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the dataset")
    parser.add_argument("--test", nargs="+", required=True, help="recording(s) whose squares form the test split")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="default: %(default)s")
    parser.add_argument("--block", type=int, default=3, help="side of the validation blocks in lattice cells (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=20261016, help="default: %(default)s")
    parser.add_argument("--link", action="store_true", help="hard-link the arrays instead of copying them")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    recordings = sorted((p.parent.parent.name for p in args.exports.glob("*/pairs/export.json")), key=lambda name: (recording_number(name), name))
    if not recordings:
        raise FileNotFoundError(f"no <recording>/pairs/export.json in {args.exports}")
    unknown = sorted(set(args.test) - set(recordings))
    if unknown:
        raise ValueError(f"test recordings without an export in {args.exports}: {unknown}")
    samples_of = {name: json.loads((args.exports / name / "pairs" / "export.json").read_text(encoding="utf-8")).get("sample") for name in recordings}
    claimed = [s for s in samples_of.values() if s is not None]
    if len(set(claimed)) != len(claimed):
        raise ValueError(f"an EM sample is paired with more than one recording: {samples_of}")

    args.output.mkdir(parents=True, exist_ok=True)
    index_rows, per_recording, files = [], {}, {}
    started = time.monotonic()
    for recording in recordings:
        source = args.exports / recording / "pairs"
        with (source / "squares.csv").open(encoding="utf-8") as handle:
            squares = list(csv.DictReader(handle))
        if len({(s["cell_n"], s["cell_m"]) for s in squares}) != len(squares):
            raise ValueError(f"{recording}: duplicate atlas lattice cells")
        splits = assign_splits(squares, recording in args.test, args.val_fraction, args.block, (args.seed, recording_number(recording)))
        frames: dict[int, int] = {}
        with (source / "samples.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                frames[int(row["square_id"])] = frames.get(int(row["square_id"]), 0) + 1
        for s in squares:
            sid = int(s["square_id"])
            index_rows.append({"recording": recording, "em_sample": samples_of[recording], "square_id": sid, "cell_n": int(s["cell_n"]),
                               "cell_m": int(s["cell_m"]), "split": splits[sid], "train_usable": int(s["train_usable"]), "frames": frames.get(sid, 0),
                               "usable_interior_fraction": float(s["usable_interior_fraction"]), "liquid_pattern": int(s["liquid_pattern"]),
                               "contamination_fraction": float(s["contamination_fraction"]), "broken_after_fraction": float(s["broken_after_fraction"]),
                               "refine_method_x": s["refine_method_x"], "refine_method_y": s["refine_method_y"]})
        per_recording[recording] = {"em_sample": samples_of[recording], **{split: {"squares": sum(v == split for v in splits.values()),
                                    "frames": sum(frames.get(k, 0) for k, v in splits.items() if v == split)} for split in SPLITS if split in splits.values()}}
        destination = args.output / recording
        destination.mkdir()
        for name in METADATA + ARRAYS:
            if args.link and name in ARRAYS:
                os.link(source / name, destination / name)
            else:
                shutil.copyfile(source / name, destination / name)
        files[recording] = {name: (destination / name).stat().st_size for name in sorted(p.name for p in destination.iterdir())}
        print(json.dumps({"recording": recording, "seconds": round(time.monotonic() - started), **per_recording[recording]}, default=str), flush=True)

    with (args.output / "squares_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    totals = {split: {"squares": sum(r["split"] == split for r in index_rows), "frames": sum(r["frames"] for r in index_rows if r["split"] == split)}
              for split in SPLITS}
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "square_id": "(recording, cell_n, cell_m) atlas lattice cell",
                "split_rule": {"test_recordings": args.test, "val_fraction": args.val_fraction, "block_cells": args.block, "seed": args.seed},
                "totals": totals, "recordings": per_recording, "squares_index_sha256": sha256_file(args.output / "squares_index.csv"), "file_bytes": files}
    (args.output / "dataset.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "totals": totals}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
