"""Score a model (ensemble manifest or member checkpoint) on a dataset split as chronovision-predict uses it.

per_frame:  every frame of every member gated with the statistics gate and pooled per square (gives W1);
aggregated: members averaged per frame, then mean probability and lower median thickness over the frames, gated with
            the map gate (gives MAE, Dice, boundary F1 and the rest);
deploy:     W1 of per_frame with the other metrics of aggregated.
Gates come from the model and are never tuned on the reported split. 95% confidence intervals resample squares.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import __version__
from ..model import ICE_NM, load_predictor, resolve_device
from .data import DatasetIndex, PairDataset, evaluation_items
from .metrics import HIGH, LOW, OUTPUTS, CompactAccumulator, FrameAggregator, SquareAccumulator, bootstrap, expected_frames, selection_score

MAP_KEYS = ("mae_nm", "dice", "boundary_f1", "area_ratio", "false_ice_in_vacuum", "false_ice_15_25nm_in_vacuum", "false_ice_in_empty_square",
            "bias_fused_nm")
CALIBRATION_EDGES = (15, 30, 45, 60, 75, 90, 105, 120, 135, 150)


def deploy_accumulators(predictor, dataset: DatasetIndex, split: str, frames_per_square: int, batch_size: int, workers: int):
    """Pooled per-frame accumulator (every member) and combined-map accumulator (members averaged) for a split."""
    squares = dataset.split(split)
    if not squares:
        raise ValueError(f"the dataset has no {split} squares")
    items = evaluation_items(squares, frames_per_square)
    loader = DataLoader(PairDataset(dataset, squares, 0.0, 1.0, augment=False, items=items), batch_size=batch_size, num_workers=workers)
    per_frame, maps, aggregator = CompactAccumulator(), SquareAccumulator(), FrameAggregator(expected_frames(items))
    for batch in loader:
        outputs = predictor.outputs(batch["input"].to(predictor.device))
        labels = (batch["target"], batch["valid"], batch["interior"], batch["square"])
        for member_outputs in outputs:
            per_frame.add(member_outputs, *labels)
        aggregator.add(maps, {k: torch.stack([o[k] for o in outputs]).mean(0) for k in OUTPUTS}, *labels)
    return per_frame, maps


def calibration(accumulator: SquareAccumulator, threshold: float) -> dict:
    """Gated map thickness minus truth on true 15-150 nm pixels kept as ice, by true thickness; share gated to vacuum."""
    stacked = np.concatenate([np.concatenate(v, axis=1) for v in accumulator.pixels.values()], axis=1)
    probability, fused, truth = stacked[0], stacked[1], stacked[4]
    in_range = (truth >= LOW) & (truth <= HIGH)
    kept = in_range & (probability >= threshold)
    error = np.maximum(fused, ICE_NM) - truth
    bins = {}
    for a, b in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        selected = kept & (truth >= a) & (truth < b)
        bins[f"{a}-{b}"] = float(error[selected].mean()) if selected.any() else None
    return {"true_15_150_pixels": int(in_range.sum()), "gated_to_vacuum": float(1.0 - kept.sum() / max(in_range.sum(), 1)), "bias_by_truth_nm": bins}


def deploy_metrics(per_frame: dict, aggregated: dict) -> dict:
    deploy = {"w1_nm": per_frame["summary"]["w1_nm"], **{k: aggregated["summary"][k] for k in MAP_KEYS}}
    deploy["score"] = selection_score(deploy)
    return deploy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="assembled dataset folder")
    parser.add_argument("--model", type=Path, required=True, help="ensemble manifest or member checkpoint")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--frames-per-square", type=int, default=16, help="default: %(default)s")
    parser.add_argument("--batch-size", type=int, default=64, help="default: %(default)s")
    parser.add_argument("--workers", type=int, default=4, help="data-loading processes (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    predictor = load_predictor(args.model, resolve_device())
    dataset = DatasetIndex(args.dataset)
    with torch.no_grad():
        frame_accumulator, map_accumulator = deploy_accumulators(predictor, dataset, args.split, args.frames_per_square, args.batch_size, args.workers)
    per_frame = frame_accumulator.summarize(predictor.stats_gate)
    calibrated = calibration(map_accumulator, predictor.map_gate)
    aggregated = map_accumulator.summarize(predictor.map_gate)
    deploy = deploy_metrics(per_frame, aggregated)
    confidence = {"w1_nm": bootstrap(per_frame["per_square"]).get("w1_nm"), **{k: v for k, v in bootstrap(aggregated["per_square"]).items() if k in MAP_KEYS}}
    report = {"version": __version__, "model": predictor.source, "split": args.split, "frames_per_square": args.frames_per_square,
              "squares_index_sha256": dataset.manifest.get("squares_index_sha256"), "map_gate": predictor.map_gate, "stats_gate": predictor.stats_gate,
              "deploy": deploy, "deploy_confidence_95": confidence, "per_frame": per_frame, "aggregated": aggregated, "map_calibration": calibrated}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"split": args.split, "squares": aggregated["summary"]["squares"], **{k: None if v is None else round(v, 4) for k, v in deploy.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
