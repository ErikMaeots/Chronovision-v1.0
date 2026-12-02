"""Build an ensemble manifest from member checkpoints: tune its two gates on the validation split.

The map gate is tuned on the combined maps (members averaged per frame, then combined over frames) and the statistics
gate on every frame of every member pooled per square, the two ways chronovision-predict uses the members.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from ..model import ENSEMBLE_FORMAT, Predictor, load_member, resolve_device, sha256_file
from .data import DatasetIndex
from .evaluate import deploy_accumulators, deploy_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="assembled dataset folder")
    parser.add_argument("--members", type=Path, nargs="+", required=True, help="member checkpoints (best.pth of each training run)")
    parser.add_argument("--output", type=Path, required=True, help="new manifest, e.g. my_ensemble/ensemble.json")
    parser.add_argument("--copy", action="store_true", help="copy the members next to the manifest as member_<k>.pth")
    parser.add_argument("--frames-per-square", type=int, default=16, help="default: %(default)s")
    parser.add_argument("--batch-size", type=int, default=64, help="default: %(default)s")
    parser.add_argument("--workers", type=int, default=4, help="data-loading processes (default: %(default)s)")
    args = parser.parse_args(argv)
    targets = [args.output.parent / f"member_{k}.pth" for k in range(len(args.members))] if args.copy else list(args.members)
    if args.output.exists() or (args.copy and any(target.exists() for target in targets)):
        raise FileExistsError(f"refusing to overwrite {args.output} or the members next to it")
    device = resolve_device()
    predictor = Predictor([load_member(path, device) for path in args.members], 0.5, 0.5)
    with torch.no_grad():
        frame_accumulator, map_accumulator = deploy_accumulators(predictor, DatasetIndex(args.dataset), "val", args.frames_per_square, args.batch_size,
                                                                 args.workers)
    per_frame = frame_accumulator.summarize(frame_accumulator.tune_gate())
    aggregated = map_accumulator.summarize(map_accumulator.tune_gate())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    members = []
    for source, target in zip(args.members, targets):
        if args.copy:
            shutil.copy2(source, target)
        try:
            relative = Path(os.path.relpath(target.resolve(), args.output.parent.resolve())).as_posix()
        except ValueError:
            relative = target.resolve().as_posix()
        members.append({"path": relative, "sha256": sha256_file(target)})
    validation = {**deploy_metrics(per_frame, aggregated), "frames_per_square": args.frames_per_square, "squares": aggregated["summary"]["squares"]}
    manifest = {"format": ENSEMBLE_FORMAT, "members": members, "map_gate": aggregated["summary"]["gate_threshold"],
                "stats_gate": per_frame["summary"]["gate_threshold"], "validation": validation}
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "members"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
