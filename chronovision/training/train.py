"""Train one Chronovision member.

ImageNet initialisation; recording ~ sqrt(squares), square and frame uniform; rotations and flips only; AdamW with
warm-up and cosine decay; bf16 autocast; EMA weights. Every --eval-every samples the EMA model is scored per
validation square and the gate is tuned on validation; best.pth keeps the lowest 3-validation running mean of the
selection score. Training stops early when that running mean has not improved for 5 validations, from the 8th
validation on. The test split is never read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torchvision.models import ResNet101_Weights

from .. import __version__
from ..model import Network, autocast, member_payload, resolve_device
from . import losses
from .data import DatasetIndex, HierarchicalSampler, PairDataset, evaluation_items, normalisation
from .metrics import SquareAccumulator

LR_ENCODER = 1e-4
LR_HEAD = 4e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 1500
EMA_DECAY = 0.999
CLIP_NORM = 2.0
BALANCE_STEPS = 1000
PATIENCE = 5
MIN_EVALUATIONS = 8
VALIDATION_FRAMES = 8


def imagenet_network(mean_target: float, std_target: float, weights: Path | None) -> Network:
    """The network with ImageNet ResNet-101 weights in the encoder (fc dropped, conv1 averaged over RGB)."""
    network = Network(mean_target, std_target)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    else:
        state = ResNet101_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    state["conv1.weight"] = state["conv1.weight"].mean(dim=1, keepdim=True)
    missing, unexpected = network.encoder.load_state_dict(state, strict=False)
    if [k for k in missing if not k.endswith("num_batches_tracked")] or unexpected:
        raise RuntimeError(f"ImageNet encoder mismatch: missing {missing}, unexpected {unexpected}")
    return network


def parameter_groups(network: Network) -> list[dict]:
    """Encoder and head learning rates; weight decay on convolution weights only."""
    groups = {(part, decay): [] for part in ("encoder", "head") for decay in (True, False)}
    for name, parameter in network.named_parameters():
        groups[("encoder" if name.startswith("encoder.") else "head", parameter.ndim >= 2)].append(parameter)
    return [{"params": params, "lr": LR_ENCODER if part == "encoder" else LR_HEAD, "weight_decay": WEIGHT_DECAY if decay else 0.0}
            for (part, decay), params in groups.items() if params]


def warmup_cosine(step: int, warmup: int, total: int, floor: float = 0.01) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(network, loader, device) -> dict:
    network.eval()
    accumulator = SquareAccumulator()
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with autocast(device):
            outputs = network(batch["input"].contiguous(memory_format=torch.channels_last))
        accumulator.add(outputs, batch["target"], batch["valid"], batch["interior"], batch["square"])
    return accumulator.summarize(accumulator.tune_gate())


def atomic_save(payload, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="assembled dataset folder")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the run")
    parser.add_argument("--max-samples", type=int, default=2_400_000, help="training length in samples (default: %(default)s)")
    parser.add_argument("--eval-every", type=int, default=120_000, help="training samples between validations (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=1, help="default: %(default)s")
    parser.add_argument("--imagenet-weights", type=Path, help="a torchvision resnet101-*.pth (default: download IMAGENET1K_V2)")
    parser.add_argument("--batch-size", type=int, default=64, help="default: %(default)s")
    parser.add_argument("--workers", type=int, default=8, help="data-loading processes (default: %(default)s)")
    parser.add_argument("--resume", action="store_true", help="continue from <output>/last.pth")
    parser.add_argument("--device", default="cuda", help="default: %(default)s if available, else cpu")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to overwrite {args.output} (use --resume to continue)")
    device = resolve_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset = DatasetIndex(args.dataset)
    train_squares, val_squares = dataset.split("train"), dataset.split("val")
    norm = normalisation(dataset, train_squares, seed=args.seed)
    network = imagenet_network(norm["mean_target"], norm["std_target"], args.imagenet_weights).to(device).to(memory_format=torch.channels_last)
    ema = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    optimizer = torch.optim.AdamW(parameter_groups(network))
    total_steps = args.max_samples // args.batch_size
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_cosine(step, WARMUP_STEPS, total_steps))
    balancer = losses.LossBalancer(freeze_step=BALANCE_STEPS)
    sampler = HierarchicalSampler(train_squares, (args.eval_every // args.batch_size) * args.batch_size, seed=args.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(PairDataset(dataset, train_squares, norm["mean_input"], norm["std_input"], augment=True), batch_size=args.batch_size,
                              sampler=sampler, drop_last=True, num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    val_items = evaluation_items(val_squares, VALIDATION_FRAMES)
    val_loader = DataLoader(PairDataset(dataset, val_squares, norm["mean_input"], norm["std_input"], augment=False, items=val_items), batch_size=128,
                            num_workers=min(4, args.workers), pin_memory=pin)

    step, samples, round_index = 0, 0, 0
    best_score, since_best, recent = float("inf"), 0, deque(maxlen=3)
    if args.resume and (args.output / "last.pth").exists():
        state = torch.load(args.output / "last.pth", map_location="cpu", weights_only=False)
        network.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        balancer.load_state_dict(state["balancer"])
        step, samples, round_index, norm = state["step"], state["samples"], state["round"], state["norm"]
        best_score, since_best, recent = state["best_score"], state["since_best"], deque(state["recent"], maxlen=3)
    config = {"version": __version__, "args": {k: str(v) for k, v in vars(args).items()}, "normalisation": norm, "total_steps": total_steps,
              "train_squares": len(train_squares), "val_squares": len(val_squares), "val_items": len(val_items)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"event": "start", "device": str(device), **{k: v for k, v in config.items() if k != "args"}}), flush=True)
    imagenet = args.imagenet_weights.name if args.imagenet_weights else "torchvision IMAGENET1K_V2"

    started = time.monotonic()
    while step < total_steps:
        network.train()
        sampler.set_epoch(round_index)
        sums: dict[str, float] = {}
        count = 0
        for batch in train_loader:
            if step >= total_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast(device):
                outputs = network(batch["input"].contiguous(memory_format=torch.channels_last))
            parts = losses.components(outputs, batch["target"], batch["valid"], batch["interior"])
            loss = balancer(parts)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), CLIP_NORM)
            optimizer.step()
            scheduler.step()
            ema.update_parameters(network)
            step, samples, count = step + 1, samples + args.batch_size, count + 1
            for k, v in {"loss": loss, **parts}.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            if step % 200 == 0:
                print(json.dumps({"event": "train", "step": step, "samples": samples, "lr": scheduler.get_last_lr()[0],
                                  "seconds": round(time.monotonic() - started), **{k: round(v / count, 5) for k, v in sums.items()}}), flush=True)

        round_index += 1
        summary = validate(ema.module, val_loader, device)["summary"]
        recent.append(summary["score"])
        running = float(np.mean(recent))
        record = {"event": "eval", "round": round_index, "step": step, "samples": samples, "running_score": running,
                  "train": {k: v / max(count, 1) for k, v in sums.items()}, **summary}
        print(json.dumps(record), flush=True)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if running < best_score:
            best_score, since_best = running, 0
            training = {"samples": samples, "steps": step, "seed": args.seed, "imagenet_weights": imagenet,
                        "validation": {k: summary[k] for k in ("score", "w1_nm", "mae_nm", "dice", "boundary_f1")}}
            atomic_save(member_payload(ema.module, norm, summary["gate_threshold"], training), args.output / "best.pth")
        else:
            since_best += 1
        atomic_save({"model": network.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "balancer": balancer.state_dict(), "step": step, "samples": samples, "round": round_index, "best_score": best_score,
                     "since_best": since_best, "recent": list(recent), "norm": norm}, args.output / "last.pth")
        if round_index >= MIN_EVALUATIONS and since_best >= PATIENCE:
            print(json.dumps({"event": "early_stop", "round": round_index, "best_running_score": best_score}), flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
