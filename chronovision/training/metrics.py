"""Per-square metrics on gated square interiors, the gate threshold and the selection score.

Every metric is computed per grid square (valid interior pixels of all its evaluated frames pooled) and averaged over
squares. W1, MAE, bias and area ratio need >= 5% and >= 200 px of true 15-150 nm ice; Dice and boundary F1 need >= 5%
true ice. Selection score S = W1 / 2 nm + MAE / 50 nm + (1 - Dice) / 0.15 + (1 - boundary F1) / 0.2, lower is better.
"""

from __future__ import annotations

import numpy as np
import torch

from ..model import ICE_NM, RANGE_NM

LOW, HIGH = RANGE_NM
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.025), 3)
MIN_FRACTION = 0.05
MIN_RANGE_PX = 200
OUTPUTS = ("ice_probability", "thickness", "regression", "ordinal")
SUMMARY_KEYS = ("w1_nm", "mae_nm", "dice", "boundary_f1", "area_ratio", "false_ice_in_vacuum", "false_ice_15_25nm_in_vacuum", "false_ice_in_empty_square",
                "bias_fused_nm", "bias_regression_nm", "bias_ordinal_nm")


def wasserstein1(a: np.ndarray, b: np.ndarray, points: int = 200) -> float:
    q = (np.arange(points) + 0.5) / points
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def _window(mask: np.ndarray, size: int, reduce, pad_value: bool) -> np.ndarray:
    pad = size // 2
    return reduce(np.lib.stride_tricks.sliding_window_view(np.pad(mask, pad, mode="constant", constant_values=pad_value), (size, size)), axis=(-2, -1))


def boundary_f1(predicted: np.ndarray, true: np.ndarray, region: np.ndarray, tolerance: int = 2) -> float:
    """F1 of ice/vacuum boundary pixels matched within ``tolerance`` px (Chebyshev) inside ``region``."""

    def boundary(mask):
        return mask & ~_window(mask, 3, np.min, True) & region

    bp, bt = boundary(predicted & region), boundary(true & region)
    if not bp.any() and not bt.any():
        return 1.0
    if not bp.any() or not bt.any():
        return 0.0
    size = 2 * tolerance + 1
    precision = float(np.mean(_window(bt, size, np.max, False)[bp]))
    recall = float(np.mean(_window(bp, size, np.max, False)[bt]))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def choose_gate(probability: np.ndarray, truth: np.ndarray) -> float:
    """Probability threshold with the best Dice whose ice area ratio is within 0.95-1.05 (else the ratio closest to 1)."""
    rows = []
    for threshold in THRESHOLDS:
        predicted = probability >= threshold
        rows.append((threshold, 2 * np.sum(predicted & truth) / max(predicted.sum() + truth.sum(), 1), predicted.sum() / max(truth.sum(), 1)))
    within = [r for r in rows if 0.95 <= r[2] <= 1.05]
    return float(max(within, key=lambda r: r[1])[0] if within else min(rows, key=lambda r: abs(np.log(max(r[2], 1e-6))))[0])


def selection_score(summary: dict) -> float:
    return float(summary["w1_nm"] / 2.0 + summary["mae_nm"] / 50.0 + (1.0 - summary["dice"]) / 0.15 + (1.0 - summary["boundary_f1"]) / 0.2)


class SquareAccumulator:
    """Collects interior pixels per square; boundary F1 is computed per frame and averaged."""

    def __init__(self):
        self.pixels: dict[int, list[np.ndarray]] = {}
        self.frames: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def add(self, outputs: dict[str, torch.Tensor], target: torch.Tensor, valid: torch.Tensor, interior: torch.Tensor, squares: torch.Tensor) -> None:
        probability, fused, regression, ordinal = (outputs[k].float().cpu().numpy()[:, 0] for k in OUTPUTS)
        truth = target.float().cpu().numpy()[:, 0]
        region = (interior * valid).cpu().numpy()[:, 0] > 0
        for b, square in enumerate(squares.cpu().numpy().tolist()):
            m = region[b]
            if not m.any():
                continue
            self.pixels.setdefault(square, []).append(np.stack([probability[b][m], fused[b][m], regression[b][m], ordinal[b][m], truth[b][m]]))
            self._add_frame(square, probability[b], truth[b], m)

    def _add_frame(self, square: int, probability: np.ndarray, truth: np.ndarray, m: np.ndarray) -> None:
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        self.frames.setdefault(square, []).append((probability[box].astype(np.float16), truth[box] >= ICE_NM, m[box]))

    def _square_pixels(self):
        for square, chunks in self.pixels.items():
            yield square, np.concatenate(chunks, axis=1)

    def tune_gate(self) -> float:
        stacked = np.concatenate([pixels for _, pixels in self._square_pixels()], axis=1)
        return choose_gate(stacked[0], stacked[4] >= ICE_NM)

    def summarize(self, threshold: float) -> dict:
        per_square = []
        for square, (p, fused, regression, ordinal, truth) in self._square_pixels():
            predicted_ice, true_ice = p >= threshold, truth >= ICE_NM
            hard = np.where(predicted_ice, np.maximum(fused, ICE_NM), 0.0)
            true_range = true_ice & (truth <= HIGH)
            pred_range = predicted_ice & (hard >= LOW) & (hard <= HIGH)
            has_ice = true_ice.mean() >= MIN_FRACTION
            has_range = true_range.sum() >= max(MIN_RANGE_PX, MIN_FRACTION * p.size)
            vacuum = ~true_ice
            row = {"square": square, "pixels": int(p.size), "true_ice_fraction": float(true_ice.mean()), "true_range_fraction": float(true_range.mean()),
                   "dice": float(2 * np.sum(predicted_ice & true_ice) / max(predicted_ice.sum() + true_ice.sum(), 1)) if has_ice else None,
                   "area_ratio": float(pred_range.sum() / max(true_range.sum(), 1)) if has_range else None,
                   "false_ice_in_vacuum": float(np.mean(predicted_ice[vacuum])) if vacuum.any() else None,
                   "false_ice_15_25nm_in_vacuum": float(np.mean(predicted_ice[vacuum] & (hard[vacuum] <= 25.0))) if vacuum.any() else None,
                   "false_ice_in_empty_square": None if has_ice else float(np.mean(predicted_ice[vacuum])) if vacuum.any() else None}
            if has_range:
                truth_in = truth[true_range]
                row["mae_nm"] = float(np.mean(np.abs(hard[true_range] - truth_in)))
                for name, values in (("fused", fused), ("regression", regression), ("ordinal", ordinal)):
                    row[f"bias_{name}_nm"] = float(np.mean(values[true_range] - truth_in))
                if pred_range.sum() >= 50:
                    row["w1_nm"] = wasserstein1(np.clip(hard[pred_range], LOW, HIGH), truth_in)
                else:
                    row["w1_nm"] = float(np.mean(np.abs(truth_in - LOW)))
            row["boundary_f1"] = float(np.mean([boundary_f1(fp >= threshold, ft, fm) for fp, ft, fm in self.frames[square]])) if has_ice else None
            per_square.append(row)

        def mean(key):
            values = [r[key] for r in per_square if r.get(key) is not None]
            return float(np.mean(values)) if values else None

        summary = {key: mean(key) for key in SUMMARY_KEYS}
        summary.update(squares=len(per_square), squares_with_ice=sum(r["dice"] is not None for r in per_square),
                       squares_with_15_150nm_ice=sum(r["area_ratio"] is not None for r in per_square), gate_threshold=threshold)
        summary["score"] = selection_score(summary)
        return {"summary": summary, "per_square": per_square}


class CompactAccumulator(SquareAccumulator):
    """Stores only probability (float16), fused thickness and truth per pixel, for many frames x members."""

    def add(self, outputs, target, valid, interior, squares) -> None:
        probability = outputs["ice_probability"].float().cpu().numpy()[:, 0]
        fused = outputs["thickness"].float().cpu().numpy()[:, 0]
        truth = target.float().cpu().numpy()[:, 0]
        region = (interior * valid).cpu().numpy()[:, 0] > 0
        for b, square in enumerate(squares.cpu().numpy().tolist()):
            m = region[b]
            if not m.any():
                continue
            self.pixels.setdefault(square, []).append((probability[b][m].astype(np.float16), fused[b][m], truth[b][m]))
            self._add_frame(square, probability[b], truth[b], m)

    def _square_pixels(self):
        for square, chunks in self.pixels.items():
            probability = np.concatenate([c[0] for c in chunks]).astype(np.float32)
            fused, truth = np.concatenate([c[1] for c in chunks]), np.concatenate([c[2] for c in chunks])
            yield square, np.stack([probability, fused, fused, fused, truth])

    def tune_gate(self) -> float:
        chunks = [c for v in self.pixels.values() for c in v]
        return choose_gate(np.concatenate([c[0] for c in chunks]), np.concatenate([c[2] >= ICE_NM for c in chunks]))

    def summarize(self, threshold: float) -> dict:
        report = super().summarize(threshold)
        for row in report["per_square"] + [report["summary"]]:
            row.pop("bias_regression_nm", None)
            row.pop("bias_ordinal_nm", None)
        return report


class FrameAggregator:
    """Buffers the frames of each square and adds one combined frame (mean probability, lower median thickness over
    the frames that saw each pixel) to an accumulator once all of them have arrived."""

    def __init__(self, expected: dict[int, int]):
        self.expected, self.buffer = expected, {}

    def add(self, accumulator: SquareAccumulator, outputs, target, valid, interior, squares) -> None:
        for b, square in enumerate(squares.tolist()):
            entry = self.buffer.setdefault(square, [])
            entry.append(({k: outputs[k][b, 0].float().cpu() for k in OUTPUTS}, target[b, 0].cpu(), valid[b, 0].cpu(), interior[b, 0].cpu()))
            if len(entry) == self.expected[square]:
                frames = self.buffer.pop(square)
                seen = torch.stack([f[2] for f in frames]) > 0
                count = seen.sum(0)
                combined = {"ice_probability": (torch.stack([f[0]["ice_probability"] for f in frames]) * seen).sum(0) / count.clamp_min(1)}
                for key in ("thickness", "regression", "ordinal"):
                    combined[key] = torch.nan_to_num(torch.stack([f[0][key] for f in frames]).masked_fill(~seen, float("nan")).nanmedian(0).values, nan=0.0)
                any_seen = (count > 0).float()
                region = (torch.stack([f[3] for f in frames]).amax(0) > 0).float() * any_seen
                accumulator.add({k: v[None, None] for k, v in combined.items()}, frames[0][1][None, None], any_seen[None, None], region[None, None],
                                torch.tensor([square]))


def expected_frames(items: list[tuple[int, int]]) -> dict[int, int]:
    expected: dict[int, int] = {}
    for position, _ in items:
        expected[position] = expected.get(position, 0) + 1
    return expected


def bootstrap(per_square: list[dict], keys=SUMMARY_KEYS, samples: int = 1000, seed: int = 0) -> dict:
    """95% confidence intervals of the per-square means, resampling squares."""
    rng = np.random.default_rng(seed)
    out = {}
    for key in keys:
        values = np.array([r.get(key) for r in per_square if r.get(key) is not None], float)
        if values.size >= 2:
            means = values[rng.integers(0, values.size, (samples, values.size))].mean(axis=1)
            out[key] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out
