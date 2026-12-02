"""Masked training losses: ice mask, pixel thickness, two-hot ordinal and a per-square soft CDF over 15-150 nm."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..model import ICE_NM, ORDINAL_CENTERS, RANGE_NM

TARGET_MAX_NM = 600.0
RING_WEIGHT = 0.5
RATIOS = {"mask": 0.3, "pixel": 0.3, "ordinal": 0.2, "cdf": 0.2}


def masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def mask_loss(logits: torch.Tensor, probability: torch.Tensor, ice: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """BCE over valid pixels plus 0.5 x soft Dice per image."""
    bce = masked_mean(F.binary_cross_entropy_with_logits(logits, ice, reduction="none"), valid)
    p, t = probability * valid, ice * valid
    dice = 1.0 - (2.0 * (p * t).sum(dim=(1, 2, 3)) + 1e-6) / (p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1e-6)
    has = valid.sum(dim=(1, 2, 3)) > 0
    return bce + 0.5 * (dice[has].mean() if has.any() else dice.sum() * 0.0)


def pixel_loss(prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """SmoothL1 (beta 5 nm) of the fused thickness on ice pixels, target clamped to 15-600 nm."""
    error = prediction - target.clamp(ICE_NM, TARGET_MAX_NM)
    per_pixel = F.smooth_l1_loss(error, torch.zeros_like(error), beta=5.0, reduction="none")
    return masked_mean(per_pixel, weight * (target >= ICE_NM).float())


def two_hot(target: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Soft labels on the two nearest ordinal centres whose expectation equals the target."""
    t = target[:, 0].clamp(float(centers[0]), float(centers[-1]))
    upper = torch.searchsorted(centers, t.contiguous()).clamp(1, len(centers) - 1)
    lower = upper - 1
    c_low, c_high = centers[lower], centers[upper]
    w_high = ((t - c_low) / (c_high - c_low)).clamp(0.0, 1.0)
    labels = torch.zeros(t.shape[0], len(centers), *t.shape[1:], device=target.device, dtype=target.dtype)
    labels.scatter_(1, lower[:, None], (1.0 - w_high)[:, None])
    labels.scatter_add_(1, upper[:, None], w_high[:, None])
    return labels


def ordinal_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    centers = torch.tensor(ORDINAL_CENTERS, device=target.device, dtype=torch.float32)
    per_pixel = -(two_hot(target.float(), centers) * F.log_softmax(logits.float(), dim=1)).sum(dim=1, keepdim=True)
    return masked_mean(per_pixel, weight * (target >= ICE_NM).float())


def soft_cdf_loss(prediction: torch.Tensor, probability: torch.Tensor, target: torch.Tensor, region: torch.Tensor, temperature: float = 3.0) -> torch.Tensor:
    """Per image: soft CDF distance over 15-150 nm (predicted pixels weighted by the detached ice probability)
    plus half the in-range area fraction error."""
    batch = prediction.shape[0]
    low, high = RANGE_NM
    pred, true, region = prediction.reshape(batch, -1), target.reshape(batch, -1), region.reshape(batch, -1)
    pred_w = probability.detach().reshape(batch, -1) * region * torch.sigmoid((pred - low) / temperature) * torch.sigmoid((high - pred) / temperature)
    true_w = (true >= ICE_NM).float() * region * ((true >= low) & (true <= high)).float()
    thresholds = torch.linspace(low, high, 28, device=prediction.device)[None, :, None]
    pred_cdf = (torch.sigmoid((thresholds - pred[:, None]) / temperature) * pred_w[:, None]).sum(2) / pred_w.sum(1, keepdim=True).clamp_min(1.0)
    true_cdf = (torch.sigmoid((thresholds - true[:, None]) / temperature) * true_w[:, None]).sum(2) / true_w.sum(1, keepdim=True).clamp_min(1.0)
    has = (true_w.sum(1) > 0) & (region.sum(1) > 0)
    if not has.any():
        return prediction.sum() * 0.0
    area = region.sum(1).clamp_min(1.0)
    return ((pred_cdf - true_cdf).abs().mean(1) + 0.5 * (pred_w.sum(1) / area - true_w.sum(1) / area).abs())[has].mean()


def components(outputs: dict, target: torch.Tensor, valid: torch.Tensor, interior: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unweighted loss components; the context ring counts half in the pixel and ordinal terms."""
    weight = valid * torch.where(interior > 0, 1.0, RING_WEIGHT)
    return {"mask": mask_loss(outputs["ice_logits"], outputs["ice_probability"], (target >= ICE_NM).float(), valid),
            "pixel": pixel_loss(outputs["thickness"], target, weight),
            "ordinal": ordinal_loss(outputs["ordinal_logits"], target, weight),
            "cdf": soft_cdf_loss(outputs["thickness"], outputs["ice_probability"], target, interior * valid)}


class LossBalancer:
    """Weights that make the components contribute in fixed ratios, from running means until ``freeze_step``."""

    def __init__(self, freeze_step: int, ratios: dict[str, float] = RATIOS, momentum: float = 0.98):
        self.ratios, self.freeze_step, self.momentum = dict(ratios), freeze_step, momentum
        self.running: dict[str, float] = {}
        self.step = 0

    def weights(self) -> dict[str, float]:
        return {k: (r / max(self.running.get(k, 1.0), 1e-8) if r else 0.0) for k, r in self.ratios.items()}

    def __call__(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.step < self.freeze_step:
            for k, v in raw.items():
                value = float(v.detach())
                self.running[k] = value if k not in self.running else self.momentum * self.running[k] + (1 - self.momentum) * value
        self.step += 1
        weights = self.weights()
        return sum(weights[k] * raw[k] for k in raw if weights.get(k))

    def state_dict(self) -> dict:
        return {"ratios": self.ratios, "running": self.running, "step": self.step, "freeze_step": self.freeze_step}

    def load_state_dict(self, state: dict) -> None:
        self.ratios, self.running, self.step, self.freeze_step = state["ratios"], state["running"], state["step"], state["freeze_step"]
