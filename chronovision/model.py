"""The Chronovision network, its checkpoints and ensembles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet101
from torchvision.models._utils import IntermediateLayerGetter

ORDINAL_CENTERS = (20.0, 30.0, 40.0, 50.0, 62.5, 80.0, 105.0, 140.0, 190.0, 260.0, 400.0, 750.0)
ICE_NM = 15.0
RANGE_NM = (15.0, 150.0)
REGRESSION_WEIGHT = 0.25
CHECKPOINT_FORMAT = "chronovision-member-1"
ENSEMBLE_FORMAT = "chronovision-ensemble-1"


def _group_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _conv_gn_relu(in_channels: int, out_channels: int, kernel: int = 3, dilation: int = 1) -> nn.Sequential:
    padding = 0 if kernel == 1 else dilation
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=padding, dilation=dilation, bias=False),
                         _group_norm(out_channels), nn.ReLU(inplace=True))


class ConvGNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = _conv_gn_relu(in_channels, out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class ASPP(nn.Module):
    def __init__(self, in_channels: int = 2048, out_channels: int = 256, dilations: tuple[int, int, int] = (1, 2, 3), dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = _conv_gn_relu(in_channels, out_channels, kernel=1)
        self.conv2 = _conv_gn_relu(in_channels, out_channels, dilation=dilations[0])
        self.conv3 = _conv_gn_relu(in_channels, out_channels, dilation=dilations[1])
        self.conv4 = _conv_gn_relu(in_channels, out_channels, dilation=dilations[2])
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_pool = _conv_gn_relu(in_channels, out_channels, kernel=1)
        self.project = nn.Sequential(nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False), _group_norm(out_channels),
                                     nn.ReLU(inplace=True), nn.Dropout(dropout))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        pooled = F.interpolate(self.conv_pool(self.global_pool(inputs)), size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([self.conv1(inputs), self.conv2(inputs), self.conv3(inputs), self.conv4(inputs), pooled], dim=1))


class Decoder(nn.Module):
    """Upsampling decoder with gated 1x1 skips from encoder layers 1-3."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.reduce4 = nn.Conv2d(256, 256, kernel_size=1, bias=False)
        self.reduce3 = nn.Conv2d(1024, 256, kernel_size=1, bias=False)
        self.reduce2 = nn.Conv2d(512, 256, kernel_size=1, bias=False)
        self.reduce1 = nn.Conv2d(256, 256, kernel_size=1, bias=False)
        self.g3 = nn.Parameter(torch.tensor(1.0))
        self.g2 = nn.Parameter(torch.tensor(1.0))
        self.g1 = nn.Parameter(torch.tensor(1.0))
        self.conv3 = ConvGNReLU(256, 256)
        self.conv2 = ConvGNReLU(256, 256)
        self.conv1 = ConvGNReLU(256, 256)
        self.up64 = ConvGNReLU(256, 256)
        self.up128 = ConvGNReLU(256, 256)
        self.final_conv = nn.Conv2d(256, out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor, skip1: torch.Tensor, skip2: torch.Tensor, skip3: torch.Tensor) -> torch.Tensor:
        values = F.interpolate(self.reduce4(inputs), size=skip3.shape[-2:], mode="bilinear", align_corners=False)
        values = self.conv3(values + self.g3 * self.reduce3(skip3))
        values = F.interpolate(values, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        values = self.conv2(values + self.g2 * self.reduce2(skip2))
        values = F.interpolate(values, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        values = self.conv1(values + self.g1 * self.reduce1(skip1))
        values = self.up64(F.interpolate(values, scale_factor=2, mode="bilinear", align_corners=False))
        values = self.up128(F.interpolate(values, scale_factor=2, mode="bilinear", align_corners=False))
        return self.final_conv(values)


class Network(nn.Module):
    """ResNet-101 encoder, GroupNorm ASPP and skip decoder with three heads per pixel: ice probability, a regression
    thickness and a 12-bin ordinal thickness; the fused thickness is 0.25 regression + 0.75 ordinal expectation."""

    def __init__(self, mean_target: float, std_target: float) -> None:
        super().__init__()
        backbone = resnet101(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.encoder = IntermediateLayerGetter(backbone, return_layers={"layer1": "skip1", "layer2": "skip2", "layer3": "skip3",
                                                                        "layer4": "out"})
        self.aspp = ASPP()
        self.decoder = Decoder(2 + len(ORDINAL_CENTERS))
        self.mean_target, self.std_target = float(mean_target), float(std_target)
        self.register_buffer("ordinal_centers", torch.tensor(ORDINAL_CENTERS, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(inputs)
        outputs = self.decoder(self.aspp(features["out"]), features["skip1"], features["skip2"], features["skip3"])
        ice_logits = outputs[:, 0:1].float()
        regression = outputs[:, 1:2].float() * self.std_target + self.mean_target
        ordinal_logits = outputs[:, 2:].float()
        ordinal = (torch.softmax(ordinal_logits, dim=1) * self.ordinal_centers[None, :, None, None]).sum(dim=1, keepdim=True)
        return {"ice_logits": ice_logits, "ice_probability": torch.sigmoid(ice_logits), "regression": regression, "ordinal": ordinal,
                "thickness": REGRESSION_WEIGHT * regression + (1.0 - REGRESSION_WEIGHT) * ordinal, "ordinal_logits": ordinal_logits}


def gate(thickness: np.ndarray, probability: np.ndarray, threshold: float) -> np.ndarray:
    """Vacuum (0 nm) below the probability threshold, otherwise at least 15 nm; NaN probability stays NaN."""
    return np.where(probability >= threshold, np.maximum(thickness, ICE_NM), np.where(np.isnan(probability), np.nan, 0.0)).astype(np.float32)


def autocast(device: torch.device):
    """bf16 autocast on GPUs that support it; float32 elsewhere."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


def resolve_device(name: str = "cuda") -> torch.device:
    """The requested device, or the CPU when CUDA is not available."""
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available: running on the CPU", flush=True)
        return torch.device("cpu")
    return device


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def member_payload(network: Network, normalisation: dict, gate_threshold: float, training: dict) -> dict:
    return {"format": CHECKPOINT_FORMAT, "state_dict": network.state_dict(), "normalisation": normalisation, "gate": float(gate_threshold),
            "training": training}


@dataclass
class Member:
    network: Network
    mean_input: float
    std_input: float
    gate: float
    training: dict = field(default_factory=dict)


def load_member(path: str | Path, device: torch.device) -> Member:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    norm = checkpoint["normalisation"]
    network = Network(norm["mean_target"], norm["std_target"])
    network.load_state_dict(checkpoint["state_dict"], strict=True)
    network.eval().to(device).to(memory_format=torch.channels_last)
    return Member(network, float(norm["mean_input"]), float(norm["std_input"]), float(checkpoint["gate"]), checkpoint.get("training", {}))


@dataclass
class Predictor:
    """One member or an ensemble; maps use ``map_gate`` on the averaged members, statistics ``stats_gate`` per member."""

    members: list[Member]
    map_gate: float
    stats_gate: float
    source: dict = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return next(self.members[0].network.parameters()).device

    @torch.no_grad()
    def outputs(self, camera: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Every member's outputs for raw camera crops (B, 1, 128, 128) at native intensity."""
        results = []
        for member in self.members:
            x = ((camera - member.mean_input) / member.std_input).contiguous(memory_format=torch.channels_last)
            with autocast(camera.device):
                results.append({k: v.float() for k, v in member.network(x).items()})
        return results

    def thickness_and_probability(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(B, members, H, W) fused thickness and ice probability for raw crops (B, H, W)."""
        results = self.outputs(torch.from_numpy(np.asarray(crops, np.float32)[:, None]).to(self.device))
        thickness = np.stack([r["thickness"][:, 0].cpu().numpy() for r in results], 1)
        probability = np.stack([r["ice_probability"][:, 0].cpu().numpy() for r in results], 1)
        return thickness, probability


def load_predictor(path: str | Path, device: torch.device) -> Predictor:
    """A member checkpoint (.pth, its own gate for maps and statistics) or an ensemble manifest (.json)."""
    path = Path(path)
    if path.suffix.lower() != ".json":
        member = load_member(path, device)
        return Predictor([member], member.gate, member.gate, {"checkpoint": str(path.resolve()), "sha256": sha256_file(path)})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != ENSEMBLE_FORMAT:
        raise ValueError(f"{path} is not a {ENSEMBLE_FORMAT} manifest")
    members = []
    for entry in manifest["members"]:
        member_path = path.parent / entry["path"]
        if not member_path.exists():
            raise FileNotFoundError(f"{member_path} is missing; download the weights into {path.parent}")
        if sha256_file(member_path) != entry["sha256"]:
            raise ValueError(f"{member_path} does not match the SHA-256 in {path}")
        members.append(load_member(member_path, device))
    return Predictor(members, float(manifest["map_gate"]), float(manifest["stats_gate"]),
                     {"manifest": str(path.resolve()), "sha256": sha256_file(path), "members": manifest["members"]})
