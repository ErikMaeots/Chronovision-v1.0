"""Translation stabilisation of a recording: momentum-guided tracking, segment placement and a robust pose graph.

Pose convention: raw pixel ``u`` of frame ``i`` lies at canvas ``u + poses[i]``; a link ``(j, i, d)`` states
``poses[i] - poses[j] = d``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
import torch

from .camera import open_recording
from .canvas import load_canvas, mean_projection
from .model import resolve_device


@dataclass(frozen=True)
class StabilizerConfig:
    lookback: int = 4
    momentum_window: int = 3
    search_radius: float = 24.0
    margin: int = 32
    min_overlap: int = 256
    min_peak_ratio: float = 4.0
    loop_min_gap: int = 30
    loop_max_distance: float = 40.0
    loop_neighbours: int = 2
    huber_px: float = 1.0
    irls_iterations: int = 8
    reject_px: float = 3.0
    min_grid_fraction: float = 0.15
    min_uniqueness: float = 1.4
    min_link_ncc: float = 0.8
    reacquire_frames: int = 6
    min_segment_frames: int = 20
    segment_scale: int = 2
    min_segment_overlap: float = 0.2
    min_segment_ncc: float = 0.5
    min_segment_margin: float = 0.1
    segment_exclusion_px: float = 30.0
    segment_highpass_px: float = 16.0


@dataclass
class Link:
    j: int
    i: int
    dx: float
    dy: float
    peak_ratio: float
    kind: str


@dataclass
class StabilizationResult:
    poses: np.ndarray
    links: list[Link]
    link_residuals: np.ndarray
    link_weights: np.ndarray
    config: StabilizerConfig
    measured: np.ndarray
    stats: dict


def _correlation(reference: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Whitened correlation of Hann-windowed crops; peaks at ``t`` where ``reference(u + t) = moving(u)``."""
    height, width = reference.shape
    window = torch.outer(torch.hann_window(height, periodic=False, device=reference.device), torch.hann_window(width, periodic=False, device=reference.device))
    a = (reference - reference.mean()) * window
    b = (moving - moving.mean()) * window
    cross = torch.fft.rfft2(a) * torch.conj(torch.fft.rfft2(b))
    cross /= cross.abs().clamp_min(1e-12)
    return torch.fft.irfft2(cross, s=(height, width))


def estimate_shift(reference: torch.Tensor, moving: torch.Tensor, radius: float) -> tuple[float, float, float]:
    """Sub-pixel shift within ``radius`` and the peak over the mean absolute correlation."""
    height, width = reference.shape
    correlation = _correlation(reference, moving)
    r = int(np.floor(radius))
    ys = torch.arange(-r, r + 1, device=reference.device) % height
    xs = torch.arange(-r, r + 1, device=reference.device) % width
    local = correlation[ys][:, xs]
    py, px = divmod(int(torch.argmax(local)), local.shape[1])

    def refine(values: torch.Tensor, index: int) -> float:
        if index == 0 or index == values.numel() - 1:
            return 0.0
        left, centre, right = float(values[index - 1]), float(values[index]), float(values[index + 1])
        denominator = left - 2.0 * centre + right
        return 0.0 if denominator >= 0 else 0.5 * (left - right) / denominator

    ty = py - r + refine(local[:, px], py)
    tx = px - r + refine(local[py, :], px)
    return float(tx), float(ty), float(local[py, px] / local.abs().mean().clamp_min(1e-12))


def overlap_ncc(frame_j: torch.Tensor, frame_i: torch.Tensor, shift, margin: int) -> float:
    height, width = frame_i.shape
    sx, sy = (int(round(float(v))) for v in shift)
    x0, x1 = max(0, -sx) + margin, min(width, width - sx) - margin
    y0, y1 = max(0, -sy) + margin, min(height, height - sy) - margin
    if x1 - x0 < 8 or y1 - y0 < 8:
        return -1.0
    a = frame_i[y0:y1, x0:x1].double()
    b = frame_j[y0 + sy : y1 + sy, x0 + sx : x1 + sx].double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum()).clamp_min(1e-12))


def guided_link(frame_j: torch.Tensor, frame_i: torch.Tensor, predicted: np.ndarray, config: StabilizerConfig) -> tuple[float, float, float] | None:
    """``poses[i] - poses[j]`` measured on the overlap predicted by ``predicted``."""
    height, width = frame_i.shape
    sx, sy = (int(round(float(v))) for v in predicted)
    x0, x1 = max(0, -sx) + config.margin, min(width, width - sx) - config.margin
    y0, y1 = max(0, -sy) + config.margin, min(height, height - sy) - config.margin
    if x1 - x0 < config.min_overlap or y1 - y0 < config.min_overlap:
        return None
    tx, ty, ratio = estimate_shift(frame_j[y0 + sy : y1 + sy, x0 + sx : x1 + sx], frame_i[y0:y1, x0:x1], config.search_radius)
    if ratio < config.min_peak_ratio:
        return None
    if overlap_ncc(frame_j, frame_i, (sx + tx, sy + ty), config.margin) < config.min_link_ncc:
        return None
    return sx + tx, sy + ty, ratio


def solve_pose_graph(count: int, links: Sequence[Link], huber_px: float, iterations: int, reject_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust least squares with ``poses[0] = 0``: IRLS-Huber, then hard rejection of links off by more than ``reject_px``."""
    rows = np.arange(len(links))
    j = np.array([link.j for link in links])
    i = np.array([link.i for link in links])
    design = sparse.csr_matrix((np.r_[np.ones(len(links)), -np.ones(len(links))], (np.r_[rows, rows], np.r_[i, j])), shape=(len(links), count))[:, 1:]
    targets = np.array([[link.dx, link.dy] for link in links])
    poses = np.zeros((count, 2))

    def solve(weights: np.ndarray) -> np.ndarray:
        weighted = sparse.diags(np.sqrt(weights)) @ design
        for axis in range(2):
            poses[1:, axis] = sparse_linalg.lsqr(weighted, np.sqrt(weights) * targets[:, axis], atol=1e-12, btol=1e-12)[0]
        return np.hypot(*((poses[i] - poses[j]) - targets).T)

    weights = np.ones(len(links))
    for _ in range(iterations):
        residuals = solve(weights)
        weights = np.where(residuals <= huber_px, 1.0, huber_px / np.maximum(residuals, 1e-12))
    rejected = np.zeros(len(links), dtype=bool)
    for _ in range(iterations):
        residuals = solve(np.where(rejected, 0.0, weights))
        updated = residuals > reject_px
        if (updated == rejected).all():
            break
        rejected = updated
        weights = np.where(residuals <= huber_px, 1.0, huber_px / np.maximum(residuals, 1e-12))
    weights = np.where(rejected, 0.0, weights)
    return poses, solve(weights), weights


def grid_content(frames: Sequence[np.ndarray], sample_step: int = 10) -> tuple[np.ndarray, float]:
    """Per-frame fraction of bar-dark pixels, and a clip level just above the brightest foil."""
    sample = np.stack([frames[k] for k in range(0, len(frames), sample_step)]).astype(np.float32)
    dark_level = 3.0 * max(float(np.percentile(sample, 1)), 1.0)
    fractions = np.array([float(np.mean(frame < dark_level)) for frame in frames])
    full = sample[[np.mean(f < dark_level) >= 0.3 and np.mean(f > 2000) < 0.02 for f in sample]]
    if not len(full):
        full = sample[sample < 2000]
    clip = 2.5 * float(np.percentile(full, 95)) if np.size(full) else 4095.0
    return fractions, min(clip, 4095.0)


def unique_shift(reference: torch.Tensor, moving: torch.Tensor, max_shift: int, exclusion: int = 7, ignore_zero: int = 2) -> tuple[float, float, float, float]:
    """Wide-range shift, peak ratio and uniqueness (top peak over the highest peak further than ``exclusion``)."""
    height, width = reference.shape
    correlation = _correlation(reference, moving)
    ys = torch.arange(-max_shift, max_shift + 1, device=reference.device) % height
    xs = torch.arange(-max_shift, max_shift + 1, device=reference.device) % width
    local = correlation[ys][:, xs].clone()
    local[max_shift - ignore_zero : max_shift + ignore_zero + 1, max_shift - ignore_zero : max_shift + ignore_zero + 1] = -torch.inf
    py, px = divmod(int(torch.argmax(local)), local.shape[1])
    top = local[py, px]
    others = local.clone()
    others[max(0, py - exclusion) : py + exclusion + 1, max(0, px - exclusion) : px + exclusion + 1] = -torch.inf
    uniqueness = float(top / others.max().clamp_min(1e-12))
    finite = local[torch.isfinite(local)]
    return float(px - max_shift), float(py - max_shift), float(top / finite.abs().mean().clamp_min(1e-12)), uniqueness


def reacquire(frames, i: int, linked_before: np.ndarray, config: StabilizerConfig, tries: int = 24):
    best = None
    height, width = frames[i].shape
    max_shift = int(min(height, width) // 2 - config.margin)
    for j in linked_before[np.linspace(0, len(linked_before) - 1, min(tries, len(linked_before))).astype(int)]:
        tx, ty, ratio, uniqueness = unique_shift(frames[int(j)], frames[i], max_shift)
        if ratio < config.min_peak_ratio or uniqueness < config.min_uniqueness:
            continue
        refined = guided_link(frames[int(j)], frames[i], np.array([tx, ty]), config)
        if refined is None or np.hypot(refined[0] - tx, refined[1] - ty) > 3.0:
            continue
        if best is None or uniqueness > best[4]:
            best = (int(j), refined[0], refined[1], refined[2], uniqueness)
    return None if best is None else best[:4]


def largest_linked_component(count: int, links: Sequence[Link], weights: np.ndarray) -> np.ndarray:
    parent = list(range(count))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    touched = np.zeros(count, dtype=bool)
    for link, weight in zip(links, weights):
        if weight > 0:
            parent[find(link.i)] = find(link.j)
            touched[link.i] = touched[link.j] = True
    if not touched.any():
        return touched
    roots = np.array([find(k) for k in range(count)])
    main = np.bincount(roots[touched]).argmax()
    return touched & (roots == main)


def build_mosaic(frames: Sequence[torch.Tensor], members: np.ndarray, positions: np.ndarray, scale: int,
                 max_frames: int = 300) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Mean mosaic of ``members`` at ``1/scale`` resolution, its coverage and its canvas origin."""
    members = members[:: max(1, len(members) // max_frames)]
    origin = np.floor(positions[members].min(axis=0))
    cells = np.round((positions[members] - origin) / scale).astype(int)
    height, width = (int(v) // scale for v in frames[int(members[0])].shape)
    total = torch.zeros((int(cells[:, 1].max()) + height, int(cells[:, 0].max()) + width), device=frames[0].device)
    count = torch.zeros_like(total)
    for k, (cx, cy) in zip(members, cells):
        small = torch.nn.functional.avg_pool2d(frames[int(k)][None, None], scale)[0, 0, :height, :width]
        total[cy : cy + height, cx : cx + width] += small
        count[cy : cy + height, cx : cx + width] += 1
    return total / count.clamp_min(1), count > 0, origin


def masked_ncc(fixed: torch.Tensor, fixed_mask: torch.Tensor, moving: torch.Tensor, moving_mask: torch.Tensor):
    """NCC over the masked overlap for every integer offset (masked FFT correlation)."""
    (h1, w1), (h2, w2) = fixed.shape, moving.shape
    size = (h1 + h2 - 1, w1 + w2 - 1)

    def normalise(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        values = image[mask].double()
        return torch.where(mask, (image.double() - values.mean()) / values.std().clamp_min(1e-12), 0.0)

    def spectrum(x: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfft2(x, s=size)

    def corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(x * torch.conj(y), s=size)

    f, m = normalise(fixed, fixed_mask), normalise(moving, moving_mask)
    A, B, F, M = spectrum(fixed_mask.double()), spectrum(moving_mask.double()), spectrum(f), spectrum(m)
    overlap = corr(A, B).round()
    s1, s2, s12 = corr(F, B), corr(A, M), corr(F, M)
    s11, s22 = corr(spectrum(f * f), B), corr(A, spectrum(m * m))
    n = overlap.clamp_min(1.0)
    variance = (s11 - s1**2 / n) * (s22 - s2**2 / n)
    ncc = (s12 - s1 * s2 / n) / torch.sqrt(variance.clamp_min(1e-12))
    ncc[(overlap < 1) | (variance <= 1e-6 * n**2)] = -torch.inf
    ty = torch.arange(size[0], device=fixed.device)
    tx = torch.arange(size[1], device=fixed.device)
    return ncc, overlap, torch.where(ty > h1 - 1, ty - size[0], ty), torch.where(tx > w1 - 1, tx - size[1], tx)


def masked_highpass(image: torch.Tensor, mask: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(np.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    def blur(a: torch.Tensor) -> torch.Tensor:
        a = torch.nn.functional.conv2d(torch.nn.functional.pad(a[None, None], (radius, radius, 0, 0)), kernel.view(1, 1, 1, -1))
        return torch.nn.functional.conv2d(torch.nn.functional.pad(a, (0, 0, radius, radius)), kernel.view(1, 1, -1, 1))[0, 0]

    weight = mask.float()
    return torch.where(mask, image - blur(image * weight) / blur(weight).clamp_min(1e-6), 0.0)


def register_mosaics(fixed: torch.Tensor, fixed_mask: torch.Tensor, moving: torch.Tensor, moving_mask: torch.Tensor, config: StabilizerConfig) -> dict | None:
    """Best mosaic offset and its NCC margin over every offset further than ``segment_exclusion_px``."""
    sigma = config.segment_highpass_px / config.segment_scale
    fixed, moving = masked_highpass(fixed, fixed_mask, sigma), masked_highpass(moving, moving_mask, sigma)
    ncc, overlap, ty, tx = masked_ncc(fixed, fixed_mask, moving, moving_mask)
    smaller = float(min(fixed_mask.sum(), moving_mask.sum()))
    ncc[overlap < config.min_segment_overlap * smaller] = -torch.inf
    py, px = divmod(int(torch.argmax(ncc)), ncc.shape[1])
    best = float(ncc[py, px])
    if not np.isfinite(best):
        return None
    shift = (int(tx[px]), int(ty[py]))
    radius = config.segment_exclusion_px / config.segment_scale
    far = (ty[:, None] - shift[1]) ** 2 + (tx[None, :] - shift[0]) ** 2 > radius**2
    second = float(ncc[far].max())
    return {"shift": shift, "ncc": best, "second": second, "margin": best - second if np.isfinite(second) else best,
            "overlap": float(overlap[py, px]) / smaller}


def place_segments(frames: Sequence[torch.Tensor], segment: np.ndarray, coarse: np.ndarray, config: StabilizerConfig, progress=None):
    """Move whole segments into the frame of the largest one, greedily by registration margin."""
    ids, sizes = np.unique(segment[segment >= 0], return_counts=True)
    order = [int(s) for s, n in sorted(zip(ids, sizes), key=lambda t: -t[1]) if n >= config.min_segment_frames]
    if not order:
        return [], [], []
    placed, pending, accepted, last = [order[0]], order[1:], [], {}
    while pending:
        fixed, fixed_mask, fixed_origin = build_mosaic(frames, np.flatnonzero(np.isin(segment, placed)), coarse, config.segment_scale)
        best = None
        for s in pending:
            own = np.flatnonzero(segment == s)
            moving, moving_mask, moving_origin = build_mosaic(frames, own, coarse, config.segment_scale)
            result = register_mosaics(fixed, fixed_mask, moving, moving_mask, config)
            if result is None:
                last[s] = {"segment": s, "frames": [int(own[0]), int(own[-1])], "accepted": False, "reason": "no overlap"}
                continue
            offset = fixed_origin - moving_origin + config.segment_scale * np.array(result["shift"], float)
            result.update(segment=s, frames=[int(own[0]), int(own[-1])], offset=offset.tolist())
            result["accepted"] = bool(result["ncc"] >= config.min_segment_ncc and result["margin"] >= config.min_segment_margin
                                      and result["overlap"] >= config.min_segment_overlap)
            last[s] = result
            if result["accepted"] and (best is None or result["margin"] > best["margin"]):
                best = result
        if best is None:
            break
        coarse[segment == best["segment"]] += best["offset"]
        placed.append(best["segment"])
        pending.remove(best["segment"])
        accepted.append(best)
        if progress:
            progress(f"placed segment {best['frames']} ncc {best['ncc']:.3f} margin {best['margin']:.3f}")
    return placed, accepted, [last.get(s, {"segment": s, "accepted": False}) for s in pending]


def stabilize(read_frame: Callable[[int], np.ndarray], count: int, config: StabilizerConfig = StabilizerConfig(), device: str = "cuda",
              progress=None) -> StabilizationResult:
    if config.search_radius >= config.margin:
        raise ValueError("search_radius must be smaller than margin")
    raw = [read_frame(k) for k in range(count)]
    grid_fraction, clip_level = grid_content(raw)
    has_grid = grid_fraction >= config.min_grid_fraction
    frames = [torch.as_tensor(np.minimum(frame, clip_level).astype(np.float32), device=device) for frame in raw]
    del raw

    links: list[Link] = []
    coarse = np.zeros((count, 2))
    segment = np.full(count, -1)
    current = -1
    steps: list[np.ndarray] = []
    reacquired = 0
    for i in range(count):
        if not has_grid[i]:
            coarse[i] = coarse[i - 1] if i else 0.0
            continue
        recent = [j for j in range(i - 1, max(-1, i - 1 - config.lookback), -1) if current >= 0 and segment[j] == current]
        candidates = []
        if recent:
            last = recent[0]
            velocity = np.mean(steps[-config.momentum_window :], axis=0) if steps else np.zeros(2)
            expected = coarse[last] + velocity * (i - last)
            for j in recent:
                measured = guided_link(frames[j], frames[i], expected - coarse[j], config)
                if measured is None:
                    continue
                dx, dy, ratio = measured
                links.append(Link(j, i, dx, dy, ratio, "sequential"))
                candidates.append(coarse[j] + (dx, dy))
            if not candidates:
                found = reacquire(frames, i, np.flatnonzero(segment[:i] == current)[-config.reacquire_frames :], config)
                if found is not None:
                    j, dx, dy, ratio = found
                    links.append(Link(j, i, dx, dy, ratio, "reacquire"))
                    candidates.append(coarse[j] + (dx, dy))
                    reacquired += 1
        if candidates:
            segment[i] = current
            coarse[i] = np.median(candidates, axis=0)
            steps.append((coarse[i] - coarse[last]) / (i - last))
        else:
            current += 1
            segment[i] = current
            coarse[i] = coarse[i - 1] if i else 0.0
            steps.clear()
        if progress and i % 200 == 0:
            progress(f"tracking {i}/{count}, segments {current + 1}")

    placed, registrations, unplaced = place_segments(frames, segment, coarse, config, progress)
    usable = np.isin(segment, placed)

    loop_links = 0
    for i in range(config.loop_min_gap, count):
        if not usable[i]:
            continue
        earlier = np.arange(0, i - config.loop_min_gap + 1)
        earlier = earlier[usable[earlier]]
        distance = np.hypot(*(coarse[earlier] - coarse[i]).T)
        close = np.flatnonzero(distance <= config.loop_max_distance)
        if not close.size:
            continue
        chosen: list[int] = []
        for j in earlier[close[np.argsort(distance[close])]]:
            if all(abs(int(j) - k) >= config.loop_min_gap for k in chosen):
                chosen.append(int(j))
            if len(chosen) == config.loop_neighbours:
                break
        for j in chosen:
            measured = guided_link(frames[j], frames[i], coarse[i] - coarse[j], config)
            if measured is not None:
                links.append(Link(j, i, measured[0], measured[1], measured[2], "loop"))
                loop_links += 1
        if progress and i % 200 == 0:
            progress(f"loop closure {i}/{count}")

    height, width = frames[0].shape
    reach = np.array([width, height]) - 2 * config.margin - config.min_overlap
    bridge_links = 0
    linked_pairs = {(link.j, link.i) for link in links}
    for i in np.flatnonzero(usable):
        other = np.flatnonzero(usable[:i] & (segment[:i] != segment[i]))
        if not other.size:
            continue
        offsets = coarse[i] - coarse[other]
        fits = (np.abs(offsets) <= reach).all(axis=1)
        if not fits.any():
            continue
        j = int(other[fits][np.argmin(np.hypot(*offsets[fits].T))])
        if (j, int(i)) in linked_pairs:
            continue
        measured = guided_link(frames[j], frames[i], coarse[i] - coarse[j], config)
        if measured is not None:
            links.append(Link(j, i, measured[0], measured[1], measured[2], "bridge"))
            bridge_links += 1

    if not links:
        raise ValueError("no two frames of the recording could be registered; does it show the grid?")
    poses, residuals, weights = solve_pose_graph(count, links, config.huber_px, config.irls_iterations, config.reject_px)
    measured = largest_linked_component(count, links, weights)
    if measured.any():
        poses = poses - poses[np.flatnonzero(measured)[0]]
        coarse = coarse - coarse[np.flatnonzero(measured)[0]]
    kept = measured[1:] & measured[:-1]
    step_sizes = np.hypot(*np.diff(poses, axis=0).T)[kept]
    good = weights > 0
    stats = {
        "frames": count,
        "frames_with_grid": int(has_grid.sum()),
        "segments": int(current + 1),
        "segments_placed": len(placed),
        "segment_registrations": registrations,
        "segments_unplaced": unplaced,
        "reacquired_sudden_moves": reacquired,
        "links": len(links),
        "loop_links": loop_links,
        "bridge_links": bridge_links,
        "rejected_links": int(np.sum(~good)),
        "unmeasured_frames": int(np.sum(~measured)),
        "link_residual_rms_px": float(np.sqrt(np.mean(residuals[good] ** 2))) if good.any() else 0.0,
        "max_step_px": float(step_sizes.max()) if step_sizes.size else 0.0,
    }
    return StabilizationResult(poses, links, residuals, weights, config, measured, stats)


def stabilize_recording(recording_dir: str | Path, output: str | Path, device: str = "cuda") -> dict:
    """Stabilise a recording; write poses, links, statistics and the mean projection of the measured frames."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    recording = open_recording(recording_dir)
    started = time.monotonic()
    result = stabilize(recording.read, len(recording), StabilizerConfig(), device, progress=lambda message: print(message, flush=True))
    with (output / "poses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "source_file", "pose_x", "pose_y", "measured"])
        for index, (path, pose, measured) in enumerate(zip(recording.frames, result.poses, result.measured)):
            writer.writerow([index, path.name, f"{pose[0]:.4f}", f"{pose[1]:.4f}", int(measured)])
    with (output / "links.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["j", "i", "kind", "dx", "dy", "peak_ratio", "residual_px", "weight"])
        for link, residual, weight in zip(result.links, result.link_residuals, result.link_weights):
            writer.writerow([link.j, link.i, link.kind, f"{link.dx:.4f}", f"{link.dy:.4f}", f"{link.peak_ratio:.2f}", f"{residual:.4f}", f"{weight:.4f}"])
    canvas, measured = load_canvas(output, recording)
    projection, count = mean_projection(recording, canvas, [k for k in range(len(recording)) if measured[k]])
    np.save(output / "mean_projection.npy", projection)
    np.save(output / "coverage_count.npy", count.astype(np.float32))
    summary = {"recording": str(recording.directory), "frames": len(recording), "seconds": round(time.monotonic() - started),
               "config": asdict(result.config), "stats": result.stats}
    (output / "stabilization.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stabilise a high-speed recording (poses and mean projection).")
    parser.add_argument("--recording", type=Path, required=True, help="folder with the TIFF frames")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    summary = stabilize_recording(args.recording, args.output, str(resolve_device(args.device)))
    print(json.dumps(summary["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
