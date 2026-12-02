"""Refine the camera -> atlas transform of a paired recording by lattice indexing.

Square centres are detected and indexed independently in the camera mean projection and in the atlas; the lattice
bases fix scale, rotation and handedness, the accepted pairing fixes the whole-square offset, and the final affine is
a least-squares fit over the matched square centres with iterative 3-sigma outlier rejection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .atlas import stitch_atlas
from .lattice import detect_square_centers, fit_affine, index_lattice, project, robust_pitch

MAX_CORRESPONDENCE_DEVIATION = 0.15
MAX_FRACTIONAL_OFFSET = 0.25
MAX_FIT_RMS_FRACTION_OF_PITCH = 0.12


def refine(camera_reference: np.ndarray, atlas_image: np.ndarray, seed: np.ndarray) -> dict:
    camera_valid = cv2.erode((camera_reference > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    camera_pitch = robust_pitch(camera_reference, camera_valid)
    atlas_pitch = camera_pitch * float(np.sqrt(abs(np.linalg.det(seed[:2, :2]))))
    camera = index_lattice(detect_square_centers(camera_reference, camera_valid, camera_pitch), camera_pitch)
    atlas = index_lattice(detect_square_centers(atlas_image, np.ones(atlas_image.shape, bool), atlas_pitch, log=True), atlas_pitch)

    exact = np.linalg.solve(atlas.basis, seed[:2, :2] @ camera.basis)
    correspondence = np.rint(exact).astype(int)
    if np.abs(exact - correspondence).max() > MAX_CORRESPONDENCE_DEVIATION or abs(round(abs(np.linalg.det(correspondence)))) != 1:
        raise RuntimeError("the seed does not map the camera lattice onto the atlas lattice")
    fractional = np.linalg.solve(atlas.basis, project(seed, camera.origin)[0] - atlas.origin)
    offset = np.rint(fractional)
    if np.hypot(*(fractional - offset)) > MAX_FRACTIONAL_OFFSET:
        raise RuntimeError("the seed sits between lattice sites; the whole-square offset is ambiguous")

    atlas_by_index = {tuple(index): point for index, point, ok in zip(atlas.indices, atlas.points, atlas.inlier) if ok}
    matches = [(point, atlas_by_index[target]) for index, point, ok in zip(camera.indices, camera.points, camera.inlier)
               if ok and (target := tuple(int(v) for v in correspondence @ index + offset)) in atlas_by_index]
    camera_points, atlas_points = np.array([m[0] for m in matches]), np.array([m[1] for m in matches])
    refined, residuals, keep = fit_affine(camera_points, atlas_points)
    refined_rms = float(np.sqrt((residuals[keep] ** 2).mean()))
    seed_rms = float(np.sqrt((np.hypot(*(project(seed, camera_points) - atlas_points).T) ** 2).mean()))
    failures = []
    if np.sign(np.linalg.det(refined[:2, :2])) != np.sign(np.linalg.det(seed[:2, :2])):
        failures.append("the refit changed the handedness of the seed")
    if refined_rms > MAX_FIT_RMS_FRACTION_OF_PITCH * atlas.pitch:
        failures.append(f"refit residual RMS {refined_rms:.1f} px exceeds {MAX_FIT_RMS_FRACTION_OF_PITCH:.0%} of the pitch")
    if refined_rms >= seed_rms:
        failures.append("the refit is not better than the seed on the matched square centres")
    return {"camera_to_atlas": refined.tolist(), "failures": failures, "camera_lattice": camera.summary(), "atlas_lattice": atlas.summary(),
            "lattice_correspondence": correspondence.tolist(), "integer_offset": offset.tolist(),
            "fit": {"matched_pairs": len(matches), "used_pairs": int(keep.sum()), "refit_rms_px": refined_rms, "seed_rms_px": seed_rms}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stabilization", type=Path, required=True, help="folder with mean_projection.npy")
    parser.add_argument("--pairing", type=Path, required=True, help="accepted pairing.json from chronovision-pair")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    pairing = json.loads(args.pairing.read_text(encoding="utf-8"))
    if not pairing.get("accepted"):
        raise ValueError(f"{args.pairing} is not an accepted pairing")
    atlas = stitch_atlas(pairing["atlas"], pairing["orion"], pairing["atlas_scale"])
    camera = np.load(args.stabilization / "mean_projection.npy").astype(np.float32)
    try:
        result = refine(camera, atlas.mosaic_working.astype(np.float32), np.asarray(pairing["seed_camera_to_atlas"]))
    except (RuntimeError, ValueError) as error:
        result = {"failures": [str(error)]}
    result.update({"sample": pairing["sample"], "atlas": pairing["atlas"], "orion": pairing["orion"], "atlas_scale": pairing["atlas_scale"],
                   "pairing": str(args.pairing.resolve())})
    args.output.mkdir(parents=True, exist_ok=True)
    name = "alignment.json" if not result["failures"] else "alignment_rejected.json"
    (args.output / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "accepted" if not result["failures"] else "rejected", "failures": result["failures"], **result.get("fit", {})}))
    return 0 if not result["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
