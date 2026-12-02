# Building training data, training and evaluation

Training pairs come from grids that were first recorded with the high-speed camera and then imaged by cryo-EM: an
EPU atlas, plus an Orion ice-thickness result for its tiles. Every step below is one command. No command overwrites
earlier results: output folders must be new or empty, and output files must not exist yet.

```
recording ──► chronovision-stabilize ──► chronovision-pair ──► chronovision-align ──► chronovision-export ─┐
                                          (which atlas, where)   (lattice refit)        (pairs per square)   │
                                                                                                             ▼
                        chronovision-evaluate ◄── chronovision-ensemble ◄── chronovision-train ◄── chronovision-assemble
```

## Inputs

**Recording.** A folder of consecutively numbered TIFF frames, as for prediction.

**Cryo-EM sample.**

| folder | content used |
|---|---|
| EPU atlas | `Tile_<id>_<index>_<atlas id>.mrc` and `.xml` for every tile (images and stage positions) |
| Orion result | `raw_data/Tile_*_<index>_*_I0Image.npy` (thickness image of each tile, nm) and `output_tables/Tile_*_<index>_*_inference.csv` (per-hole thickness: columns `X`, `Y`, `ice_from_I0/I`) |

The atlas is stitched from the tiles by stage position, at 8.83 raw pixels per working pixel (`--atlas-scale` in
`chronovision-pair`), which matches the camera's scale for the training setup.

## 1. Stabilise

```bash
chronovision-stabilize --recording recordings/grid07 --output work/grid07/stabilization
```

Writes `poses.csv` (canvas position and a `measured` flag per frame), `links.csv`, `mean_projection.npy`,
`coverage_count.npy` and `stabilization.json`.

## 2. Pair the recording with its atlas

List the candidate samples in a JSON file; relative paths are relative to the JSON file. Give every sample of the
session (at least three): the other atlases are the null distribution for the match.

```json
{
  "sample06": {"atlas": "cryoem/sample06/Atlas", "orion": "cryoem/sample06/Orion"},
  "sample07": {"atlas": "cryoem/sample07/Atlas", "orion": "cryoem/sample07/Orion"},
  "sample08": {"atlas": "cryoem/sample08/Atlas", "orion": "cryoem/sample08/Orion"}
}
```

```bash
chronovision-pair --recording recordings/grid07 --stabilization work/grid07/stabilization \
  --candidates candidates.json --model weights/ensemble.json --cache work/atlas_cache --output work/grid07/pairing
```

- Camera and atlas are each indexed on their own square lattice.
- Per lattice cell, the camera gets the predicted mean ice thickness (from the current model) and the atlas the
  median Orion thickness.
- The two cell maps are compared under all 8 lattice symmetries and every whole-square offset (Spearman
  correlation).
- The best placement is accepted when all of these hold:
  - it beats the next-best offset on the same atlas by at least 0.05;
  - with three or more candidate atlases, it beats the other atlases by at least 0.05 and stands out from them with
    z ≥ 3 (two candidates are too few for this test and are always refused; a single candidate is judged by the two
    other tests only);
  - if the camera shows five or more broken squares (much brighter than foil), they land on vacuum squares of the
    atlas (hypergeometric p < 0.001).

`pairing.json` records the decision, all scores and the seed transform. The command exits with status 1 when the
pairing is refused. After checking a refused pairing by eye, rerun with `--accept` into a new output folder to accept
the best placement; it is then recorded as `"accepted_by": "user"`. Atlas features are cached per candidate in
`--cache`, for reuse across recordings.

## 3. Refine the camera-to-atlas transform

```bash
chronovision-align --stabilization work/grid07/stabilization --pairing work/grid07/pairing/pairing.json \
  --output work/grid07/alignment
```

- Square centres are detected and indexed independently in the camera mean projection and in the atlas.
- The pairing fixes the lattice correspondence and the whole-square offset.
- The affine transform is fitted by least squares over the matched square centres, with iterative 3σ outlier
  rejection.

The result is `alignment.json`, or `alignment_rejected.json` (exit status 1) when one of these holds:

- no plausible grid pitch is found in the camera mean projection;
- the seed does not map the camera lattice onto the atlas lattice;
- the seed lies between lattice sites, so the whole-square offset is ambiguous;
- the fit changes the handedness;
- the residual RMS exceeds 12% of the pitch;
- the fit is no better than the seed.

## 4. Export training pairs

```bash
chronovision-export --recording recordings/grid07 --stabilization work/grid07/stabilization \
  --alignment work/grid07/alignment/alignment.json --output work/grid07/pairs
```

**Squares and crops.**

- Squares are detected on the mean projection warped into the atlas frame.
- Squares covered less than 50% by a single atlas tile with an Orion result are dropped.
- Camera crops are taken through one transform from raw frame to crop. Frames qualify when they show at least 60% of
  the opening and move at most 40 px per frame; kept frames are at least 8 px of motion apart.

**Target.**

- The Orion thickness of the tile that covers the square, foil-filtered.
- Shifted per square by registering the bar edges of the camera mean against the cryo-EM tile.

**Masks.**

- camera view;
- thickness support;
- camera–cryo-EM consistency: contamination (flat black in cryo-EM, light in the camera) and foil broken after the
  recording (flat vacuum in cryo-EM, foil in the camera).

| file | shape | content |
|---|---|---|
| `camera.npy` | (frames, 128, 128) uint16 | camera crops, native 12-bit values, 0 outside the view |
| `camera_valid_packed.npy` | (frames, 128, 16) uint8 | camera view, `np.packbits(axis=-1)` |
| `thickness_nm.npy` | (squares, 128, 128) float32 | thickness target |
| `thickness_valid.npy` | (squares, 128, 128) bool | thickness support |
| `target_consistent.npy` | (squares, 128, 128) bool | camera–cryo-EM consistency |
| `samples.csv` | one row per crop | square, frame, source file, canvas offset, interior coverage, speed |
| `squares.csv` | one row per square | lattice cell, tile, geometry, registration shift, consistency fractions, `train_usable` |
| `square_geometry.json`, `export.json` | | square quads and transforms; provenance and summary |

A square is `train_usable` when it has at least one crop and a usable target over at least 30% of its opening.

## 5. Assemble the dataset

With one `<recording>/pairs` export per recording under a common folder:

```bash
chronovision-assemble --exports work --output dataset --test grid01 --link
```

- **test:** every square of the `--test` recordings.
- **val:** about 20% of the train-usable squares of every other recording, chosen in seeded 3 × 3 blocks of lattice
  cells.
- **train:** the remaining train-usable squares.
- **excluded:** the rest.

All frames of a square stay in one split. Each cryo-EM sample may be paired with only one recording. `--link`
hard-links the arrays instead of copying them. The dataset holds one folder per recording plus `squares_index.csv`
(split of every square) and `dataset.json` (split rule, totals and the SHA-256 of the index).

## 6. Train

```bash
chronovision-train --dataset dataset --output runs/seed1 --seed 1 --max-samples 4800000 --eval-every 240000
```

- The recipe is the one in the [model card](MODEL_CARD.md).
- Without `--imagenet-weights`, torchvision's `IMAGENET1K_V2` ResNet-101 weights are downloaded; to use a local
  copy, pass the `.pth` file. Members 1 and 2 of the release started from the `IMAGENET1K_V1` weights
  (`resnet101-63fe2227.pth`), members 0 and 3 from `IMAGENET1K_V2`.
- The release members used `--max-samples 2400000 --eval-every 120000` (members 0 and 3, seeds 2 and 1) and
  `--max-samples 4800000 --eval-every 240000` (members 1 and 2, seeds 1 and 2).
- On an RTX 5090, 4.8 M samples take about 3 h.
- `--resume` continues from `last.pth` and restores the model, EMA, optimiser, schedule, loss balance and the order
  of the training samples.

Each validation scores the EMA weights on 8 frames of every validation square and tunes the gate on them. Training
stops early when the running score (mean of the last 3 validations) has not improved for 5 validations, from the 8th
validation on. The output folder gets:

- `best.pth`: the lowest running score;
- `last.pth`: for resuming;
- `history.jsonl`: one line per validation;
- `config.json`.

The test split is never read.

## 7. Build an ensemble

```bash
chronovision-ensemble --dataset dataset --members runs/seed1/best.pth runs/seed2/best.pth \
  --output weights_new/ensemble.json --copy
```

The networks run on 16 frames of every validation square. `map_gate` is tuned on the combined maps and `stats_gate`
on the pooled frames: in each case the best Dice with a predicted-to-true ice area ratio of 0.95–1.05. The manifest
records the members with their SHA-256, both gates and the validation metrics. `--copy` puts the members next to the
manifest. With a single member, this tunes both gates for that network alone.

## 8. Evaluate

```bash
chronovision-evaluate --dataset dataset --model weights/ensemble.json --split test --output results/test.json
```

The model is scored as `chronovision-predict` uses it, with its own gates; nothing is tuned on the evaluated split.
The report holds:

- the summary metrics with 95% bootstrap confidence intervals;
- per-square rows for the pooled frames and for the combined maps;
- the thickness bias by true thickness.

On the dataset the release was trained on, `chronovision-ensemble` with the four released members gives the released
gates (0.35 and 0.325) and validation metrics (S 11.68), and `chronovision-evaluate` gives the validation and test
tables and the calibration table of the model card.
