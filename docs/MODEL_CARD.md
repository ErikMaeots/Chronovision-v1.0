# Chronovision 1.0 model card

| | |
|---|---|
| Model | ensemble of 4 networks, described by `weights/ensemble.json` |
| Task | per-pixel ice probability and ice thickness of cryo-EM grid squares, from high-speed camera frames |
| Gates | maps 0.35, per-square statistics 0.325 (both tuned on validation, 16 frames per square) |
| Training data | 20 grids recorded on one high-speed camera, paired with cryo-EM atlases and Orion thickness maps |
| Splits | test: one whole grid; validation: 20% of the squares of every other grid; split by physical square |

## Intended use

- Screen and rank the grid squares of a recording by ice coverage and thin-ice content.
- Map ice and vacuum across a grid.

**Not validated for:**

- calibrated absolute thickness of single pixels or single squares (see Limitations);
- thickness above 150 nm (thickness targets were clamped at 600 nm for the pixel loss and 750 nm for the ordinal loss,
  and nothing above 150 nm was evaluated);
- other cameras, optics, magnifications, frame rates or grid types.

## Inputs and outputs

- **Input.** One camera frame of one grid square at native 12-bit intensity (0–4095). The square opening is
  rectified to a square of about 60–80 px a side plus 10 px of context and centred on a 128 × 128 canvas; pixels
  outside the camera view are 0. Each network normalises the crop with its own stored mean and standard deviation.
- **Output of each network, per pixel:**
  - ice probability;
  - thickness: 0.25 × the regression head + 0.75 × the expected value of a 12-bin ordinal head (bin centres 20–750 nm).
- **Gate:** vacuum (0 nm) where the probability is below the gate, otherwise the thickness, at least 15 nm.
- **Whole recording** (`chronovision-predict`):
  - **Maps:** the networks are averaged per frame; then the mean probability and the median thickness (the lower of
    the two middle values for an even number of frames) are taken over up to 16 frames, and the result is gated at
    0.35.
  - **Statistics and histograms:** every frame of every network is gated at 0.325, and the values are pooled per
    square. Pooling keeps the width of each square's thickness distribution, which averaging over frames or
    networks would narrow.

## Networks

| member | training length | seed | ImageNet initialisation | validation S alone | validation W1 alone (nm) |
|---|---|---:|---|---:|---:|
| 0 | 2.4 M samples | 2 | torchvision `IMAGENET1K_V2` | 12.46 | 14.1 |
| 1 | 4.8 M samples | 1 | torchvision `IMAGENET1K_V1` | 12.66 | 14.4 |
| 2 | 4.8 M samples | 2 | torchvision `IMAGENET1K_V1` | 12.85 | 14.8 |
| 3 | 2.4 M samples | 1 | torchvision `IMAGENET1K_V2` | 13.53 | 16.1 |

"Alone" means the network used on its own, with both gates tuned for it on validation at 16 frames per square, as
`chronovision-ensemble` does with a single member. A member file used directly (`--model weights/member_0.pth`)
applies the gate stored at training time (tuned on 8 frames per square: 0.35, 0.30, 0.325 and 0.35 for members 0–3)
to both maps and statistics. The SHA-256 of every file is in `weights/SHA256SUMS`.

## Training data

- **Source.** 21 high-speed camera recordings of plunge-frozen grids, and 20 cryo-EM samples, each with an atlas and an
  Orion thickness result.
- **Pairing.** Recordings were paired with atlases by their content: the pattern of predicted ice thickness and of
  broken squares on the grid lattice, tested under all 8 lattice symmetries and every whole-square offset, against
  all other atlases. One recording matched no atlas and was left out. One pairing that the automatic gate refused
  was accepted after visual review.
- **Camera side.**
  - The recording is stabilised.
  - Camera and atlas are aligned on the square lattice.
  - Each square is cropped from the frames that show at least 60% of it, keeping frames at least 8 px of motion
    apart.
- **Target.** Orion thickness, foil-filtered and registered per square to the camera by the bar edges. Masks mark the
  camera view, the thickness support and the consistency between camera and cryo-EM (contamination, and foil broken
  after the recording); masked pixels do not count.
- **Splits**, by physical square (atlas lattice cell; all frames of a square are in one split):

| split | rule | squares | frames |
|---|---|---:|---:|
| test | every square of one grid | 274 | 41,195 |
| validation | about 20% of the squares of every other grid, in seeded 3 × 3 lattice blocks | 924 | 172,252 |
| train | the rest | 3,650 | 660,546 |
| excluded | no usable frame, or less than 30% of the opening with a usable target | 334 | 49,636 |

## Architecture and training

| item | setting |
|---|---|
| architecture | ResNet-101 encoder (one input channel), GroupNorm ASPP (dilations 1, 2, 3), gated skip decoder; ice, regression and 12-bin ordinal heads |
| initialisation | torchvision ImageNet ResNet-101, conv1 averaged to one channel |
| input normalisation | mean and standard deviation of valid training pixels, stored in each network |
| losses | ice mask: BCE + 0.5 soft Dice (ice = target ≥ 15 nm); thickness: SmoothL1 on the fused thickness (targets clamped to 15–600 nm), two-hot ordinal cross-entropy (targets clamped to 20–750 nm), per-square soft CDF over 15–150 nm |
| loss balance | weights fixed at step 1,000 so that mask : pixel : ordinal : CDF ≈ 0.3 : 0.3 : 0.2 : 0.2; the context ring counts × 0.5 in the pixel and ordinal losses |
| sampling | recording ∝ √(squares), then square and frame uniform |
| augmentation | 90° rotations and flips |
| optimiser | AdamW; learning rate 1e-4 (encoder) and 4e-4 (decoder and heads); weight decay 0.01 on convolution weights; 1,500 warm-up steps, then cosine to 1% |
| length | 2.4 M or 4.8 M samples in batches of 64; bf16 autocast; gradient clipping at 2.0 |
| weights kept | exponential moving average (decay 0.999) |
| checkpoint | up to 20 validations on 8 frames per square, with the gate tuned each time; kept: the lowest 3-validation running mean of S; training stops early after 5 validations without improvement, from the 8th on (all four networks ran all 20, and the last was best) |

**Selection score** (lower is better): S = W1/2 nm + MAE/50 nm + (1 − Dice)/0.15 + (1 − boundary F1)/0.2.

## How the ensemble was chosen

All choices used the validation split only.

- Training for 4.8 M instead of 2.4 M samples lowered W1 by 2.0 nm [1.0, 2.9] at the same seed, with MAE, Dice,
  boundary F1 and false ice unchanged. All of the gain came from squares with little thin ice, where the longer
  training finds small ice remnants that the shorter one calls vacuum.
- Ensembles of the four networks were scored as `chronovision-predict` uses them:

| networks | W1 nm | MAE nm | Dice | boundary F1 | false ice 15–25 nm in vacuum | S |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 14.05 | 60.76 | 0.690 | 0.569 | 0.035 | 12.46 |
| 0, 1 | 13.14 | 60.12 | 0.694 | 0.574 | 0.031 | 11.95 |
| 0, 1, 2 | 12.76 | 59.91 | 0.696 | 0.579 | 0.030 | 11.71 |
| **0, 1, 2, 3** | **12.73** | **59.45** | **0.697** | **0.579** | **0.029** | **11.68** |

All four was best on every metric. The gates were tuned on the same squares, so these numbers are mildly optimistic.

These recipe changes made no difference on validation and were not kept: frame statistics as extra input, finer
decoder skips, a larger CDF-loss share, a 3 × 3 envelope loss, and 32 or 64 frames per square instead of 16.

## Metrics

All metrics are computed per square on the square opening (the context ring is excluded) and on valid pixels, then
averaged over squares. They use 16 evenly spaced frames per square, combined as `chronovision-predict` does: W1
from the pooled frames, the other metrics from the combined map. 95% confidence intervals come from 1,000 bootstrap
resamples of squares.

| metric | meaning | squares counted |
|---|---|---|
| W1 | Wasserstein-1 distance between predicted and true 15–150 nm values; if fewer than 50 pixels are predicted in 15–150 nm, the mean distance of the truth from 15 nm | ≥ 5% and ≥ 200 px of true 15–150 nm ice |
| MAE | on true 15–150 nm pixels, gated prediction | as W1 |
| bias | on true 15–150 nm pixels, thickness before gating | as W1 |
| Dice, boundary F1 | ice mask; boundary F1 matches boundaries within 2 px | ≥ 5% true ice |
| area ratio | predicted / true 15–150 nm pixels | as W1 |
| false ice in vacuum | share of true-vacuum pixels predicted as ice; "15–25 nm" counts only the faint part | squares with vacuum |
| false ice in empty squares | the same, on squares with less than 5% true ice | ice-free squares |

## Results

### Validation (924 squares from 19 grids; used to choose the networks and the gates)

| W1 nm | MAE nm | Dice | boundary F1 | area ratio | false ice in vacuum | 15–25 nm | empty squares | bias nm | S |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12.7 [11.9, 13.6] | 59.5 [55.3, 64.1] | 0.697 [0.676, 0.718] | 0.579 [0.560, 0.598] | 1.06 [0.98, 1.14] | 0.204 [0.184, 0.227] | 0.029 [0.022, 0.036] | 0.022 [0.015, 0.032] | +26.3 [21.7, 31.3] | 11.68 |

### Test grid (held out)

274 squares; 267 have valid pixels in the opening, 264 hold ice, and 198 hold enough 15–150 nm ice for MAE.

| W1 nm | MAE nm | Dice | boundary F1 | area ratio | false ice in vacuum | 15–25 nm | empty squares (3) | bias nm | S |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13.9 [12.5, 15.5] | 54.2 [50.8, 57.6] | 0.592 [0.545, 0.639] | 0.501 [0.463, 0.541] | 0.76 [0.66, 0.85] | 0.196 [0.161, 0.234] | 0.010 [0.005, 0.015] | 0.023 | +3.5 [−0.5, 8.1] | 13.23 |

The test grid was never used for training or for any choice, but it was also used to evaluate an earlier version of
the model, so it is no longer a first look at unseen data.

**Per-square agreement on the test grid.** `chronovision-predict` was run on the raw test recording, and the per-square
values were compared with the cryo-EM targets of the same squares (253 squares):

| per-square quantity | Spearman ρ | mean predicted | mean cryo-EM |
|---|---:|---:|---:|
| ice fraction | 0.81 | 0.44 | 0.59 |
| 15–150 nm ice fraction | 0.73 | 0.19 | 0.23 |
| median of 15–150 nm ice (202 squares) | 0.41 | 61 nm | 55 nm |

## Limitations

- **Regression to the mean.** Thin ice reads too thick, and on the test grid thick ice reads too thin. Gated map
  thickness minus the truth, on true 15–150 nm pixels that the gate kept as ice:

  | true thickness (nm) | 15–30 | 30–45 | 45–60 | 60–75 | 75–90 | 90–105 | 105–120 | 120–135 | 135–150 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | validation (nm) | +43 | +26 | +24 | +27 | +28 | +23 | +20 | +13 | +11 |
  | test grid (nm) | +39 | +20 | +17 | +14 | +8 | +2 | −5 | −12 | −18 |

  This is shrinkage plus an offset that depends on the grid, not a constant bias, so subtracting the validation bias
  would not calibrate the model. Rank squares by ice fraction and thin-ice fraction, and read absolute thickness
  values as approximate.
- **Thin ice called vacuum.** The maps call 22% (validation) and 35% (test grid) of true 15–150 nm pixels vacuum.
  Much of the missed ice is patchy, speckled thin ice in the Orion maps that the camera barely resolves.
- **One test grid.** The validation confidence intervals cover variation between squares, not between grids.
- **One setup.** All recordings come from one camera, optics and plunge-freezing setup.
- **Mixed initialisations.** Two networks start from torchvision V1 ImageNet weights and two from V2. Both kinds
  score alike at equal length and seed, but this was not studied further.
- **Coverage.** Squares less than 60% in view in every frame get no prediction. Pixels that were never seen are NaN,
  not vacuum.
- **Speed.** Four networks take four times as long as one: about 1 min for a 270-square grid on an RTX 5090, after
  stabilisation.
