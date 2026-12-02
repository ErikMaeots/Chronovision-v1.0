# Chronovision

Chronovision maps the ice of a cryo-EM grid before it goes into the microscope. From a high-speed camera
recording of the grid it predicts, for every grid square, where there is ice and how thick it is, and it summarises
each square for screening: ice coverage, thin-ice (15–150 nm) coverage and the thickness distribution.

![Test grid: camera, Chronovision prediction and cryo-EM thickness](docs/images/test_grid.png)

*The test grid, which was never used for training. Left: stabilised mean of the camera recording. Middle:
Chronovision. Right: the cryo-EM thickness of the same squares (Orion), mapped into the camera frame.*

## How it works

1. **Stabilise.** All frames are registered into one canvas (translation tracking with momentum, placement of
   separate segments, and a robust pose graph).
2. **Find the grid squares** on the mean projection and index them on the grid lattice.
3. **Crop** each square, rectified, from up to 16 frames that show at least 60% of it. Crops keep the native 12-bit
   intensity and 10 px of context on a 128 × 128 canvas.
4. **Predict.** Four networks (ResNet-101 encoder, ASPP and skip decoder, with ice-probability, regression and
   ordinal thickness heads) predict ice probability and thickness for every pixel of every crop.
5. **Combine.**
   - Maps: the four networks are averaged per frame; then the mean probability and the (lower) median thickness are
     taken over frames and gated (vacuum below probability 0.35, otherwise at least 15 nm).
   - Per-square statistics: every frame of every network is gated on its own (at 0.325), and all of them are pooled.

## Installation

Python 3.10 or newer. A CUDA GPU is strongly recommended.

```bash
git clone https://github.com/ErikMaeots/Chronovision-v1.0.git chronovision
cd chronovision
pip install -e .
```

To use a GPU, install the PyTorch build for your CUDA version first (see pytorch.org).

## Model weights

The four networks, about 250 MB each, are not stored in git. Download `member_0.pth` … `member_3.pth` from the
[v1.0 release](https://github.com/ErikMaeots/Chronovision-v1.0/releases/tag/v1.0) into `weights/`, next to `ensemble.json`. Then check them:

```bash
cd weights && sha256sum -c SHA256SUMS
```

Every member is also checked against `ensemble.json` when it is loaded.

## Predicting a recording

```bash
chronovision-predict --recording path/to/recording --model weights/ensemble.json --output results/grid1
```

**Input.** A folder of consecutively numbered TIFF frames from a Photron high-speed camera, as saved by the camera
software: 16-bit files holding 12-bit values in the upper 12 bits. Chronovision was trained on a single camera and
optics setup: 1280 × 1024 px frames in which a grid square is about 60–80 px wide. Recordings from other setups are
untested.

**Steps and time.** On an RTX 5090, a 270-square grid takes about 1 min to stabilise and about 1 min to predict.

- Stabilisation keeps all frames on the GPU, about 5 MB per frame; with `--device cpu` it runs, but slowly.
- To reuse an earlier stabilisation, pass `--stabilization <folder>`.
- Other options: `--frames-per-square` (default 16, which the gates were tuned for), `--batch-size`, `--device`.
- The output folder must be new or empty.

**Output.**

| file | content |
|---|---|
| `squares.csv` | one row per square (columns below) |
| `histograms.csv` | per square: pixel counts in 5 nm bins from 15 to 150 nm, averaged over its frames and the four networks |
| `square_maps.npz` | per square: `square_<id>_thickness_nm` (0 = vacuum, NaN = never seen) and `square_<id>_ice_probability` |
| `grid_thickness_nm.npy`, `grid_thickness.png` | all squares on the stabilised canvas (NaN outside squares); the PNG shows 0–300 nm |
| `stabilization/` | `poses.csv`, `links.csv`, `mean_projection.npy`, `coverage_count.npy`, `stabilization.json` (unless `--stabilization` was given) |
| `run.json` | model, gates, parameters, detection and timing |

| `squares.csv` column | meaning |
|---|---|
| `square_id`, `cell_n`, `cell_m` | square index and its grid-lattice cell |
| `centre_x`, `centre_y` | centre on the stabilised canvas (px) |
| `frames` | number of frames used |
| `seen_fraction` | share of the square opening seen in at least one frame |
| `ice_fraction` | share of the seen opening that is ice (≥ 15 nm) |
| `thin_ice_fraction_15_150nm` | share of the seen opening with 15–150 nm ice |
| `thick_fraction_above_150nm` | share of the seen opening thicker than 150 nm |
| `p10_nm_15_150`, `median_nm_15_150`, `p90_nm_15_150`, `mean_nm_15_150` | distribution of the 15–150 nm ice |

The fractions and percentiles all come from the pooled per-frame values.

**Reading the results.**

- **Rank squares by `ice_fraction` and `thin_ice_fraction_15_150nm`.** Across squares of the test grid, these follow
  cryo-EM closely (Spearman ρ 0.81 and 0.73).
- **Treat thickness values as approximate.** Predictions shrink towards the middle of the range: 15–30 nm ice reads
  about 40 nm too thick, and the error of thicker ice varies from grid to grid. Per-square median thickness ranks
  squares only weakly (ρ 0.41).
- **Expect conservative coverage of patchy thin ice.** 22–35% of the true 15–150 nm pixels are called vacuum.
  Vacuum itself is clean: in ice-free validation squares, about 2% of the pixels are called ice.
- **NaN means not seen, not vacuum.** A square that is less than 60% in view in every frame gets no prediction.

## Accuracy

Accuracy is measured per square, on the square opening, exactly as `chronovision-predict` combines frames (16 frames
per square), against the cryo-EM thickness. 95% bootstrap confidence intervals are taken over squares.

| | squares | W1 (nm) | MAE (nm) | Dice | boundary F1 | bias (nm) |
|---|---:|---:|---:|---:|---:|---:|
| validation, 19 grids | 924 | 12.7 [11.9, 13.6] | 59.5 [55.3, 64.1] | 0.70 [0.68, 0.72] | 0.58 [0.56, 0.60] | +26.3 [21.7, 31.3] |
| test grid | 267 | 13.9 [12.5, 15.5] | 54.2 [50.8, 57.6] | 0.59 [0.55, 0.64] | 0.50 [0.46, 0.54] | +3.5 [−0.5, 8.1] |

- **W1** is the Wasserstein distance between the predicted and the true 15–150 nm thickness distribution of a square.
- **MAE** and **bias** are measured on true 15–150 nm pixels; **Dice** and **boundary F1** on the ice mask.
- The validation squares were used to choose the checkpoints and the gates.
- The test grid was held out from training and was not used to choose checkpoints or gates.

Details, including per-thickness calibration and limitations, are in the [model card](docs/MODEL_CARD.md).

## Python

```python
from chronovision.model import gate, load_predictor, resolve_device

predictor = load_predictor("weights/ensemble.json", resolve_device())        # GPU if available, else CPU
thickness, probability = predictor.thickness_and_probability(crops)   # crops: (N, 128, 128) camera values 0-4095
ice_nm = gate(thickness.mean(1), probability.mean(1), predictor.map_gate)  # (N, 128, 128): 0 = vacuum, else >= 15 nm
```

Crops must be made like the training crops: the square opening rectified and centred with 10 px of context, and 0
outside the camera view. `chronovision.squares.camera_crop` makes them, as `chronovision.predict` does. The networks
run in bfloat16 on GPUs that support it and in float32 otherwise, so CPU results differ slightly from the published
numbers.

## Building training data, training and evaluating

[docs/TRAINING.md](docs/TRAINING.md) describes every step:

- pairing recordings with cryo-EM atlases;
- camera-to-atlas alignment;
- export of training pairs and assembly of the dataset;
- training, ensembling and evaluation.

| command | step |
|---|---|
| `chronovision-stabilize` | stabilise a recording |
| `chronovision-pair` | find which cryo-EM atlas a recording shows, and where |
| `chronovision-align` | refine the camera-to-atlas transform on the square lattice |
| `chronovision-export` | export camera crops and cryo-EM thickness targets per square |
| `chronovision-assemble` | assemble the dataset and its train/validation/test split |
| `chronovision-train` | train one network |
| `chronovision-ensemble` | tune the ensemble's gates and write its manifest |
| `chronovision-evaluate` | evaluate a model as `chronovision-predict` uses it |

## Repository layout

```
chronovision/
  predict.py        whole-recording prediction (chronovision-predict)
  stabilize.py      frame registration and pose graph
  camera.py         reading recordings
  canvas.py         stabilised canvas and mean projection
  squares.py        grid-square detection, frame selection and crops
  model.py          network, checkpoints and ensemble
  dataset/          pairing, alignment, cryo-EM atlas and thickness, pair export, dataset assembly
  training/         data loading, losses, metrics, training, ensemble, evaluation
weights/            ensemble.json and SHA256SUMS (download the member weights, see above)
docs/               model card and training guide
```

## Citation

If you use Chronovision, please cite:

> Mäeots, M.-E., Tupin, S., Esfahani, M. M. N., Rodriguez Molina, J. B., Clapperton, J. A., Amin, A., Imbert, A. &
> Enchev, R. I. Chronobot: Deep learning guided time-resolved cryo-EM captures molecular choreography of RecA in
> homology search. *bioRxiv* (2025). https://doi.org/10.1101/2025.04.21.649820

## License

Copyright © 2026 The Francis Crick Institute. Released under the [MIT License](LICENSE).
