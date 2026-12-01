# ohdeer

Tells you, for every Snapshot Wisconsin deer photo, whether the deer is an antlered adult, an antlerless adult or a fawn, plus season, light, snow, spotted coat and alert posture.

**Macro F1 0.864** (5-fold, grouped by camera trigger, on the 4,880 labelled photos) against **0.576** for the best no-image baseline (month + box size). Entry for the Kaggle hackathon [Snapshot Wisconsin: Oh Deer](https://www.kaggle.com/competitions/snapshot-wi-oh-deer): [the submitted writeup](https://www.kaggle.com/competitions/snapshot-wi-oh-deer/writeups/new-writeup-1796155209862) (text in [`docs/WRITEUP.md`](docs/WRITEUP.md)), predictions in [`submission.csv`](submission.csv).

```bash
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict Snapshot_WI-Oh_Deer_Photos_Test \
  --meta Snapshot_WI-Oh_Deer_test-v1u.csv --locs Snapshot_WI-Oh_Deer_locs-v2.csv \
  --out predictions.csv --submission submission.csv
```
On first run the tool downloads its own model files (~99 MB) from the GitHub release into `~/.cache/ohdeer`, and the pretrained EVA02-L and BioCLIP-2 backbones (~2.5 GB) from Hugging Face; `--fast` skips EVA02-L. Add `--fast` for the single-model mode, `--device cpu` to force CPU.

## Results

| | Macro F1 (CV) |
|---|---|
| Always "adult antlerless" | 0.222 |
| Month of the photo only | 0.553 |
| Month + box position/size (gradient boosting) | 0.576 |
| Frozen EVA02-L features + logistic regression | 0.820 |
| Fine-tuned ConvNeXt-S (384 px crop) | 0.841 |
| **ohdeer: both, + trigger consensus + class bias** | **0.864** |

Per class (CV): adult antlered 0.869, adult antlerless 0.881, fawn 0.846.
At the review threshold (0.86), 66.4% of photos are auto-labelled with 95.0% accuracy; the rest are flagged `needs_review` for volunteers.

Scoring set (1,410 photos, `Snapshot_WI-Oh_Deer_test-v1u.csv`), timed end to end (reading files, EXIF, cropping, every model, writing the CSV), mean of 3 runs:

| Mode | Kaggle Tesla T4 GPU | Kaggle CPU notebook (n/a cores) | Models | CV macro F1 |
|---|---|---|---|---|
| default | 287.0 s (204 ms/photo) | - | ConvNeXt-S + EVA02-L + BioCLIP-2, 658 M parameters | 0.864 |
| `--fast` | 63.1 s (45 ms/photo) | n/a s | ConvNeXt-S + BioCLIP-2, 354 M parameters | 0.846 |

Predicted classes on the scoring set: ADULT_ANTLERLESS 803, ADULT_ANTLERED 388, YOUNG_ANTLERLESS 219. `submission.csv` in this repo is the default-mode output.

## Extra predictions (every photo gets every column)

| Column | What it is | How it was checked | Accuracy | Majority-class baseline |
|---|---|---|---|---|
| `season` | winter / spring / summer / fall from the pixels | true month in the training CSV | 79.0% | 37.6% |
| `light` | day / twilight / night from the pixels | sun elevation from the photo's timestamp and the camera's coordinates | 83.2% | 51.4% |
| `snow` | snow on the ground | 1,146 training photos labelled by a vision model (Claude) | 95.9% | 69.7% |
| `fawn_spots` | a spotted coat is visible (fawn under ~4 months) | same | 97.4% (balanced 91.4%) | 90.8% |
| `vigilant` | head up and alert vs feeding/walking | same | 82.5% | 72.9% |
| `exif_datetime`, `exif_temp_f`, `burst_pos` | camera clock, temperature stamp, frame in the 3-shot burst | read from EXIF | exact | - |
| `sun_elevation_deg`, `light_from_clock` | sun angle at the camera when the photo was taken | NOAA solar formula | ~0.5° | - |

Checks on the scoring set itself, which has no antler/age labels but does have the month and timestamps: `season` matches the month on 78.8% of photos (majority 39.4%); `light` matches the sun-clock label on 84.4% (majority 52.3%); 0 of 380 June-August photos are called snowy; 5 of 159 spotted-coat calls fall outside June-September.

Snow, spots and alertness have no ground truth in the competition data; their labels are machine labels on training photos only (never on the scoring set), so their accuracy is agreement with that labeller.

## How it works

1. Crop a square around the deer box that Snapshot Wisconsin already ships (`bbox_*` columns; without a CSV the whole frame is used).
2. A ConvNeXt-Small (ImageNet-22k) fine-tuned on the 4,880 crops at 384 px, and a logistic-regression head on frozen EVA02-Large 448 px features; their log-probabilities are averaged (weight 0.5).
3. Frames from one camera trigger (same camera, ≤60 s apart, from EXIF) share their evidence: the tool averages their log-probabilities. Training labels of neighbouring frames are never used.
4. A small class bias (picked by cross-fitting) trades a little "adult antlerless" recall for fawn and buck precision, which is what macro F1 rewards.
5. BioCLIP-2 features of the crop and the whole frame feed the extra-prediction heads (plain NumPy, no scikit-learn needed at run time).

```
ohdeer/
  cli.py        command line
  predict.py    pipeline (one pass over the images, all models)
  crops.py exif.py sun.py bursts.py heads.py weights.py
training/
  kernels/      the Kaggle notebooks that made the embeddings and fine-tuned the model
  train_heads.py calibrate.py silver_labels.py
numbers.json    every number in this README, generated
```
Adding a new label: put a CSV of `filename,label` next to the embeddings and add one `fit(...)` line in `training/train_heads.py`; the head appears as a new column.

## Reproduce
- Embeddings + fine-tuning: `training/kernels/*` run as private Kaggle notebooks on a T4 (`kaggle kernels push -p training/kernels/<name>`).
- Heads and calibration: `python training/train_heads.py ...` and `python training/calibrate.py ...` (CPU, under a minute).
- Scoring run with timing: `training/kernels/ohdeer-run`.

## Limits
Scores are cross-validated on the training photos; the scoring set has no public labels. Most photos hold one deer, so herd counts are not attempted. Twilight is the weakest light class. The class bias is tuned for macro F1, not for population ratios.

## Data and models used
Snapshot Wisconsin photos and labels (Wisconsin DNR, via the competition). Pretrained: ConvNeXt-S `convnext_small.fb_in22k_ft_in1k_384`, EVA02-L `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` (timm), BioCLIP-2 `imageomics/bioclip-2` (open_clip).

Built by Touko Ursin with AI agents (Claude). MIT licence.
