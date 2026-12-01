# ohdeer

Tells you, for every Snapshot Wisconsin deer photo, whether the deer is an antlered adult, an antlerless adult or a fawn, plus season, light, snow, spotted coat and alert posture.

**Macro F1 {{cv_f1}}** (5-fold, grouped by camera trigger, on the 4,880 labelled photos) against **{{baseline_f1}}** for the best no-image baseline (month + box size). Entry for the Kaggle hackathon [Snapshot Wisconsin: Oh Deer](https://www.kaggle.com/competitions/snapshot-wi-oh-deer): [the submitted writeup](https://www.kaggle.com/competitions/snapshot-wi-oh-deer/writeups/new-writeup-1796155209862) (text in [`docs/WRITEUP.md`](docs/WRITEUP.md)), predictions in [`submission.csv`](submission.csv).

```bash
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict Snapshot_WI-Oh_Deer_Photos_Test \
  --meta Snapshot_WI-Oh_Deer_test-v1u.csv --locs Snapshot_WI-Oh_Deer_locs-v2.csv \
  --out predictions.csv --submission submission.csv
```
On first run the tool downloads its own model files (~{{weights_mb}} MB) from the GitHub release into `~/.cache/ohdeer`, and the pretrained EVA02-L and BioCLIP-2 backbones (~2.5 GB) from Hugging Face; `--fast` skips EVA02-L. Add `--fast` for the single-model mode, `--device cpu` to force CPU.

## Results

| | Macro F1 (CV) |
|---|---|
| Always "adult antlerless" | {{majority_f1}} |
| Month of the photo only | {{month_f1}} |
| Month + box position/size (gradient boosting) | {{baseline_f1}} |
| Frozen EVA02-L features + logistic regression | {{eva_f1}} |
| Fine-tuned ConvNeXt-S (384 px crop) | {{ft_f1}} |
| **ohdeer: both, + trigger consensus + class bias** | **{{cv_f1}}** |

Per class (CV): adult antlered {{f1_aa}}, adult antlerless {{f1_al}}, fawn {{f1_ya}}.
At the review threshold ({{review_threshold}}), {{auto_share}} of photos are auto-labelled with {{auto_acc}} accuracy; the rest are flagged `needs_review` for volunteers.

Scoring set ({{n_test}} photos, `{{test_csv}}`), timed end to end (reading files, EXIF, cropping, every model, writing the CSV), mean of 3 runs:

| Mode | Kaggle {{gpu_name}} GPU | Kaggle CPU notebook ({{cpu_count}} cores) | Models | CV macro F1 |
|---|---|---|---|---|
| default | {{t_gpu_full}} s ({{ms_per_photo_full}} ms/photo) | - | ConvNeXt-S + EVA02-L + BioCLIP-2, {{params_full_m}} M parameters | {{cv_f1}} |
| `--fast` | {{t_gpu_fast}} s ({{ms_per_photo_fast}} ms/photo) | {{t_cpu_fast}} s | ConvNeXt-S + BioCLIP-2, {{params_fast_m}} M parameters | {{fast_cv_f1}} |

Predicted classes on the scoring set: {{test_counts}}. `submission.csv` in this repo is the default-mode output.

## Extra predictions (every photo gets every column)

| Column | What it is | How it was checked | Accuracy | Majority-class baseline |
|---|---|---|---|---|
| `season` | winter / spring / summer / fall from the pixels | true month in the training CSV | {{acc_season}} | {{base_season}} |
| `light` | day / twilight / night from the pixels | sun elevation from the photo's timestamp and the camera's coordinates | {{acc_light}} | {{base_light}} |
| `snow` | snow on the ground | {{n_silver}} training photos labelled by a vision model (Claude) | {{acc_snow}} | {{base_snow}} |
| `fawn_spots` | a spotted coat is visible (fawn under ~4 months) | same | {{acc_spots}} (balanced {{bacc_spots}}) | {{base_spots}} |
| `vigilant` | head up and alert vs feeding/walking | same | {{acc_vig}} | {{base_vig}} |
| `exif_datetime`, `exif_temp_f`, `burst_pos` | camera clock, temperature stamp, frame in the 3-shot burst | read from EXIF | exact | - |
| `sun_elevation_deg`, `light_from_clock` | sun angle at the camera when the photo was taken | NOAA solar formula | ~0.5° | - |

Checks on the scoring set itself, which has no antler/age labels but does have the month and timestamps: `season` matches the month on {{test_season_acc}} of photos (majority {{test_season_base}}); `light` matches the sun-clock label on {{test_light_acc}} (majority {{test_light_base}}); {{test_snow_summer}} of {{test_summer_n}} June-August photos are called snowy; {{test_spots_oct_may}} of {{test_spotted_n}} spotted-coat calls fall outside June-September.

Snow, spots and alertness have no ground truth in the competition data; their labels are machine labels on training photos only (never on the scoring set), so their accuracy is agreement with that labeller.

## How it works

1. Crop a square around the deer box that Snapshot Wisconsin already ships (`bbox_*` columns; without a CSV the whole frame is used).
2. A ConvNeXt-Small (ImageNet-22k) fine-tuned on the 4,880 crops at 384 px, and a logistic-regression head on frozen EVA02-Large 448 px features; their log-probabilities are averaged (weight {{ens_w}}).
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
