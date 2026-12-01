# ohdeer

Tells you, for every Snapshot Wisconsin deer photo, whether the deer is an antlered adult, an antlerless adult or a fawn, plus season, light, snow, spotted coat and alert posture.

**Macro F1 {{cv_f1}}** (5-fold, grouped by camera trigger, on the 4,880 labelled photos) against **{{baseline_f1}}** for the best no-image baseline (month + box size). Entry for the Kaggle hackathon [Snapshot Wisconsin: Oh Deer](https://www.kaggle.com/competitions/snapshot-wi-oh-deer).

```bash
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict Snapshot_WI-Oh_Deer_Photos_Test \
  --meta Snapshot_WI-Oh_Deer_test-v1u.csv --locs Snapshot_WI-Oh_Deer_locs-v2.csv \
  --out predictions.csv --submission submission.csv
```
Model files (~{{weights_mb}} MB) download once from the GitHub release into `~/.cache/ohdeer`. Add `--fast` for the single-model mode, `--device cpu` to force CPU.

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

Scoring set ({{n_test}} photos, `{{test_csv}}`):
- Time for the whole set, including reading files, cropping, all models and writing the CSV: **{{t_gpu_full}} s** (full) / **{{t_gpu_fast}} s** (`--fast`) on one Kaggle Tesla T4 GPU, mean of 3 runs; **{{t_cpu_fast}} s** with `--fast` on the {{cpu_count}}-core Kaggle CPU notebook.
- Compute: one T4 (16 GB); peak model size {{params_m}} M parameters across the models.
- Class counts predicted: {{test_counts}}.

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
