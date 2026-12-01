`ohdeer` is a command-line tool and Python package. Point it at a folder of Snapshot Wisconsin photos and it writes one row per photo: adult antlered, adult antlerless or fawn, with a confidence and a `needs_review` flag, plus five ecological extras and the camera's own clock, temperature and sun angle.

## Score
- **Macro F1 {{cv_f1}}** (self-reported): 5-fold cross-validation on the 4,880 labelled photos, folds grouped by camera trigger so frames of one burst never sit on both sides. Best no-image baseline (month + box size): {{baseline_f1}}.
- Per class: adult antlered {{f1_aa}}, adult antlerless {{f1_al}}, fawn {{f1_ya}}.
- `submission.csv` for the {{n_test}} scoring photos is attached.

## Speed and compute ({{n_test}} scoring photos, everything included, mean of 3 runs)
- Default: **{{t_gpu_full}} s** on one Kaggle {{gpu_name}} ({{ms_per_photo_full}} ms per photo).
- `--fast`: **{{t_gpu_fast}} s** on the T4, **{{t_cpu_fast}} s** on a {{cpu_count}}-core Kaggle CPU notebook, no GPU (CV F1 {{fast_cv_f1}}).

## Additional predictions (in every row)
| Column | Accuracy | Majority baseline | Checked against |
|---|---|---|---|
| season | {{acc_season}} | {{base_season}} | true month (CV); {{test_season_acc}} on the scoring set |
| light: day / twilight / night | {{acc_light}} | {{base_light}} | sun elevation from timestamp + camera location; {{test_light_acc}} on the scoring set |
| snow on ground | {{acc_snow}} | {{base_snow}} | {{n_silver}} training photos labelled by a vision model |
| spotted fawn coat | {{acc_spots}} | {{base_spots}} | same |
| alert, head up | {{acc_vig}} | {{base_vig}} | same |

Plus `exif_datetime`, `exif_temp_f`, burst frame, `sun_elevation_deg`. Of the scoring photos, {{test_snow_summer}} June-August photos are called snowy and {{test_spots_oct_may}} spotted coats fall outside June-September. At confidence {{review_threshold}} the tool auto-labels {{auto_share}} of photos at {{auto_acc}} accuracy and flags the rest for volunteers.

## How it works
1. Square crop around the deer box Snapshot Wisconsin already provides.
2. ConvNeXt-Small fine-tuned on the crops (384 px) + logistic regression on frozen EVA02-Large features (448 px); log-probabilities averaged.
3. Frames of one camera trigger (same camera, 60 s, from EXIF) are averaged. Training labels of neighbouring frames are never used.
4. BioCLIP-2 features of crop and whole frame feed small NumPy heads for the extras.

## Use it
```
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict PHOTOS_DIR --meta test.csv --locs locs.csv --out predictions.csv --submission submission.csv
```
Weights download on first run. Training notebooks, head fitting, calibration and the timing notebook are in `training/`; every number here is generated into `numbers.json`.

Limits: the F1 is cross-validated, not measured on the hidden labels; snow, spots and alertness are scored against machine labels.

Code (MIT): https://github.com/ToukoUrsin/ohdeer . Built by Touko Ursin with AI agents (Claude).
