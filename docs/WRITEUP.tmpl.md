`ohdeer` is a pip-installable tool. Point it at a folder of Snapshot Wisconsin photos and it writes, per photo, adult antlered / adult antlerless / fawn (YOUNG_ANTLERLESS) with a confidence and a `needs_review` flag, plus season, light, snow, spotted coat, alert posture, and the EXIF clock, temperature and sun angle.

**Macro F1 {{cv_f1}}**, self-reported: 5-fold CV on the 4,880 labelled photos, folds grouped by camera trigger (the scoring set has no public labels). No-image baseline: {{baseline_f1}}. Per class: antlered {{f1_aa}}, antlerless {{f1_al}}, fawn {{f1_ya}}. Attached `submission.csv` ({{n_test}} photos) is the default mode.

**Speed**, default mode, whole scoring set, mean of 3 runs: **{{t_gpu_full}} s** on one Kaggle T4, including EXIF, crops, loading cached models and writing the CSV. `--fast` (no EVA02-L): {{t_gpu_fast}} s{{cpu_part}}, CV F1 {{fast_cv_f1}}. Size: {{params_full_m}} M parameters ({{params_fast_m}} M fast).

| Extra (from pixels only) | Score | Majority |
|---|---|---|
| season, vs true month | {{acc_season}} | {{base_season}} |
| light, vs sun angle at the camera | {{acc_light}} | {{base_light}} |
| snow* | {{acc_snow}} | {{base_snow}} |
| spotted coat* | {{acc_spots}} | {{base_spots}} |
| alert, head up* | {{acc_vig}} | {{base_vig}} |

*agreement with Claude labels on {{n_silver}} training photos. On the scoring set: season matches the month on {{test_season_acc}}, {{test_snow_summer}} of {{test_summer_n}} summer photos called snowy. In CV, top-class confidence ≥ {{review_threshold}} covers {{auto_share}} of photos at {{auto_acc}} accuracy; the rest are flagged for review.

**How:** the class models see only the crop around the provided box (whole frame if none); no month or EXIF. Fine-tuned ConvNeXt-S (384 px) + logistic head on frozen EVA02-L (448 px); frames of one trigger (same camera, 60 s) averaged; a small class bias tuned for macro F1 (not for population ratios). BioCLIP-2 features feed the extras.

```
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict PHOTOS --meta test.csv --locs locs.csv --submission submission.csv
```

Code and notebooks (MIT): https://github.com/ToukoUrsin/ohdeer. Built by Touko Ursin with AI agents (Claude).
