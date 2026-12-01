`ohdeer` is a pip-installable tool. Point it at a folder of Snapshot Wisconsin photos and it writes, per photo, adult antlered / adult antlerless / fawn (YOUNG_ANTLERLESS) with a confidence and a `needs_review` flag, plus season, light, snow, spotted coat, alert posture, and the EXIF clock, temperature and sun angle.

**Macro F1 0.864**, self-reported: 5-fold CV on the 4,880 labelled photos, folds grouped by camera trigger (the scoring set has no public labels). No-image baseline: 0.576. Per class: antlered 0.869, antlerless 0.881, fawn 0.846. Attached `submission.csv` (1,410 photos) is the default mode.

**Speed**, default mode, whole scoring set, mean of 3 runs: **287.0 s** on one Kaggle T4, including EXIF, crops, loading cached models and writing the CSV. `--fast` (no EVA02-L): 63.1 s, CV F1 0.846. Size: 658 M parameters (354 M fast).

| Extra (from pixels only) | Score | Majority |
|---|---|---|
| season, vs true month | 79.0% | 37.6% |
| light, vs sun angle at the camera | 83.2% | 51.4% |
| snow* | 95.9% | 69.7% |
| spotted coat* | 97.4% | 90.8% |
| alert, head up* | 82.5% | 72.9% |

*agreement with Claude labels on 1,146 training photos. On the scoring set: season matches the month on 78.8%, 0 of 380 summer photos called snowy. In CV, top-class confidence ≥ 0.86 covers 66.4% of photos at 95.0% accuracy; the rest are flagged for review.

**How:** the class models see only the crop around the provided box (whole frame if none); no month or EXIF. Fine-tuned ConvNeXt-S (384 px) + logistic head on frozen EVA02-L (448 px); frames of one trigger (same camera, 60 s) averaged; a small class bias tuned for macro F1 (not for population ratios). BioCLIP-2 features feed the extras.

```
pip install git+https://github.com/ToukoUrsin/ohdeer
ohdeer predict PHOTOS --meta test.csv --locs locs.csv --submission submission.csv
```

Code and notebooks (MIT): https://github.com/ToukoUrsin/ohdeer. Built by Touko Ursin with AI agents (Claude).
