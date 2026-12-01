"""Fit the linear heads from frozen embeddings (output of training/kernels/embed) and export them as .npz.
Usage: python training/train_heads.py DATA_DIR EMB_DIR BURSTS_CSV EXIF_CSV SILVER_JSONL OUT_DIR
Also writes cv_heads.json with 5-fold burst-grouped CV accuracy for every head."""
import sys, os, json
from datetime import datetime
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ohdeer.heads import save_head
from ohdeer.sun import sun_elevation, light_class

D, E, BUR, EXIF, SILVER, OUT = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
C = ['ADULT_ANTLERED', 'ADULT_ANTLERLESS', 'YOUNG_ANTLERLESS']
idx = pd.read_csv(E + '/index.csv'); pos = pd.Series(range(len(idx)), index=idx.filename)
loc = pd.read_csv(D + '/Snapshot_WI-Oh_Deer_locs-v2.csv')
tr = (pd.read_csv(D + '/Snapshot_WI-Oh_Deer_data-v2.csv').merge(pd.read_csv(BUR)[['filename', 'b']], on='filename')
      .merge(pd.read_csv(EXIF), on='filename').merge(loc, on='camera_location_seq_no', how='left'))
l2 = lambda x: (x / np.linalg.norm(x.astype(np.float32), axis=1, keepdims=True)).astype(np.float32)
ti = pos[tr.filename].values
cv = {}

def fit(X, y, groups, name, C_=0.5, strat=False):
    y = np.asarray(y).astype(str)
    oof = np.empty(len(y), dtype=object)
    folds = (StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups) if strat else GroupKFold(5).split(X, y, groups))
    for a, v in folds:
        s = StandardScaler().fit(X[a]); m = LogisticRegression(C=C_ / X.shape[1] ** 0.5, max_iter=3000, class_weight='balanced').fit(s.transform(X[a]), y[a])
        oof[v] = m.predict(s.transform(X[v]))
    oof = oof.astype(str); maj = pd.Series(y).value_counts().index[0]
    cv[name] = {'n': int(len(y)), 'accuracy': round(accuracy_score(y, oof), 4), 'balanced_accuracy': round(balanced_accuracy_score(y, oof), 4),
                'majority_baseline_accuracy': round(float((y == maj).mean()), 4), 'macro_f1': round(f1_score(y, oof, average='macro'), 4),
                'class_counts': {k: int(v) for k, v in pd.Series(y).value_counts().items()}}
    print(name, cv[name], flush=True)
    s = StandardScaler().fit(X); m = LogisticRegression(C=C_ / X.shape[1] ** 0.5, max_iter=3000, class_weight='balanced').fit(s.transform(X), y)
    save_head(f'{OUT}/head_{name}.npz', s, m)
    return oof

# main head on EVA02-L crop embeddings (antler/age)
Xe = l2(np.load(E + '/eva02L448_crop.npy'))[ti]
fit(Xe, (tr.age_status + '_' + tr.antler_status).values, tr.b, 'main_eva02L', strat=True)
# extras on BioCLIP-2 (whole frame + crop)
SFX = os.environ.get('BIOCLIP_SUFFIX', '_noflip')  # inference uses one pass (no flip) for BioCLIP-2
Xb = np.hstack([l2(np.load(E + f'/bioclip2_full{SFX}.npy')), l2(np.load(E + f'/bioclip2_crop{SFX}.npy'))])
season = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring', 6: 'summer', 7: 'summer', 8: 'summer', 9: 'fall', 10: 'fall', 11: 'fall'}
fit(Xb[ti], tr.month.map(season).values, tr.b, 'season')
el = [sun_elevation(datetime.strptime(t, '%Y:%m:%d %H:%M:%S'), la, lo) for t, la, lo in zip(tr.exif_datetime, tr.ll_lat_dd_centroid_amt, tr.ll_long_dd_centroid_amt)]
fit(Xb[ti], [light_class(e) for e in el], tr.b, 'light')
s = pd.DataFrame([json.loads(l) for l in open(SILVER)])
s = s[s['error'].isna()] if 'error' in s else s
s = s.merge(tr[['filename', 'b']], on='filename'); si = pos[s.filename].values
fit(Xb[si], np.where(s.snow_on_ground.astype(bool), 'snow', 'no_snow'), s.b, 'snow')
fit(Xb[si], np.where(s.fawn_spots_visible.astype(bool), 'spotted', 'not_spotted'), s.b, 'fawn_spots')
fit(Xb[si], np.where(s.head_posture == 'up_alert', 'head_up_alert', 'not_alert'), s.b, 'vigilant')
json.dump(cv, open(f'{OUT}/cv_heads.json', 'w'), indent=1)
