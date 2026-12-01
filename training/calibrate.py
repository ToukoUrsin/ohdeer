"""Pick ensemble weight, class bias and review threshold from out-of-fold predictions (cross-fitted, so the reported F1 is not tuned on itself).
Usage: python training/calibrate.py DATA_DIR BURSTS_CSV OOF_FINETUNED.npy OOF_EVA_HEAD.npy OUT_JSON"""
import sys, json, itertools
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
D, BUR, A, B, OUT = sys.argv[1:6]
C = ['ADULT_ANTLERED', 'ADULT_ANTLERLESS', 'YOUNG_ANTLERLESS']
tr = pd.read_csv(D + '/Snapshot_WI-Oh_Deer_data-v2.csv').merge(pd.read_csv(BUR)[['filename', 'b']], on='filename')
y = (tr.age_status + '_' + tr.antler_status).map({c: i for i, c in enumerate(C)}).values
def logp(p):
    if p.min() < 0 or p.max() > 1:
        p = p - p.max(1, keepdims=True); return p - np.log(np.exp(p).sum(1, keepdims=True))
    return np.log(p + 1e-6)
a, b = logp(np.load(A)), logp(np.load(B))
f1 = lambda yt, lp: f1_score(yt, lp.argmax(1), average='macro')
burst = lambda lp: pd.DataFrame(lp).groupby(tr.b.values).transform('mean').values
grid_b = list(itertools.product(np.round(np.linspace(-0.6, 0.6, 13), 2), repeat=2))
def tune(idx, w):
    lp = burst(w * a + (1 - w) * b)[idx]; yy = y[idx]
    return max(grid_b, key=lambda bb: f1(yy, lp + np.array([bb[0], 0, bb[1]])))
res = {}
res['finetuned_only'] = f1(y, a); res['eva_head_only'] = f1(y, b)
ws = np.round(np.linspace(0, 1, 11), 1)
res['by_weight_burst'] = {str(w): round(f1(y, burst(w * a + (1 - w) * b)), 4) for w in ws}
# cross-fitted: choose w and bias on 4/5 of the OOF rows, score the held-out 1/5
pred = np.zeros(len(y), int); chosen = []
for tr_i, te_i in StratifiedGroupKFold(5, shuffle=True, random_state=7).split(tr, y, tr.b):
    w = max(ws, key=lambda w: f1(y[tr_i], burst(w * a + (1 - w) * b)[tr_i]))
    bb = tune(tr_i, w); chosen.append((float(w), bb))
    pred[te_i] = (burst(w * a + (1 - w) * b)[te_i] + np.array([bb[0], 0, bb[1]])).argmax(1)
res['crossfit_macro_f1'] = f1_score(y, pred, average='macro'); res['crossfit_choices'] = [(w, list(map(float, bb))) for w, bb in chosen]
w = max(ws, key=lambda w: f1(y, burst(w * a + (1 - w) * b))); bb = tune(np.arange(len(y)), w)
lp = burst(w * a + (1 - w) * b) + np.array([bb[0], 0, bb[1]])
p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
conf, ok = p.max(1), p.argmax(1) == y
thr = None
for t in np.round(np.arange(0.5, 1.0, 0.01), 2):
    sel = conf >= t
    if sel.sum() and ok[sel].mean() >= 0.95:
        thr = float(t); break
sel = conf >= thr
res.update({'ensemble_weight': float(w), 'class_bias': [float(bb[0]), 0.0, float(bb[1])], 'review_threshold': thr,
            'auto_accept_share': float(sel.mean()), 'auto_accept_accuracy': float(ok[sel].mean()), 'review_share': float(1 - sel.mean()),
            'per_class_f1_final': dict(zip(C, map(float, f1_score(y, lp.argmax(1), average=None)))), 'in_sample_tuned_f1': f1(y, lp)})
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, 'w'), indent=1)
