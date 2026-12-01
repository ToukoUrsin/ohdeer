"""Collect every number shown in README/WRITEUP into numbers.json, then render docs/*.tmpl.md.
Usage: python training/make_numbers.py RESULTS_DIR   (RESULTS_DIR holds baselines.json calib.json cv_heads.json timing_gpu.json timing_cpu.json predictions_full.csv)"""
import sys, os, json, re
import pandas as pd
R = sys.argv[1]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
j = lambda f: json.load(open(os.path.join(R, f)))
b, c, h = j('baselines.json'), j('calib.json'), j('cv_heads.json')
tg = j('timing_gpu.json')
tc = j('timing_cpu.json') if os.path.exists(os.path.join(R, 'timing_cpu.json')) else None
p = pd.read_csv(os.path.join(R, 'predictions_full.csv'))
mean = lambda t, m: round(sum(r['seconds'] for r in t['runs'] if r['mode'] == m) / max(1, sum(r['mode'] == m for r in t['runs'])), 1)
sea = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring', 6: 'summer', 7: 'summer', 8: 'summer', 9: 'fall', 10: 'fall', 11: 'fall'}
f2 = lambda x: f'{x:.3f}'
pct = lambda x: f'{100 * x:.1f}%'
n = {
    'cv_f1': f2(c['crossfit_macro_f1']), 'baseline_f1': f2(b['gbm_month_bbox']), 'majority_f1': f2(b['majority']), 'month_f1': f2(b['month_prior']),
    'eva_f1': f2(c['eva_head_only']), 'ft_f1': f2(c['finetuned_only']), 'fast_cv_f1': f2(float(c['by_weight_burst']['1.0'])),
    'f1_aa': f2(c['per_class_f1_final']['ADULT_ANTLERED']), 'f1_al': f2(c['per_class_f1_final']['ADULT_ANTLERLESS']), 'f1_ya': f2(c['per_class_f1_final']['YOUNG_ANTLERLESS']),
    'review_threshold': f'{c["review_threshold"]:.2f}', 'auto_share': pct(c['auto_accept_share']), 'auto_acc': pct(c['auto_accept_accuracy']),
    'ens_w': f'{c["ensemble_weight"]:.1f}',
    'n_test': f'{len(p):,}', 'test_csv': tg['test_csv'],
    't_gpu_full': mean(tg, 'full'), 't_gpu_fast': mean(tg, 'fast'), 'gpu_name': tg['device'],
    't_cpu_fast': mean(tc, 'fast') if tc else 'n/a', 'cpu_count': tc['cpus'] if tc else 'n/a',
    'ms_per_photo_full': round(1000 * mean(tg, 'full') / len(p)), 'ms_per_photo_fast': round(1000 * mean(tg, 'fast') / len(p)),
    'params_full_m': round(49.5 + 304.1 + 304.0), 'params_fast_m': round(49.5 + 304.0),
    'test_counts': ', '.join(f'{k} {v}' for k, v in p.deer_class.value_counts().items()),
    'n_silver': f'{h["snow"]["n"]:,}',
    'acc_season': pct(h['season']['accuracy']), 'base_season': pct(h['season']['majority_baseline_accuracy']),
    'acc_light': pct(h['light']['accuracy']), 'base_light': pct(h['light']['majority_baseline_accuracy']),
    'acc_snow': pct(h['snow']['accuracy']), 'base_snow': pct(h['snow']['majority_baseline_accuracy']),
    'acc_spots': pct(h['fawn_spots']['accuracy']), 'bacc_spots': pct(h['fawn_spots']['balanced_accuracy']), 'base_spots': pct(h['fawn_spots']['majority_baseline_accuracy']),
    'acc_vig': pct(h['vigilant']['accuracy']), 'base_vig': pct(h['vigilant']['majority_baseline_accuracy']),
    'test_season_acc': pct((p.season == p.month.map(sea)).mean()), 'test_season_base': pct(p.month.map(sea).value_counts(normalize=True).max()),
    'test_light_acc': pct((p.light == p.light_from_clock).mean()), 'test_light_base': pct(p.light_from_clock.value_counts(normalize=True).max()),
    'test_snow_summer': int(((p.snow == 'snow') & (p.month.isin([6, 7, 8]))).sum()), 'test_summer_n': int(p.month.isin([6, 7, 8]).sum()),
    'test_spots_oct_may': int(((p.fawn_spots == 'spotted') & (~p.month.isin([6, 7, 8, 9]))).sum()), 'test_spotted_n': int((p.fawn_spots == 'spotted').sum()),
    'cpu_part': (f', {mean(tc, "fast")} s on a {tc["cpus"]}-core Kaggle CPU notebook') if tc else '',
    'weights_mb': round(sum(os.path.getsize(os.path.join(R, 'weights', f)) for f in os.listdir(os.path.join(R, 'weights'))) / 1e6) if os.path.isdir(os.path.join(R, 'weights')) else 'n/a',
}
json.dump(n, open(os.path.join(ROOT, 'numbers.json'), 'w'), indent=1)
for t in ('README', 'WRITEUP'):
    src = os.path.join(ROOT, 'docs', t + '.tmpl.md')
    if not os.path.exists(src):
        continue
    s = open(src).read()
    miss = sorted(set(re.findall(r'{{(\w+)}}', s)) - set(n))
    if miss:
        raise SystemExit(f'{t}: no value for {miss}')
    out = re.sub(r'{{(\w+)}}', lambda m: str(n[m.group(1)]), s)
    open(os.path.join(ROOT, t + '.md' if t == 'README' else 'docs/WRITEUP.md'), 'w').write(out)
print(json.dumps(n, indent=1))
