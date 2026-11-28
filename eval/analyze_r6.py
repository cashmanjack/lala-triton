"""Round 6/7 verdicts.  python3 eval/analyze_r6.py [--glob 'results/r6/r6_fresh*_s?.csv'] [--out results/r6/r6]
Per dtype and method, vs ind_auto AND (round 7) vs ind_triton when present, with a cuBLAS column: (i) geomean <= 1.03, (ii) worst <= 1.15,
(iii) M<=32 worst vs oracle <= 1.10, (iv) bf16 no-regression vs ours1pc (vs ind_auto), (vi) 5g/5h tuning time; plus Kendall tau on the oracle pool (M<=32).
Writes <out>_summary.json and <out>_per_shape.csv (defaults reproduce the round-6 file names)."""
import argparse, glob, json, os, sys, numpy as np, pandas as pd
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdicts as V
ap = argparse.ArgumentParser(); ap.add_argument('--glob', default='results/r6/r6_fresh*_s?.csv'); ap.add_argument('--out', default='results/r6/r6'); a = ap.parse_args()
files = [f for f in sorted(glob.glob(a.glob)) if not f.endswith('_oraclepool.csv')]
d = pd.concat([pd.read_csv(f) for f in files])
t = V.table(d)
# 5e/5f/5ef equal ours1pc by construction at M>64 (offline-verified); fill so every method covers all shapes
for m in ('ours1e', 'ours1f', 'ours1ef'):
    if m in t: t[m] = t[m].fillna(t.ours1pc.where(t.M > 64))
gm = V.gm
out = V.verdicts(t)
for dt, g in t.groupby('dtype'):          # (iv): bf16 no-regression vs ours1pc (as registered: vs ind_auto)
    if dt != 'bf16' or 'ours1pc' not in g: continue
    for m, e in out[dt].get('vs_ind_auto', {}).items():
        if m in ('ours1pc', 'ours1', 'cublas', 'tritonblas', 'oracle', 'ind_triton'): continue
        e['iv_geomean_minus_ours1pc'] = e['geomean'] - gm(g.ours1pc / g.ind_auto); e['iv_shapes_gt_1.05_vs_ours1pc'] = int(((g[m] / g.ours1pc) > 1.05).sum())
out['all_pass'] = {b: V.all_pass({k: v for k, v in out.items() if k in ('bf16', 'fp8')}, b) for b in V.BASELINES}
# tuning time (first-call seconds) and auto-benchmark fraction
fc = d[d.rep == 0].groupby([k for k in V.KEYS if k in d] + ['method']).first_call_s.first().unstack('method')
out['tuning_time_geomean_s'] = {m: gm(fc[m]) for m in ('ind_auto', 'ind_triton', 'ours1pc', 'ours1e', 'ours5d', 'ours_auto', 'ours_auto_h') if m in fc}
for m in ('ours_auto', 'ours_auto_h'):
    for b in V.BASELINES:
        if m in fc and b in fc: out[f'tuning_time_{m}_over_{b}_geomean'] = gm(fc[m] / fc[b])
    au = d[(d.method == m) & (d.rep == 0)].auto.dropna().map(json.loads)
    if len(au): out[f'benchmark_fraction_{m}'] = dict(all=float(np.mean([x[5] > 1 for x in au])), M_le_32=float(np.mean([x[5] > 1 for x in au if x[0] <= 32])), n=len(au))
# Kendall tau over oracle pool
pf = [f for f in glob.glob(a.glob.replace('.csv', '_oraclepool.csv'))]
if pf:
    pool = pd.concat([pd.read_csv(f) for f in pf]).drop_duplicates(['model', 'gemm', 'dtype', 'M', 'tile']); out['tau'] = {}
    for dt in ('bf16', 'fp8'):
        for lo, hi in ((1, 32), (1, 1), (8, 8), (32, 32)):
            h = pool[(pool.dtype == dt) & (pool.M >= lo) & (pool.M <= hi)]; r = {}
            for p in ('p_cur', 'p_5e', 'p_5f', 'p_5ef'):
                ts = [kendalltau(x[p], x.ms)[0] for _, x in h.groupby(['model', 'gemm', 'M']) if len(x) > 5]; r[p] = float(np.nanmedian(ts)) if ts else None
            r['pool_per_shape_median'] = float(h.groupby(['model', 'gemm', 'M']).size().median()) if len(h) else 0; out['tau'][f'{dt} M in [{lo},{hi}]'] = r
    out['ties_in_pool_within_2pct_median'] = {p: float(np.median([(x[p] <= 1.02 * x[p].min()).sum() for _, x in pool[pool.M <= 32].groupby(['model', 'gemm', 'dtype', 'M'])])) for p in ('p_cur', 'p_5e', 'p_5f', 'p_5ef')}
print(json.dumps(out, indent=1)); print(V.compact({k: v for k, v in out.items() if k in ('bf16', 'fp8')}))
json.dump(out, open(f'{a.out}_summary.json', 'w'), indent=1)
t.to_csv(f'{a.out}_per_shape.csv', index=False)
