"""R5-V verdicts for EVERY method present in a run, each vs stock max-autotune (ind_auto) AND, if present, vs the Triton-only stock
search (ind_triton, round 7), with a cuBLAS column; at M<=32 also vs the restricted oracle.
python3 eval/analyze_5d.py [tag] [--dir results]   (reads <dir>/<tag>_s*.csv; methods absent from the run are skipped)
(i) geomean ratio <= 1.03; (ii) worst shape <= 1.15; (iii) small-M (M<=32) worst vs oracle <= 1.10.
Output: <dir>/<tag>_summary.json (round 7 layout: {dtype: {vs_ind_auto: {...}, vs_ind_triton: {...}, vs_oracle_M_le_32: {...}}}) and <tag>_per_shape.csv."""
import argparse, glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdicts as V
ap = argparse.ArgumentParser(); ap.add_argument('tag', nargs='?', default='fresh_gemma'); ap.add_argument('--dir', default='results'); a = ap.parse_args()
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{a.dir}/{a.tag}_s*.csv')) if not f.endswith('_oraclepool.csv')])
t = V.table(d)
out = V.verdicts(t)
for dt in out:
    p = d[d.dtype == dt].groupby(['gemm', 'M', 'method']).pick.first().unstack('method')
    if 'ours1' in p and 'ours1pc' in p: out[dt]['n_pick_differs_ours1_vs_ours1pc'] = int((p.ours1.fillna('none') != p.ours1pc.fillna('none')).sum())
out['all_pass'] = {b: V.all_pass({k: v for k, v in out.items() if k != 'all_pass'}, b) for b in V.BASELINES}
print(json.dumps(out, indent=1)); print(V.compact({k: v for k, v in out.items() if k != 'all_pass'}))
json.dump(out, open(f'{a.dir}/{a.tag}_summary.json', 'w'), indent=1)
for m in V.methods_in(t):
    for b in V.BASELINES:
        if m != b and b in t: t[f'r_{m}_vs_{b}'] = t[m] / t[b]
keys = [k for k in V.KEYS if k in d.columns]
picks = d.groupby(keys + ['method']).pick.first().unstack('method').add_prefix('pick_').reset_index()
t.merge(picks, on=keys).to_csv(f'{a.dir}/{a.tag}_per_shape.csv', index=False)
