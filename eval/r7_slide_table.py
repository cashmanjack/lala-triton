"""Round 7 Step 9: one consolidated table for the slides. python3 eval/r7_slide_table.py -> results/r7/slide_table.md, slide_table.json
Rows: GPU x dtype. Columns: runtime geomean / worst vs Inductor autotune (ind_auto) and vs Inductor autotune (Triton) (ind_triton, where measured),
for Model, Model+cap, Model top5, Hybrid; plus first-call tuning time vs stock (geomean of per-shape ratios, rep 0 of the same run). All MEASURED.
Data status is printed per row (held-out = shapes never used before that run; seen = used during development)."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verdicts import DISPLAY
D = os.path.expanduser('~/dongyoon_r6')
SETS = [('RTX 6000 Ada', 'results/r6/r6_fresh_s?.csv', 'HELD-OUT (Mistral NeMo 12B + Phi-3 medium, round 6; rules registered before the run)'),
        ('L40S', f'{D}/lala-triton_L40S/results/L40S/r6_*l40s.csv', 'SEEN shapes, new GPU (Llama 3 8B, Qwen 2.5 7B, Llama 3 70B TP=8; Dongyoon round 6)'),
        ('H100 PCIe', f'{D}/lala-triton_H100/results/H100/r6_*b.csv', 'SEEN shapes, new GPU, DIAGNOSED in round 7 (Llama 3 8B, Qwen 2.5 7B; Dongyoon round 6)')]
METH = ['ours1', 'ours1pc', 'ours5d', 'ours_auto']
gm = lambda x: float(np.exp(np.log(pd.Series(x).dropna()).mean()))
out, L = {}, []
L.append('| GPU | dtype | data | ' + ' | '.join(f'{DISPLAY[m]} vs Inductor autotune (geomean / worst)' for m in METH) + ' | vs Inductor autotune (Triton) | tuning time vs stock: ' + ', '.join(DISPLAY[m] for m in METH) + ' |')
L.append('|' + '---|' * (3 + len(METH) + 2))
for gpu, pat, status in SETS:
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pat)) if not f.endswith('_oraclepool.csv')])
    K = ['model', 'gemm', 'dtype', 'M']
    t = d.groupby(K + ['method']).ms.median().unstack('method').reset_index()
    fc = d[d.rep == 0].groupby(K + ['method']).first_call_s.first().unstack('method').reset_index()
    for dt in ('bf16', 'fp8'):
        g = t[t.dtype == dt]; f = fc[fc.dtype == dt]; e = dict(status=status, n_shapes=len(g))
        cells, tcells = [], []
        for m in METH:
            r = (g[m] / g.ind_auto).dropna(); e[m] = dict(geomean=gm(r), worst=float(r.max()), n=len(r))
            cells.append(f"{e[m]['geomean']:.3f} / {e[m]['worst']:.2f}")
            tr = (f[m] / f.ind_auto).dropna(); e[m]['tuning_vs_stock'] = gm(tr); tcells.append(f"{e[m]['tuning_vs_stock']:.3f}")
        e['ind_triton'] = 'pending (not in round-6 runs)' if 'ind_triton' not in g else None
        out[f'{gpu} {dt}'] = e
        L.append(f'| {gpu} | {dt} | {status.split(" (")[0]} | ' + ' | '.join(cells) + ' | pending | ' + ', '.join(tcells) + ' |')
open('results/r7/slide_table.md', 'w').write('\n'.join(L) + '\n\nData: ' + '; '.join(f'{g}: {s}' for g, _, s in SETS) + '\n')
json.dump(out, open('results/r7/slide_table.json', 'w'), indent=1); print('\n'.join(L))
