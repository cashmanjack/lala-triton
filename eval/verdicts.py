"""Round 7: R5-V verdicts for every method against EACH baseline present (ind_auto = stock max-autotune ATEN+TRITON; ind_triton = the same
search restricted to Triton), plus a cuBLAS column. Shared by analyze_5d.py and analyze_r6.py.
(i) geomean ratio <= 1.03; (ii) worst shape <= 1.15; (iii) every M <= 32 shape within 1.10 of the restricted oracle (baseline-independent).
Shapes where Inductor did not autotune at all (backend == 'none', e.g. bf16 M=1, which max-autotune lowers as a reduction, not a GEMM template)
carry no selection signal: every Inductor-based method runs the same kernel there. They are counted and verdicts are also given without them."""
import json
import numpy as np, pandas as pd

BASELINES = ('ind_auto', 'ind_triton')
# Display names for reports and slides (Amendment 7 part B). CSV method keys stay unchanged so old runs still resume.
DISPLAY = {'ours1': 'Model', 'ours1pc': 'Model+cap', 'ours5d': 'Model top5', 'ours_auto': 'Hybrid', 'ours_auto_h': 'Hybrid strict',
           'ind_auto': 'Inductor autotune', 'ind_triton': 'Inductor autotune (Triton)', 'cublas': 'cuBLAS', 'tritonblas': 'tritonBLAS-style',
           'oracle': 'Oracle (restricted)', 'ours1e': 'Model+cap+5e', 'ours1f': 'Model+cap+table', 'ours1ef': 'Model+cap+5e+table', 'ours1tb': 'Model+tiebreak',
           'ours5': 'Model top5 (retired)'}
def name(m): return DISPLAY.get(m, m)
ORDER = ('ind_auto', 'ind_triton', 'cublas', 'ours1', 'ours1pc', 'ours1e', 'ours1f', 'ours1ef', 'ours1tb', 'ours5d', 'ours_auto', 'ours_auto_h', 'tritonblas', 'oracle')
KEYS = ['model', 'gemm', 'dtype', 'M']

def gm(x):
    x = pd.Series(x).dropna(); return float(np.exp(np.log(x).mean())) if len(x) else None

def table(d):
    """Per-shape median ms per method (wide), plus the ind_auto backend if the run recorded it ('' for older runs)."""
    keys = [k for k in KEYS if k in d.columns]
    t = d.groupby(keys + ['method']).ms.median().unstack('method').reset_index()
    if 'backend' in d.columns:
        b = d[d.method == 'ind_auto'].groupby(keys).backend.first().rename('ind_auto_backend').reset_index()
        t = t.merge(b, on=keys, how='left')
    else:   # older runs: infer. In max-autotune mode coordinate_descent_tuning is on, and torch 2.6's aten.mm decomposition then rewrites any CUDA
            # mm with M == 1 as multiply+sum (torch/_inductor/decomposition.py, mm()), so bf16 M=1 never reaches a GEMM template. fp8 (_scaled_mm) is unaffected.
        t['ind_auto_backend'] = np.where((t.dtype == 'bf16') & (t.M == 1), 'none', '')
    return t

def methods_in(t):
    return [m for m in ORDER if m in t.columns] + [m for m in t.columns if m not in ORDER + tuple(KEYS) + ('ind_auto_backend',)]

def one(g, m, base):
    r = (g[m] / g[base]).dropna()
    if not len(r): return None
    loc = ['model', 'gemm', 'M'] if 'model' in g else ['gemm', 'M']
    e = dict(n=int(len(r)), geomean=gm(r), worst=float(r.max()), worst_shape=str(g.loc[r.idxmax(), loc].tolist()))
    e.update(PASS_i=bool(e['geomean'] <= 1.03), PASS_ii=bool(e['worst'] <= 1.15)); return e

def verdicts(t):
    """{dtype: {baseline: {method: {...}}, 'oracle': {method: {...}}, 'n_no_template': k, 'baseline_aten_wins': ...}}"""
    out = {}
    ms = methods_in(t)
    for dt, g in t.groupby('dtype'):
        o = {}; sel = g[g.ind_auto_backend.fillna('') != 'none']
        o['n_shapes'] = int(len(g)); o['n_no_template'] = int(len(g) - len(sel))
        for base in BASELINES:
            if base not in g or g[base].notna().sum() == 0: continue
            o[f'vs_{base}'] = {m: e for m in ms if m != base for e in [one(g, m, base)] if e}
            if o['n_no_template']: o[f'vs_{base}_selection_shapes_only'] = {m: e for m in ms if m != base for e in [one(sel, m, base)] if e}
        if 'oracle' in g:
            sm = g[(g.M <= 32) & g.oracle.notna()]; o['vs_oracle_M_le_32'] = {}
            for m in ms:
                if m in ('oracle',) or m not in sm: continue
                ro = (sm[m] / sm.oracle).dropna()
                if len(ro): o['vs_oracle_M_le_32'][m] = dict(n=int(len(ro)), worst=float(ro.max()), geomean=gm(ro), frac_le_1p10=float((ro <= 1.10).mean()), PASS_iii=bool(ro.max() <= 1.10))
        if 'ind_auto_backend' in g and (g.ind_auto_backend.fillna('') != '').any():
            o['ind_auto_backend_counts'] = {str(k): int(v) for k, v in g.ind_auto_backend.value_counts().items()}
        out[dt] = o
    return out

def all_pass(v, base):
    """method -> True iff (i), (ii) vs `base` and (iii) hold for every dtype."""
    res = {}
    for dt, o in v.items():
        for m, e in o.get(f'vs_{base}', {}).items():
            ok = e['PASS_i'] and e['PASS_ii'] and o.get('vs_oracle_M_le_32', {}).get(m, {}).get('PASS_iii', True)
            res[m] = res.get(m, True) and ok
    return res

def compact(v):
    """One line per (dtype, method): geomean / worst vs each baseline, cuBLAS vs each baseline, small-M vs oracle."""
    L = []
    for dt, o in v.items():
        L.append(f'## {dt}: {o["n_shapes"]} shapes, {o["n_no_template"]} with no Inductor autotuning (no selection signal)'
                 + (f'; ind_auto kept {o["ind_auto_backend_counts"]}' if 'ind_auto_backend_counts' in o else ''))
        bases = [b for b in BASELINES if f'vs_{b}' in o]
        L.append('| method | ' + ' | '.join(f'vs {name(b)}: geomean / worst' for b in bases) + ' | M<=32 worst vs oracle |')
        L.append('|---|' + '---|' * (len(bases) + 1))
        ms = sorted({m for b in bases for m in o[f'vs_{b}']}, key=lambda m: ORDER.index(m) if m in ORDER else 99)
        for m in ms:
            cells = [(lambda e: f"{e['geomean']:.3f} / {e['worst']:.2f}" if e else '-')(o[f'vs_{b}'].get(m)) for b in bases]
            orc = o.get('vs_oracle_M_le_32', {}).get(m); L.append(f'| {name(m)} | ' + ' | '.join(cells) + (f" | {orc['worst']:.2f} |" if orc else ' | - |'))
    return '\n'.join(L)
