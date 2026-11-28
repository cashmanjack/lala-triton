"""Verdict on eval/r7_kernel_check.py output: gates the H100 fp8 reruns (RUN_DONGYOON.md).
python3 eval/r7_kernel_check_verdict.py results/H100/r7_kernel_check.csv
PASS needs (1) correctness only: every Inductor kernel (normal and TMA) within the pre-registered tolerance of cuBLAS (fp8 5e-2, bf16 1e-2, relative to max |ref|).
Amendment 7c: (2) is INFORMATION, not a gate: for each fp8 shape, the fastest non-spilling Inductor tile vs the fastest tile, spilling or not (spilling tiles
are feasible on SM >= 90, so this says how much the old no-spill rule would have cost). Also informational: harness/Inductor time ratio per dtype,
TMA/normal, and best fp8 / best bf16 per shape."""
import sys, numpy as np, pandas as pd
if len(sys.argv) != 2: sys.exit(__doc__)
d = pd.read_csv(sys.argv[1]); d = d[d.ms > 0]
ok, why = True, []
tol = {'fp8': 5e-2, 'bf16': 1e-2}
ind = d[d.kernel.str.startswith('inductor')]
bad = ind[ind.max_rel_err > ind['dtype'].map(tol)]
if len(bad): ok = False; why.append(f'(1) FAIL: {len(bad)} Inductor kernels exceed the error tolerance: ' + ', '.join(f'{r.gemm} M={r.M} {r.dtype} {r.tile} {r.kernel} err={r.max_rel_err:.2e}' for r in bad.itertuples()))
else: why.append(f'(1) pass: all {len(ind)} Inductor kernels within tolerance')
for (g, M), h in ind[(ind.dtype == 'fp8') & (ind.kernel == 'inductor')].groupby(['gemm', 'M']):
    best = h.ms.min(); feas = h[h.n_spills == 0]
    r = feas.ms.min() / best if len(feas) else np.inf
    t_all = h.loc[h.ms.idxmin(), 'tile']; t_f = feas.loc[feas.ms.idxmin(), 'tile'] if len(feas) else '-'
    line = f'(2, info) {g} M={M}: best non-spilling {t_f} / best any {t_all} = {r:.3f}'
    if r > 1.10: line += '  (the fastest fp8 tiles spill; admitted on SM >= 90 by Amendment 7c)'
    why.append(line)
print('\n'.join(why))
print('--- informational')
for dt, h in d.groupby('dtype'):
    w = h.pivot_table(index=['gemm', 'M', 'tile'], columns='kernel', values='ms')
    if {'harness', 'inductor'} <= set(w.columns): print(f'{dt}: harness / inductor time, median {np.nanmedian(w.harness / w.inductor):.3f}, range {np.nanmin(w.harness / w.inductor):.3f}-{np.nanmax(w.harness / w.inductor):.3f}')
    if 'inductor+tma' in w.columns: print(f'{dt}: TMA / normal Inductor time, median {np.nanmedian(w["inductor+tma"] / w.inductor):.3f}; TMA template actually used: {h[h.kernel == "inductor+tma"].template_is_tma.astype(str).value_counts().to_dict()}')
    sp = h[h.kernel == 'inductor']; print(f'{dt}: Inductor kernels spilling: {(sp.n_spills > 0).sum()} of {len(sp)}')
b = d[d.kernel == 'inductor'].groupby(['gemm', 'M', 'dtype']).ms.min().unstack('dtype')
if {'fp8', 'bf16'} <= set(b.columns): print('best fp8 / best bf16 (Inductor):', {f'{g} M={m}': round(v, 3) for (g, m), v in (b.fp8 / b.bf16).items()})
print('VERDICT:', 'PASS: run the fp8 reruns' if ok else 'FAIL: do not run the fp8 reruns; send the CSV back')
sys.exit(0 if ok else 1)
