"""Round 7 Step 3 (DIAGNOSTIC, seen data): is the kernel Inductor compiles as fast as our calibration/harness kernel for the SAME tile?
For every M <= 128 shape where the Model pick (ours1) also appears in the oracle pool (timed with our harness kernel, same sustained protocol), ratio
= Inductor-compiled ours1 time / harness time of that tile (any G in the pool; min over G). python3 eval/r7_kernel_equiv.py <tag> <glob of run csvs> ..."""
import glob, json, sys, numpy as np, pandas as pd
out = {}
for tag, pat in zip(sys.argv[1::2], sys.argv[2::2]):
    files = sorted(glob.glob(pat)); d = pd.concat([pd.read_csv(f) for f in files]); pool = pd.concat([pd.read_csv(f.replace('.csv', '_oraclepool.csv')) for f in files])
    pool['t'] = pool.tile.str.rsplit('_', n=1).str[0]
    K = ['model', 'gemm', 'dtype', 'M']; rows = []
    for meth in ('ours1', 'ours1pc'):
        x = d[d.method == meth].groupby(K).agg(ms=('ms', 'median'), pick=('pick', 'first')).reset_index()
        for _, r in x.iterrows():
            if not isinstance(r.pick, str): continue
            c = json.loads(r.pick); t = f"{c['BLOCK_M']}x{c['BLOCK_N']}x{c['BLOCK_K']}_w{c['num_warps']}_s{c['num_stages']}"
            h = pool[(pool.model == r.model) & (pool.gemm == r.gemm) & (pool.dtype == r['dtype']) & (pool.M == r.M) & (pool.t == t)]
            if len(h) and not (r['dtype'] == 'bf16' and r.M == 1):     # bf16 M=1: Inductor does not use the template (no GEMM kernel to compare)
                rows.append(dict(model=r.model, gemm=r.gemm, method=meth, dtype=r['dtype'], M=r.M, inductor_over_harness=r.ms / h.ms.min()))
    R = pd.DataFrame(rows).drop_duplicates(['model', 'gemm', 'dtype', 'M', 'method']); print(tag, len(files), "files", len(R), "matched rows", file=sys.stderr)
    if not len(R): continue
    out[tag] = {f'{dt} M={M}': dict(n=len(g), median=round(float(g.inductor_over_harness.median()), 3), min=round(float(g.inductor_over_harness.min()), 3), max=round(float(g.inductor_over_harness.max()), 3))
                for (dt, M), g in R.groupby(['dtype', 'M'])}
print(json.dumps(out, indent=1)); json.dump(out, open('results/r7/kernel_equiv.json', 'w'), indent=1)
