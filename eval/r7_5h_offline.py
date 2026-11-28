"""Round 7 Step 4 (OFFLINE): rule 5h (Hybrid strict, ours_auto_h) vs 5g (Hybrid, ours_auto) on existing shape sets, per GPU.
python3 eval/r7_5h_offline.py   -> results/r7/5h_offline.json, results/r7/5h_offline_per_shape.csv
- trigger fraction (benchmark = more than one candidate) and candidate counts;
- estimated first-call time = a + b * n_candidates, (a, b) fitted per GPU by least squares on that GPU's measured first-call times of
  Model+cap (1 candidate), Hybrid (n from its `auto` column) and Model top5 (5 candidates), rep 0. Registered criterion 2 compares 5h/5g on Ada and L40S;
- runtime where measurable: at M <= 128 the oracle pool (harness kernel, same protocol) holds most candidates; we report the best pool time among each rule's
  candidates that are in the pool, relative to the pool best (Inductor would pick the best of the candidates it benchmarks; pool timing is a proxy).
Labels: Ada and L40S Llama/Qwen/70B data are SEEN; H100 is DIAGNOSTIC, SEEN. Nothing here is fitted to choose 5h (registered before this ran)."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lala_triton import model as M3, select as S
from lala_triton.profile import load
from lala_triton.models import gemm_shapes

D = os.path.expanduser('~/dongyoon_r6')
GPUS = {   # profile, run CSV globs (with oracle pools), shape sets for the trigger fraction
    'Ada': ('profiles/rtx6000ada.json', ['results/r6/r6_fresh_s?.csv'], [('llama3-8b', 1), ('qwen2.5-7b', 1), ('gemma2-9b', 1), ('llama3-70b', 8), ('mistral-nemo-12b', 1), ('phi3-medium', 1)]),
    'L40S': ('profiles/l40s_r7.json', [f'{D}/lala-triton_L40S/results/L40S/r6_*l40s.csv'], [('llama3-8b', 1), ('qwen2.5-7b', 1), ('llama3-70b', 8), ('gemma2-9b', 1), ('mistral-nemo-12b', 1), ('phi3-medium', 1)]),
    'H100': ('profiles/h100_r7.json', [f'{D}/lala-triton_H100/results/H100/r6_*b.csv'], [('llama3-8b', 1), ('qwen2.5-7b', 1)]),
}
MS = (1, 8, 32, 128, 512, 2048, 8192)
def tk(c): return f"{c['BM']}x{c['BN']}x{c['BK']}_w{c['num_warps']}_s{c['num_stages']}"

def cands(prof, M, N, K, dt):
    S._space_cache.clear(); M3.PAD, M3.DEC5E = True, True
    try:
        r = S.select_scored(M, N, K, dt, 'ABT', prof, k=None)
        return [tk(c) for _, c in S.auto_pick(r, 0.03)[1]], [tk(c) for _, c in S.auto_pick_h(r, 0.03, M, N, prof)[1]]
    finally: M3.PAD, M3.DEC5E = False, False

out, per = {}, []
for gpu, (pp, globs, sets) in GPUS.items():
    prof = load(pp); files = sorted(f for g in globs for f in glob.glob(g) if not f.endswith('_oraclepool.csv'))
    d = pd.concat([pd.read_csv(f) for f in files])
    pf = [f.replace('.csv', '_oraclepool.csv') for f in files if os.path.exists(f.replace('.csv', '_oraclepool.csv'))]
    pool = pd.concat([pd.read_csv(f) for f in pf]) if pf else pd.DataFrame(columns=['model', 'gemm', 'dtype', 'M', 'tile', 'ms'])
    pool['t'] = pool.tile.str.rsplit('_', n=1).str[0]
    # cost model a + b*n from this GPU's measured first calls
    f = d[d.rep == 0].copy(); n = []
    for _, r in f.iterrows():
        if r.method == 'ours1pc': n.append(1)
        elif r.method == 'ours5d': n.append(5)
        elif r.method == 'ours_auto' and isinstance(r.auto, str): n.append(json.loads(r.auto)[5])
        else: n.append(np.nan)
    f['n'] = n; f = f[f.n.notna() & f.first_call_s.notna()]
    b, a = np.polyfit(f.n, f.first_call_s, 1); stock = f[f.method == 'ours1pc'].shape[0]
    st = d[(d.rep == 0) & (d.method == 'ind_auto')].groupby(['model', 'gemm', 'dtype', 'M']).first_call_s.first()
    o = dict(profile=pp, H=prof.get('clock', {}).get('H'), cost_fit=dict(a_s=a, b_s_per_candidate=b, n_rows=len(f)), stock_first_call_geomean_s={dt: float(np.exp(np.log(st.xs(dt, level='dtype')).mean())) for dt in ('bf16', 'fp8')})
    rows = []
    for model, tp in sets:
        for g, (N, K) in gemm_shapes(model, tp).items():
            for dt in ('bf16', 'fp8'):
                for M in MS:
                    c5g, c5h = cands(prof, M, N, K, dt)
                    e = dict(gpu=gpu, model=model, gemm=g, dtype=dt, M=M, n5g=len(c5g), n5h=len(c5h), c5g='|'.join(c5g), c5h='|'.join(c5h))
                    h = pool[(pool.model == model) & (pool.gemm == g) & (pool.dtype == dt) & (pool.M == M)]
                    if len(h):
                        best = h.ms.min(); tmin = h.groupby('t').ms.min()
                        for lab, cc in (('5g', c5g), ('5h', c5h), ('top1', c5g[:1])):
                            inp = [tmin[x] for x in cc if x in tmin.index]
                            e[f'pool_{lab}'] = min(inp) / best if inp else np.nan; e[f'pool_cov_{lab}'] = len(inp) / len(cc)
                    rows.append(e)
    R = pd.DataFrame(rows); per.append(R)
    for dt in ('bf16', 'fp8'):
        x = R[R.dtype == dt]; est = lambda col: float(np.exp(np.log(a + b * x[col]).mean()))
        o[dt] = dict(n_shapes=len(x), trigger_5g=float((x.n5g > 1).mean()), trigger_5h=float((x.n5h > 1).mean()),
                     trigger_5g_M_ge_128=float((x[x.M >= 128].n5g > 1).mean()), trigger_5h_M_ge_128=float((x[x.M >= 128].n5h > 1).mean()),
                     mean_cands_5g=float(x.n5g.mean()), mean_cands_5h=float(x.n5h.mean()), est_first_call_5g_s=est('n5g'), est_first_call_5h_s=est('n5h'),
                     est_ratio_5h_over_5g=est('n5h') / est('n5g'), criterion2_PASS=bool(est('n5h') / est('n5g') <= 1.5) if gpu in ('Ada', 'L40S') else None,
                     est_5h_over_stock=est('n5h') / o['stock_first_call_geomean_s'][dt])
        if 'pool_5h' in x:
            y = x[x.pool_5h.notna()]
            o[dt]['pool'] = dict(n=len(y), regret_geomean_top1=float(np.exp(np.log(y.pool_top1).mean())), regret_geomean_5g=float(np.exp(np.log(y.pool_5g).mean())),
                                 regret_geomean_5h=float(np.exp(np.log(y.pool_5h).mean())), regret_max_5g=float(y.pool_5g.max()), regret_max_5h=float(y.pool_5h.max()),
                                 coverage_5h=float(y.pool_cov_5h.mean()))
    out[gpu] = o
pd.concat(per).to_csv('results/r7/5h_offline_per_shape.csv', index=False)
json.dump(out, open('results/r7/5h_offline.json', 'w'), indent=1); print(json.dumps(out, indent=1))
