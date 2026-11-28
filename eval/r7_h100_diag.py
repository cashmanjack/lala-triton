"""Round 7 Step 3: offline diagnosis of Dongyoon's round-6 H100 runs (Llama 3 8B, Qwen 2.5 7B). DIAGNOSTIC, SEEN DATA: nothing here is fitted or used to choose a rule.
python3 eval/r7_h100_diag.py <dongyoon H100 dir> [<gpu tag> <profile old> <profile new>]   -> results/r7/<tag>_diag.json, <tag>_ranking.csv, <tag>_breakdown.csv
Also runs on the L40S folder (same file layout, different file names; pass the glob prefix via env DIAG_GLOB)."""
import glob, json, math, os, sys
import numpy as np, pandas as pd
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lala_triton import model as M3, select as S
from lala_triton.profile import load

droot = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'h100'
old = load(sys.argv[3] if len(sys.argv) > 3 else os.path.join(droot, 'profiles', 'h100.json'))
new = load(sys.argv[4] if len(sys.argv) > 4 else 'profiles/h100_r7.json')
pat = os.environ.get('DIAG_GLOB', os.path.join(droot, 'results', 'H100', 'r6_*b.csv'))
files = sorted(glob.glob(pat))
d = pd.concat([pd.read_csv(f) for f in files]); pool = pd.concat([pd.read_csv(f.replace('.csv', '_oraclepool.csv')) for f in files])
pool = pool.drop_duplicates(['model', 'gemm', 'dtype', 'M', 'tile'])
K = ['model', 'gemm', 'dtype', 'M']
t = d.groupby(K + ['method']).ms.median().unstack('method')
nk = d.groupby(K)[['N', 'K']].first(); t = t.join(nk)
pk = d.groupby(K + ['method']).pick.first().unstack('method')
TRI = [m for m in ('ours1', 'ours1pc', 'ours5d', 'ours_auto', 'tritonblas', 'oracle') if m in t]
out = {'label': 'DIAGNOSTIC, SEEN DATA (Dongyoon round 6)', 'files': files}

# ---- point 1: ind_auto vs cuBLAS, and the kernel-family gap
big = t[t.index.get_level_values('M') >= 512]
r = big.ind_auto / big.cublas
out['p1_ind_auto_over_cublas_M_ge_512'] = dict(n=len(r), within_1pct=int((abs(r - 1) <= 0.01).sum()), within_3pct=int((abs(r - 1) <= 0.03).sum()), min=float(r.min()), max=float(r.max()))
t['best_triton'] = t[TRI].min(axis=1)        # proxy for what Triton can do here: best of every Triton kernel measured (not ind_triton)
fam = {}
for dt in ('bf16', 'fp8'):
    for lo, hi in ((1, 32), (128, 128), (512, 8192)):
        x = t.xs(dt, level='dtype'); x = x[(x.index.get_level_values('M') >= lo) & (x.index.get_level_values('M') <= hi)]
        g = lambda s: float(np.exp(np.log(s.dropna()).mean()))
        fam[f'{dt} M {lo}-{hi}'] = dict(best_triton_over_cublas=g(x.best_triton / x.cublas), best_triton_over_ind_auto=g(x.best_triton / x.ind_auto),
                                       oracle_over_ind_auto=g(x.oracle / x.ind_auto) if x.oracle.notna().any() else None, n=len(x))
out['p1_family_gap_geomean'] = fam

# ---- point 4: bf16 M=1 identical across Inductor methods
ind = [m for m in ('ind_auto', 'ours1', 'ours1pc', 'ours5d', 'ours_auto') if m in t]
m1 = t.xs(1, level='M').xs('bf16', level='dtype')[ind]
out['p4_bf16_M1_max_over_min_across_inductor_methods'] = {f'{a}/{b}': float(v) for (a, b), v in (m1.max(axis=1) / m1.min(axis=1)).items()}
m1f = t.xs(1, level='M').xs('fp8', level='dtype')[ind]
out['p4_fp8_M1_max_over_min_(control)'] = float((m1f.max(axis=1) / m1f.min(axis=1)).median())

# ---- point 2 + Step 3.2/3.3: ranking quality on the oracle pool (M <= 128), old vs rebuilt profile; re-ranking
def cfg(tile):
    a, w, s, g = tile.split('_'); bm, bn, bk = map(int, a.split('x'))
    return dict(BM=bm, BN=bn, BK=bk, num_warps=int(w[1:]), num_stages=int(s[1:]), G=int(g[1:]))
def tkey(c): return f"{c['BM']}x{c['BN']}x{c['BK']}_w{c['num_warps']}_s{c['num_stages']}"
def pick(prof, M, N, K_, dt, padcap):
    S._space_cache.clear(); return S.select_scored(M, N, K_, dt, 'ABT', prof, k=1, padcap=padcap)[0][1]
rows = []
for (mo, ge, dt, M), h in pool.groupby(K):
    M = int(M)
    N, K_ = int(h.N.iloc[0]), int(h.K.iloc[0]); best = h.ms.min()
    M3.PAD = True
    po = np.array([M3.predict(M, N, K_, cfg(x), dt, old, 'ABT') for x in h.tile]); pn = np.array([M3.predict(M, N, K_, cfg(x), dt, new, 'ABT') for x in h.tile])
    M3.PAD = False
    e = dict(model=mo, gemm=ge, dtype=dt, M=M, N=N, K=K_, pool_n=len(h), pool_best_ms=best, tau_old=kendalltau(po, h.ms)[0], tau_new=kendalltau(pn, h.ms)[0])
    meas = {}
    for x, ms in zip(h.tile, h.ms): c = cfg(x); meas.setdefault(tkey(c), []).append(ms)
    for lab, prof in (('old', old), ('new', new)):
        for sel, pc in (('ours1', False), ('ours1pc', True)):
            c = pick(prof, M, N, K_, dt, pc); k = tkey(c); ms = min(meas[k]) if k in meas else np.nan
            e[f'{sel}_{lab}_pick'] = k; e[f'{sel}_{lab}_in_pool'] = k in meas
            e[f'{sel}_{lab}_regret'] = ms / best if k in meas else np.nan
            e[f'{sel}_{lab}_rank'] = int((h.ms < ms).sum()) + 1 if k in meas else np.nan     # 1 = best in pool (pool timing; G may differ)
    e['ours1_measured_over_pool_best'] = t.loc[(mo, ge, dt, M), 'ours1'] / best if (mo, ge, dt, M) in t.index else np.nan
    rows.append(e)
R = pd.DataFrame(rows); R.to_csv(f'results/r7/{tag}_ranking.csv', index=False)
gm = lambda s: float(np.exp(np.log(s.dropna()).mean())) if s.notna().any() else None
rk = {}
for (dt, M), g in R.groupby(['dtype', 'M']):
    rk[f'{dt} M={M}'] = dict(n=len(g), tau_old_median=float(g.tau_old.median()), tau_new_median=float(g.tau_new.median()),
        ours1_old_rank_median=float(g.ours1_old_rank.median()), ours1_old_regret_geomean=gm(g.ours1_old_regret), ours1_old_regret_max=float(g.ours1_old_regret.max()),
        ours1pc_old_regret_geomean=gm(g.ours1pc_old_regret), ours1pc_new_regret_geomean=gm(g.ours1pc_new_regret), ours1pc_new_regret_max=float(g.ours1pc_new_regret.max()),
        ours1_new_regret_geomean=gm(g.ours1_new_regret), picks_changed_ours1=int((g.ours1_old_pick != g.ours1_new_pick).sum()),
        picks_changed_ours1pc=int((g.ours1pc_old_pick != g.ours1pc_new_pick).sum()), new_pick_not_in_pool=int((~g.ours1pc_new_in_pool).sum()))
out['ranking_by_dtype_M'] = rk

# ---- point 2: picks and ratios on the two failure classes; did ours_auto benchmark?
fc = {}
for dt, Ms in (('bf16', (128,)), ('fp8', (512, 2048, 8192))):
    for M in Ms:
        x = t.xs(dt, level='dtype').xs(M, level='M')
        au = d[(d.method == 'ours_auto') & (d.dtype == dt) & (d.M == M) & (d.rep == 0)].set_index(['model', 'gemm']).auto.map(lambda s: json.loads(s)[5] if isinstance(s, str) else None)
        for (mo, ge), r_ in x.iterrows():
            fc[f'{dt} M={M} {mo} {ge}'] = dict(ours1=r_.ours1 / r_.ind_auto, ours5d=r_.ours5d / r_.ind_auto, ours_auto=r_.ours_auto / r_.ind_auto, oracle=(r_.oracle / r_.ind_auto) if not np.isnan(r_.oracle) else None,
                                               tritonblas=r_.tritonblas / r_.ind_auto, best_triton=r_.best_triton / r_.ind_auto, ours1_pick=pk.loc[(mo, ge, dt, M), 'ours1'], ours_auto_n_candidates=au.get((mo, ge)))
out['failure_classes'] = fc

# ---- Step 3.4: predicted breakdown (rebuilt profile) of our pick vs the best measured config with a known tile
bd = []
for (mo, ge, dt, M), r_ in t.iterrows():
    if not ((dt == 'bf16' and M == 128) or (dt == 'fp8' and M >= 512)): continue
    N, K_, M = int(r_.N), int(r_.K), int(M)
    cands = {}
    for m in ('ours1', 'ours1pc', 'tritonblas', 'oracle'):
        p = pk.loc[(mo, ge, dt, M), m] if m in pk else None
        if isinstance(p, str) and not np.isnan(r_[m]):
            c = json.loads(p); cands[m] = (dict(BM=c.get('BM', c.get('BLOCK_M')), BN=c.get('BN', c.get('BLOCK_N')), BK=c.get('BK', c.get('BLOCK_K')), G=c.get('G', c.get('GROUP_M', 8)),
                                               num_warps=c['num_warps'], num_stages=c['num_stages']), r_[m])
    if M <= 128:      # pool best (any tile) is the best known config at M=128
        h = pool[(pool.model == mo) & (pool.gemm == ge) & (pool.dtype == dt) & (pool.M == M)]
        if len(h): b = h.loc[h.ms.idxmin()]; cands['pool_best'] = (cfg(b.tile), b.ms)
    for lab, prof in (('old', old), ('new', new)):
        for m, (c, ms) in cands.items():
            M3.PAD = m != 'ours1'
            tt, dd = M3.predict(M, N, K_, c, dt, prof, 'ABT', detail=True); M3.PAD = False
            P = math.ceil(M / c['BM']) * math.ceil(N / c['BN'])
            bd.append(dict(model=mo, gemm=ge, dtype=dt, M=M, profile=lab, config=m, tile=tkey(c), meas_ms=ms, pred_ms=tt * 1e3, pred_over_meas=tt * 1e3 / ms,
                           comp=dd['t_comp'] * 1e3, dram=dd['t_dram'] * 1e3, l2=dd['t_l2'] * 1e3, eff=dd['eff'], occ=dd['occ'], tiles=P, waves=P / (prof['n_sm'] * dd['occ']),
                           active_frac=min(1, P / prof['n_sm']), bound=max(('comp', dd['t_comp']), ('dram', dd['t_dram']), ('l2', dd['t_l2']), key=lambda z: z[1])[0]))
B = pd.DataFrame(bd); B.to_csv(f'results/r7/{tag}_breakdown.csv', index=False)
json.dump(out, open(f'results/r7/{tag}_diag.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ('failure_classes', 'p4_bf16_M1_max_over_min_across_inductor_methods')}, indent=1, default=float))
