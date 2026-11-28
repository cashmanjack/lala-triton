"""Round 7 Step 10: compile budget. OFFLINE AND PREDICTED (except the compile-cost constants, which are measured first-call times, and the 'check' rows).
python3 eval/r7_compile_budget.py   -> results/r7/compile_budget.json, results/r7/compile_budget_sets.csv
For Llama 3 8B and Qwen 2.5 7B (4 GEMMs x M in {1,8,32,128,512,2048,8192} = 28 shapes per dtype), per GPU profile:
1. Distinct compiled kernels per method. Two counting conventions: 'static' = Inductor today (sizes are baked into each kernel, so every shape compiles
   all its candidates: sum of candidates); 'reuse' = a kernel compiled once per (dtype, config) and reused across shapes (dynamic M/N/K, e.g. a precompiled table).
2. Rule: at most k distinct configs per (model, dtype), k in {2,4,6,8}, chosen greedily to minimise the predicted total time sum_shapes min_{c in set} t_pred(c, shape)
   (Model+cap ranking, i.e. 5d on). Reported: predicted runtime cost vs unrestricted Model+cap (sum ratio, per-shape geomean and worst), and compile time saved under 'reuse'.
3. Check: where measured data covers both the restricted choice and the unrestricted top-1 for a shape (oracle pools at M <= 128 on L40S/H100, harness kernel), the measured ratio.
Compile cost per config: from tuning_time CSVs, (top-5 - top-1)/4 = incremental candidate cost (parallel precompile), and the top-1 fixed cost as an upper bound."""
import json, os, sys, itertools, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lala_triton import model as M3, select as S
from lala_triton.profile import load
from lala_triton.models import gemm_shapes
D = os.path.expanduser('~/dongyoon_r6')
GPUS = {'Ada': ('profiles/rtx6000ada.json', 'results/tuning_time.csv', None),
        'L40S': ('profiles/l40s_r7.json', f'{D}/lala-triton_L40S/results/L40S/tuning_time_r6.csv', f'{D}/lala-triton_L40S/results/L40S/r6_*l40s_oraclepool.csv'),
        'H100': ('profiles/h100_r7.json', f'{D}/lala-triton_H100/results/H100/tuning_time.csv', f'{D}/lala-triton_H100/results/H100/r6_*_oraclepool.csv')}
MS = (1, 8, 32, 128, 512, 2048, 8192); KS = (2, 4, 6, 8)
def tk(c): return f"{c['BM']}x{c['BN']}x{c['BK']}_w{c['num_warps']}_s{c['num_stages']}"
gm = lambda x: float(np.exp(np.mean(np.log(x))))

out, sets_rows = {}, []
for gpu, (pp, ttp, poolglob) in GPUS.items():
    prof = load(pp); tt = pd.read_csv(ttp); med = tt.groupby(['dtype', 'method']).compile_s.median()
    o = {'compile_cost_s': {}}
    for dt in ('bf16', 'fp8'):
        one = med.get((dt, 'ours1')); five = med.get((dt, 'ours5'), med.get((dt, 'ours5d')))
        o['compile_cost_s'][dt] = dict(top1_compile_s=float(one), top5_compile_s=float(five), incremental_per_candidate_s=float((five - one) / 4), stock_compile_s=float(med.get((dt, 'ind_auto'))))
    pool = pd.concat([pd.read_csv(f) for f in glob.glob(poolglob)]) if poolglob else None
    if pool is not None: pool['t'] = pool.tile.str.rsplit('_', n=1).str[0]; pmin = pool.groupby(['model', 'gemm', 'dtype', 'M', 't']).ms.min()
    for model in ('llama3-8b', 'qwen2.5-7b'):
        for dt in ('bf16', 'fp8'):
            S._space_cache.clear(); sp = S._space(prof, dt, 'ABT'); M3.PAD = True
            shapes = [(g, N, K, M) for g, (N, K) in gemm_shapes(model).items() for M in MS]
            T = np.full((len(shapes), len(sp)), np.inf)      # predicted time, G=8, BM cap applied
            for i, (g, N, K, M) in enumerate(shapes):
                cap = M3.bm_cap(M)
                for j, t in enumerate(sp):
                    if t['BM'] <= cap: T[i, j] = M3.predict(M, N, K, dict(t, G=8), dt, prof, 'ABT', occ=t['occ'])
            M3.PAD = False
            best = T.min(axis=1); top1 = T.argmin(axis=1)
            cand = {m: [] for m in ('Model+cap', 'Hybrid', 'Hybrid strict')}
            M3.PAD, M3.DEC5E = True, True
            for (g, N, K, M) in shapes:
                r = S.select_scored(M, N, K, dt, 'ABT', prof, k=None)
                cand['Model+cap'].append([tk(r[0][1])]); cand['Hybrid'].append([tk(c) for _, c in S.auto_pick(r, 0.03)[1]]); cand['Hybrid strict'].append([tk(c) for _, c in S.auto_pick_h(r, 0.03, M, N, prof)[1]])
            M3.PAD, M3.DEC5E = False, False
            e = {'kernels': {m: dict(static=int(sum(len(c) for c in v)), reuse=len({x for c in v for x in c})) for m, v in cand.items()}}
            e['kernels']['Model top5 (k=5 distinct)'] = dict(static=5 * len(shapes), reuse=None)
            # greedy k-config restriction (sum of predicted time); feasible-for-all guaranteed by adding BM=16 tiles only where needed (cap): min over set of inf -> skip
            chosen, res = [], {}
            for step in range(1, max(KS) + 1):
                cur = T[:, chosen].min(axis=1) if chosen else np.full(len(shapes), np.inf)
                tot = [np.minimum(cur, T[:, j]).sum() if j not in chosen else np.inf for j in range(len(sp))]
                # first config must be finite everywhere is impossible (BM cap); use a large finite penalty for inf so the sum is defined
                tot = [np.where(np.isinf(np.minimum(cur, T[:, j])), 1.0, np.minimum(cur, T[:, j])).sum() if j not in chosen else np.inf for j in range(len(sp))]
                chosen.append(int(np.argmin(tot)))
                if step in KS:
                    t_k = T[:, chosen].min(axis=1); ok = np.isfinite(t_k); r_ = t_k[ok] / best[ok]
                    pick_k = [tk(sp[chosen[int(np.argmin(T[i, chosen]))]]) if ok[i] else None for i in range(len(shapes))]
                    ent = dict(configs=[tk(sp[j]) for j in chosen], shapes_covered=int(ok.sum()), n_shapes=len(shapes), pred_total_ratio=float(t_k[ok].sum() / best[ok].sum()),
                               pred_geomean_ratio=gm(r_), pred_worst_ratio=float(r_.max()), worst_shape=str(shapes[int(np.argmax(np.where(ok, t_k / best, 0)))][::3]))
                    cc = o['compile_cost_s'][dt]; ks = max(0, e['kernels']['Model+cap']['reuse'] - step)     # k above what Model+cap uses: the restriction does not bind
                    ent['compile_s_saved_vs_Model+cap_reuse'] = dict(kernels_saved=ks, low_s=ks * cc['incremental_per_candidate_s'], high_s=ks * cc['top1_compile_s'])
                    if pool is not None:
                        chk = []
                        for i, (g, N, K, M) in enumerate(shapes):
                            key = (model, g, dt, M)
                            a_, b_ = tk(sp[top1[i]]), pick_k[i]
                            if b_ and (key + (a_,)) in pmin.index and (key + (b_,)) in pmin.index: chk.append(pmin[key + (b_,)] / pmin[key + (a_,)])
                        ent['measured_check'] = dict(n=len(chk), geomean=gm(chk) if chk else None, worst=float(max(chk)) if chk else None, note='pool (harness) times at M<=128 only')
                    res[f'k={step}'] = ent
                    for i, (g, N, K, M) in enumerate(shapes): sets_rows.append(dict(gpu=gpu, model=model, dtype=dt, k=step, gemm=g, M=M, top1=tk(sp[top1[i]]), restricted=pick_k[i], pred_ratio=float(t_k[i] / best[i]) if ok[i] else None))
            e['k_restriction'] = res
            o[f'{model} {dt}'] = e
    out[gpu] = o
pd.DataFrame(sets_rows).to_csv('results/r7/compile_budget_sets.csv', index=False)
json.dump(out, open('results/r7/compile_budget.json', 'w'), indent=1)
for gpu, o in out.items():
    print(f'== {gpu} compile cost', {dt: {k: round(v, 2) for k, v in c.items()} for dt, c in o['compile_cost_s'].items()})
    for key, e in o.items():
        if key == 'compile_cost_s': continue
        print(' ', key, 'kernels', e['kernels'])
        for k, r in e['k_restriction'].items():
            print(f"    {k}: covered {r['shapes_covered']}/{r['n_shapes']} pred total x{r['pred_total_ratio']:.3f} geomean x{r['pred_geomean_ratio']:.3f} worst x{r['pred_worst_ratio']:.2f} {r['worst_shape']}"
                  f" | saved {r['compile_s_saved_vs_Model+cap_reuse']['kernels_saved']} kernels = {r['compile_s_saved_vs_Model+cap_reuse']['low_s']:.1f}-{r['compile_s_saved_vs_Model+cap_reuse']['high_s']:.1f} s"
                  + (f" | measured {r['measured_check']}" if 'measured_check' in r else ''))
