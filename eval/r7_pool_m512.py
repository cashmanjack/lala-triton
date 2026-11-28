"""Round 7 Step 5.1: time the FULL feasible calibrated pool (every profile tile, G=8, our harness kernel) for fp8 at M=512 on
qkv (target) and o, down (controls) of Llama 3 8B and Qwen 2.5 7B; sustained protocol with a short window (0.3/0.8/0.3 s, 1 rep, like the oracle screen).
Each row also logs the predicted time and its breakdown (comp / dram / l2, eff, occ, tiles, active fraction) under the profile, so the breakdown of the
model's pick can be compared with the measured best. Resumable, append-only.
python3 eval/r7_pool_m512.py --gpu 0 --shard 0/2 --out results/r7/pool_m512_ada_s0.csv   (about 15 min per shape on the RTX 6000 Ada)"""
import argparse, csv, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--shard', default='0/1'); ap.add_argument('--out', required=True)
ap.add_argument('--profile', default='profiles/rtx6000ada.json'); ap.add_argument('--M', type=int, default=512); ap.add_argument('--dtype', default='fp8')
a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
from lala_triton.config import TRITON_CACHE
os.environ.setdefault('TRITON_CACHE_DIR', TRITON_CACHE)
from lala_triton import model as M3
from lala_triton.profile import load
from lala_triton.select import _space
from lala_triton.models import gemm_shapes
from lala_triton._measure import Shape, time_cfg
prof = load(a.profile)
jobs = [(m, g) + gemm_shapes(m)[g] for m in ('llama3-8b', 'qwen2.5-7b') for g in ('qkv', 'o', 'down')][si::sn]
done = set()
if os.path.exists(a.out): done = {(r['model'], r['gemm'], r['tile']) for r in csv.DictReader(open(a.out))}
cols = ['model', 'gemm', 'dtype', 'M', 'N', 'K', 'tile', 'ms', 'sm_clk', 'power', 'pred_ms', 'comp_ms', 'dram_ms', 'l2_ms', 'eff', 'occ', 'tiles', 'active_frac', 'ts']
for model, g, N, K in jobs:
    sh = Shape(a.M, N, K, a.dtype, 'ABT'); t0 = time.time(); sp = _space(prof, a.dtype, 'ABT')
    for i, t in enumerate(sp):
        cfg = dict(BM=t['BM'], BN=t['BN'], BK=t['BK'], G=8, num_warps=t['num_warps'], num_stages=t['num_stages'])
        tk = M3.tile_key(t['BM'], t['BN'], t['BK'], t['num_stages'], t['num_warps'])
        if (model, g, tk) in done: continue
        try: res, meta = time_cfg(sh, cfg, 0, 0.3, 0.8, 0.3)
        except Exception as e: print('FAIL', tk, repr(e)[:120], flush=True); continue
        if res is None: continue
        M3.PAD = True; p, d = M3.predict(a.M, N, K, cfg, a.dtype, prof, 'ABT', occ=t['occ'], detail=True); M3.PAD = False
        P = math.ceil(a.M / t['BM']) * math.ceil(N / t['BN'])
        row = dict(model=model, gemm=g, dtype=a.dtype, M=a.M, N=N, K=K, tile=tk, ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'], power=res['power_mean'], pred_ms=p * 1e3,
                   comp_ms=d['t_comp'] * 1e3, dram_ms=d['t_dram'] * 1e3, l2_ms=d['t_l2'] * 1e3, eff=d['eff'], occ=d['occ'], tiles=P, active_frac=min(1, P / prof['n_sm']), ts=time.strftime('%F %T'))
        new = not os.path.exists(a.out)
        with open(a.out, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new: w.writeheader()
            w.writerow(row)
        if i % 50 == 0: print(model, g, f'{i}/{len(sp)} {time.time()-t0:.0f}s', flush=True)
    sh.close(); print(model, g, 'pool done', flush=True)
print('pool m512 done', flush=True)
