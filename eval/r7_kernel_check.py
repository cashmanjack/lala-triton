"""Round 7: kernel equivalence check (R5-K, never repeated on Hopper). For the SAME tile, time our calibration/harness kernel and the kernel Inductor
compiles from its own template (forced to that single config), sustained protocol, and check both against cuBLAS for correctness.
Motivation (REPORT_7 Step 3): on H100 fp8 at M >= 512 our picks ran ~2.2x slower through Inductor than the model predicted, while a harness-launched tile was predicted
correctly; at M <= 128 the two kernels agree. This tells whether the calibration kernel and the deployed kernel differ at large tiles.
python3 eval/r7_kernel_check.py --gpu 0 --out results/<gpu>/r7_kernel_check.csv   (about 10 min; resumable)"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHAPES = [('llama3-8b', 'down', 2048, 4096, 14336), ('llama3-8b', 'o', 512, 4096, 4096), ('qwen2.5-7b', 'gate_up', 2048, 37888, 3584)]
TILES = {'fp8': ['256x128x64_w8_s4', '128x128x128_w4_s3', '128x256x128_w8_s2', '128x256x64_w8_s3', '64x256x128_w4_s3'],
         'bf16': ['128x256x64_w8_s3', '128x128x64_w4_s3', '64x128x64_w4_s2', '256x128x64_w8_s3']}
ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--profile', default='profiles/rtx6000ada.json')
a = ap.parse_args()
import run_eval as R
R.setup_env(a.gpu)
import torch
from lala_triton import inductor as I, model as M3
from lala_triton._measure import Shape, time_cfg, smem_block_limit
from lala_triton._sustained import make_graph, measure
B = R.Bench(a.profile, a.gpu)
done = set()
if os.path.exists(a.out): done = {(r['gemm'], r['M'], r['dtype'], r['tile'], r['kernel']) for r in csv.DictReader(open(a.out))}
cols = ['gpu', 'model', 'gemm', 'dtype', 'M', 'N', 'K', 'tile', 'kernel', 'ms', 'sm_clk', 'max_rel_err', 'inductor_backend', 'ts']
def write(row):
    new = not os.path.exists(a.out)
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new: w.writeheader()
        w.writerow(row)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
gpu_name = torch.cuda.get_device_name(0)
for model, g, M, N, K in SHAPES:
    for dt in ('fp8', 'bf16'):
        sh = Shape(M, N, K, dt, 'ABT'); x, w, _ = sh.sets[0]; ref = B.base(dt)(x, w).float()
        for t in TILES[dt]:
            bm, bn, bk, st, wp = M3.parse_tile(t); cfg = dict(BM=bm, BN=bn, BK=bk, G=8, num_warps=wp, num_stages=st)
            for kern in ('harness', 'inductor'):
                if (g, str(M), dt, t, kern) in done: continue
                err, be = None, ''
                try:
                    if kern == 'harness':
                        from lala_triton.kernels import launch
                        out = torch.empty(M, N, device='cuda', dtype=torch.float16 if dt == 'fp8' else torch.bfloat16); launch(x, w, out, cfg); torch.cuda.synchronize()
                        err = float(((out.float() - ref).abs().max() / ref.abs().max()).item())
                        res, meta = time_cfg(sh, cfg, a.gpu, 0.3, 0.8, 0.3)
                        if res is None: print('infeasible', t, meta, flush=True); continue
                    else:
                        forced = [dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_stages=st, num_warps=wp)]
                        orig = I.select; I.select = lambda *aa, **kk: forced
                        try:
                            fn, ind = B.compiled(dt, 'max-autotune-no-cudagraphs', 'TRITON', 1); B.winners.clear(); y = fn(x, w); torch.cuda.synchronize()
                        finally: I.select = orig; ind.disable()
                        be = json.dumps(B.winners[-1]) if B.winners else 'single-choice'
                        err = float(((y.float() - ref).abs().max() / ref.abs().max()).item())
                        fns = [lambda aa=aa, bb=bb: fn(aa, bb) for aa, bb, _ in sh.sets]
                        gr, L, _ = make_graph(fns); res, _ = measure(gr, L, a.gpu, 0.3, 0.8, 0.3); del gr
                    write(dict(gpu=gpu_name, model=model, gemm=g, dtype=dt, M=M, N=N, K=K, tile=t, kernel=kern, ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'],
                               max_rel_err=err, inductor_backend=be, ts=time.strftime('%F %T')))
                    print(g, M, dt, t, kern, f"{res['ms_per_gemm']:.4f} ms err={err:.2e}", flush=True)
                except Exception as e:
                    print('FAIL', g, M, dt, t, kern, repr(e)[:200], flush=True)
        sh.close(); torch.cuda.empty_cache()
print('kernel check done', flush=True)
