"""Round 7 kernel equivalence check (R5-K, never repeated on Hopper before round 7). For the SAME tile, time
  harness   = our transcription of the template (lala_triton.kernels._mm),
  inductor  = Inductor's own mm / scaled_mm template compiled for exactly that config (lala_triton.inductor_kernel),
  inductor+tma (with --tma, fp8 only) = Inductor's persistent TMA scaled-mm template for that config (torch 2.6: SM >= 90 only; elsewhere the
            normal template runs and the row says template_is_tma=False),
under the sustained protocol, and check each against cuBLAS. Spilling kernels ARE timed (calibration admits them on SM >= 90 only, Amendment 7c);
regs, spills and SMEM are reported for every kernel.
python3 eval/r7_kernel_check.py --gpu 0 --out results/<gpu>/r7_kernel_check.csv [--tma]   (about 10 min, 20 with --tma; resumable)"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHAPES = [('llama3-8b', 'down', 2048, 4096, 14336), ('llama3-8b', 'o', 512, 4096, 4096), ('qwen2.5-7b', 'gate_up', 2048, 37888, 3584)]
TILES = {'fp8': ['256x128x64_w8_s4', '128x128x128_w4_s3', '128x256x128_w8_s2', '128x256x64_w8_s3', '64x256x128_w4_s3', '128x64x128_w4_s3', '64x64x128_w4_s2'],
         'bf16': ['128x256x64_w8_s3', '128x128x64_w4_s3', '64x128x64_w4_s2', '256x128x64_w8_s3']}
ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--profile', default='profiles/rtx6000ada.json')
ap.add_argument('--tma', action='store_true', help='also time the persistent TMA fp8 template (inductor+tma rows)')
a = ap.parse_args()
import run_eval as R
R.setup_env(a.gpu)
import torch
from lala_triton import model as M3, inductor_kernel as IK
from lala_triton.kernels import launch
from lala_triton._measure import Shape, skip_reason, spills_allowed
from lala_triton._sustained import make_graph, measure
B = R.Bench(a.profile, a.gpu)
done = set()
if os.path.exists(a.out): done = {(r['gemm'], r['M'], r['dtype'], r['tile'], r['kernel']) for r in csv.DictReader(open(a.out))}
cols = ['gpu', 'model', 'gemm', 'dtype', 'M', 'N', 'K', 'tile', 'kernel', 'ms', 'sm_clk', 'max_rel_err', 'n_regs', 'n_spills', 'shared', 'calib_feasible', 'calib_skip_reason',
        'template', 'template_is_tma', 'ts']
def write(row):
    new = not os.path.exists(a.out)
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new: w.writeheader()
        w.writerow(row)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
gpu_name = torch.cuda.get_device_name(0)
kinds = ['harness', 'inductor'] + (['inductor+tma'] if a.tma else [])
for model, g, M, N, K in SHAPES:
    for dt in ('fp8', 'bf16'):
        sh = Shape(M, N, K, dt, 'ABT'); x, w, _ = sh.sets[0]; ref = B.base(dt)(x, w).float()
        for t in TILES[dt]:
            bm, bn, bk, st, wp = M3.parse_tile(t); cfg = dict(BM=bm, BN=bn, BK=bk, G=8, num_warps=wp, num_stages=st)
            for kern in kinds:
                if kern == 'inductor+tma' and dt != 'fp8': continue
                if (g, str(M), dt, t, kern) in done: continue
                try:
                    if kern == 'harness':
                        out = torch.empty(M, N, device='cuda', dtype=torch.float16 if dt == 'fp8' else torch.bfloat16)
                        k = launch(x, w, out, cfg); torch.cuda.synchronize(); y = out
                        meta = dict(n_regs=k.n_regs, n_spills=k.n_spills, shared=k.metadata.shared, template='harness _mm', template_is_tma=False)
                        fns = [lambda aa=aa, bb=bb, cc=cc: launch(aa, bb, cc, cfg) for aa, bb, cc in sh.sets]
                    else:
                        fn, meta = IK.compile_one(M, N, K, dt, 'ABT', cfg, x, w, tma=(kern == 'inductor+tma'))
                        y = fn(x, w); torch.cuda.synchronize()
                        fns = [lambda aa=aa, bb=bb: fn(aa, bb) for aa, bb, _ in sh.sets]
                    err = float(((y.float() - ref).abs().max() / ref.abs().max()).item())
                    why = skip_reason(meta, allow_spills=spills_allowed())      # calibration's rule on this GPU (Amendment 7c: spills feasible on SM >= 90)
                    gr, L, _ = make_graph(fns); res, _ = measure(gr, L, a.gpu, 0.3, 0.8, 0.3); del gr      # timed even if it spills
                    write(dict(gpu=gpu_name, model=model, gemm=g, dtype=dt, M=M, N=N, K=K, tile=t, kernel=kern, ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'], max_rel_err=err,
                               n_regs=meta['n_regs'], n_spills=meta['n_spills'], shared=meta['shared'], calib_feasible=int(not why), calib_skip_reason=why,
                               template=meta.get('template'), template_is_tma=meta.get('template_is_tma'), ts=time.strftime('%F %T')))
                    print(g, M, dt, t, kern, f"{res['ms_per_gemm']:.4f} ms regs={meta['n_regs']} spills={meta['n_spills']} err={err:.2e} tma={meta.get('template_is_tma')}", flush=True)
                except Exception as e:
                    print('FAIL', g, M, dt, t, kern, repr(e)[:300], flush=True)
        sh.close(); torch.cuda.empty_cache()
print('kernel check done', flush=True)
