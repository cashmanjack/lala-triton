"""Round 7 Step 2.2 (offline, no GPU): how much does each profile fix ALONE change the picks on a GPU?
python3 eval/r7_profile_fix_picks.py <gpu: h100|l40s> <dongyoon dir for that GPU>   -> results/r7/profile_fix_picks_<gpu>.csv + printed summary
Variants (each built from the same raw calibration files with calibrate.build): 'delivered' = the profile as delivered (Ada peak, Ada SM limits, delivered L2);
'peak' = correct peak only; 'occ' = per-arch SM limits only; 'l2' = L2 from the timing knee only; 'all' = all three (== profiles/<gpu>_r7.json).
Shapes: Llama 3 8B and Qwen 2.5 7B, M in {1,8,32,128,512,2048,8192}, bf16 (ABT) and fp8. Selectors: Model (ours1), Model+cap (ours1pc), Hybrid (5g set), Hybrid strict (5h set)."""
import argparse, os, sys, json, itertools
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lala_triton import calibrate as C, model as M3, select as S
from lala_triton.profile import Profile, load, ADA_LIMITS, ADA_DEFAULT_PEAK
from lala_triton.models import gemm_shapes

MS = (1, 8, 32, 128, 512, 2048, 8192)
def tk(c): return f"{c['BM']}x{c['BN']}x{c['BK']}_w{c['num_warps']}_s{c['num_stages']}"

def variants(gpu, runs):
    delivered = load(os.path.join(os.path.dirname(runs.rstrip('/')), 'profiles', f'{gpu}.json'))
    base = dict(shard=(0, 1), runs_dir=runs, quick=False, l2_eff_source=None, out='/dev/null')
    l2_old = delivered['l2_eff'] / 2**20
    def build(peak, limits, l2knee):
        a = argparse.Namespace(**base, peak_bf16=None if peak else ADA_DEFAULT_PEAK['bf16'], peak_fp8=None if peak else ADA_DEFAULT_PEAK['fp8'],
                               l2_eff_from_knee=l2knee, l2_eff_mib=None if l2knee else l2_old)
        orig = C.resolve_limits
        if not limits: C.resolve_limits = lambda micro: (None, ADA_LIMITS, 'forced Ada (variant)')
        try:
            save = C.save; C.save = lambda *x, **k: None
            return Profile(C.build(a, gpu))
        finally: C.resolve_limits = orig; C.save = save
    return dict(delivered=delivered, rebuilt_as_delivered=build(False, False, False), peak=build(True, False, False), occ=build(False, True, False),
                l2=build(False, False, True), all=build(True, True, True))

def picks(prof, M, N, K, dt):
    S._space_cache.clear()
    out = dict(ours1=tk(S.select_scored(M, N, K, dt, 'ABT', prof, k=1)[0][1]))
    out['ours1pc'] = tk(S.select_scored(M, N, K, dt, 'ABT', prof, k=1, padcap=True)[0][1])
    old = M3.DEC5E; M3.DEC5E = True
    try:
        r = S.select_scored(M, N, K, dt, 'ABT', prof, k=None, padcap=True)
        out['ours_auto'] = '|'.join(tk(c) for _, c in S.auto_pick(r, 0.03)[1])
        out['ours_auto_h'] = '|'.join(tk(c) for _, c in S.auto_pick_h(r, 0.03, M, N, prof)[1])
    finally: M3.DEC5E = old
    return out

if __name__ == '__main__':
    gpu, droot = sys.argv[1], sys.argv[2]
    V = variants(gpu, os.path.join(droot, 'runs'))
    rows = []
    for model in ('llama3-8b', 'qwen2.5-7b'):
        for g, (N, K) in gemm_shapes(model).items():
            for dt, M in itertools.product(('bf16', 'fp8'), MS):
                for v, p in V.items():
                    rows.append(dict(model=model, gemm=g, dtype=dt, M=M, N=N, K=K, variant=v, **picks(p, M, N, K, dt)))
    d = pd.DataFrame(rows); os.makedirs('results/r7', exist_ok=True); d.to_csv(f'results/r7/profile_fix_picks_{gpu}.csv', index=False)
    w = d.set_index(['model', 'gemm', 'dtype', 'M', 'variant']).unstack('variant')
    print(f'{gpu}: shapes per dtype = {len(w)//2}. Count of shapes whose pick differs from the delivered profile:')
    for sel in ('ours1', 'ours1pc', 'ours_auto', 'ours_auto_h'):
        x = w[sel]
        print(f'  {sel:12s}', {v: {dt: int((x[v] != x['delivered']).xs(dt, level='dtype').sum()) for dt in ('bf16', 'fp8')} for v in ('rebuilt_as_delivered', 'peak', 'occ', 'l2', 'all')})
