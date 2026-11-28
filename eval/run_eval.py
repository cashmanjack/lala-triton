"""Evaluation harness.  python eval/run_eval.py --profile profiles/rtx6000ada.json --models llama3-8b,llama3-70b --dtypes bf16,fp8 --out results/ [--gpu 0] [--shard 0/1]
Per (model, gemm, dtype, M): sustained-protocol kernel runtime (DRAM-cold rotating buffers, CUDA-graph replay, NVML clocks) of
  ours1 / ours5 (real Inductor patched with lala_triton, TRITON backend only), ind_auto (stock max-autotune ATEN+TRITON), ind_triton (stock max-autotune,
  TRITON backend only: the same search restricted to the kernel family ours uses; round 7), ind_default (no autotune),
  cublas (torch.mm / _scaled_mm, bf16 reduced-precision reduction off), nvmm (if installed), tritonblas (lala_triton.baselines, if present), oracle (subset).
Rows are appended to results/runtime.csv (resumable; 3 interleaved reps per shape, rep order randomized).  Tuning cost: --tuning-time (fresh-process first calls).
Column `backend` (round 7): which kind of kernel Inductor's autotuner kept, read from its own timing table (AlgorithmSelectorCache.log_results):
  'ATEN' (an extern kernel, i.e. cuBLAS), 'TRITON' (a template; the tile goes to `pick`), or 'none' (Inductor did not autotune this GEMM, e.g. it
  lowered it without the mm template, so the row carries no selection signal). Our methods report the same field from the same hook.
--tma (round 7, opt-in): torch._inductor.config.triton.enable_persistent_tma_matmul=True for every Inductor compile. In torch 2.6 this only affects
  fp8 (_scaled_mm) on SM >= 90, and it REPLACES the normal scaled-mm template; ours then runs its pick on the TMA template (inductor.enable(tma=True))."""
import argparse, csv, json, os, random, sys, time, logging, re, math, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lala_triton.config import ROOT, TRITON_CACHE

M_GRID = [1, 8, 32, 128, 512, 2048, 8192]
METHODS = ['ours1', 'ours1pc', 'ours1e', 'ours1f', 'ours1ef', 'ours_auto', 'ours_auto_h', 'ours5d', 'ours1tb', 'ours1naive', 'ours5', 'ind_auto', 'ind_triton', 'ind_default', 'cublas', 'nvmm', 'tritonblas', 'oracle']
OURS_PICK = ('ours1', 'ours1pc', 'ours1tb', 'ours1naive', 'ours1e', 'ours1f', 'ours1ef', 'ours_auto', 'ours_auto_h', 'ours5d')
IND = ('ind_auto', 'ind_triton')
ROW_COLS = ['model', 'gemm', 'dtype', 'M', 'N', 'K', 'method', 'rep', 'ms', 'sm_clk', 'power', 'temp0', 'energy_J', 'energy_W', 'pred_ms', 'pick', 'auto', 'setup_s',
            'first_call_s', 'backend', 'win', 'ts']
ORACLE_SUBSET_M = (8, 128, 2048)
R6_FLAGS = {'ours1e': dict(e=True, f=False, auto=False), 'ours1f': dict(e=False, f=True, auto=False), 'ours1ef': dict(e=True, f=True, auto=False), 'ours_auto': dict(e=True, f=False, auto=True),
            'ours_auto_h': dict(e=True, f=False, auto=True, strict=True)}     # Amendment 7 part B (5h)
AUTO_EPS = 0.03     # Amendment 5g (pre-registered)
SMALL_M_ONLY = ('ours1e', 'ours1f', 'ours1ef')   # 5e/5f act only at M<=64; at larger M their picks equal ours1pc by construction (verified offline, eval/offline_r6_picks.py)

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True); ap.add_argument('--models', default='llama3-8b'); ap.add_argument('--dtypes', default='bf16,fp8')
    ap.add_argument('--out', default='results'); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--shard', default='0/1')
    ap.add_argument('--methods', default=','.join(METHODS)); ap.add_argument('--ms', default=','.join(map(str, M_GRID)))
    ap.add_argument('--reps', type=int, default=3); ap.add_argument('--window', default='0.5,1.5,1.0')
    ap.add_argument('--gemms', default=''); ap.add_argument('--tag', default='runtime')
    ap.add_argument('--oracle-ms', default=','.join(map(str, ORACLE_SUBSET_M)))
    ap.add_argument('--tp', type=int, default=1); ap.add_argument('--shapes', default=''); ap.add_argument('--first-call'); ap.add_argument('--tuning-time', action='store_true')
    ap.add_argument('--tma', action='store_true', help='round 7, opt-in: Inductor persistent TMA matmul template (torch 2.6: fp8 only, SM >= 90). Use a separate --tag.')
    ap.add_argument('--dry-run', action='store_true', help='print the job list (shapes x methods) and exit; no GPU work')
    return ap.parse_args()

def setup_env(gpu, tag=''):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ.setdefault('TRITON_CACHE_DIR', TRITON_CACHE)
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', f'{ROOT}/.inductor_cache{tag}')

# ------------------------------------------------------------------ launchers
def winner_of(timings):
    """Round 7. From Inductor's autotune timing table {ChoiceCaller: ms}: the kept choice, its backend ('ATEN' = extern kernel, e.g. cuBLAS;
    'TRITON' = template) and tile, plus the best time per backend as Inductor measured it (burst timing, not our sustained protocol)."""
    from torch._inductor.select_algorithm import ExternKernelCaller
    ok = {c: t for c, t in timings.items() if t is not None and t == t and t != float('inf')}
    best = min(ok, key=ok.__getitem__)
    ext = [t for c, t in ok.items() if isinstance(c, ExternKernelCaller)]; tri = [t for c, t in ok.items() if not isinstance(c, ExternKernelCaller)]
    out = dict(n_choices=len(timings), best_aten_ms=min(ext) if ext else None, best_triton_ms=min(tri) if tri else None, win_ms=ok[best])
    if isinstance(best, ExternKernelCaller):
        out.update(backend='ATEN', kernel=best.choice.name); return out
    info = best.info_dict(); bm, bk, bn = eval(info['tile_shape'])
    desc = getattr(best, 'description', '') or ''
    g = re.search(r'GROUP_M=(\d+)', desc)
    out.update(backend='TRITON', BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=int(info['num_warps']), num_stages=int(info['num_stages']),
               template=('tma' if 'TMA_SIZE' in desc or 'NUM_SMS' in desc else 'mm'))
    if g: out['GROUP_M'] = int(g.group(1))
    return out

class Bench:
    _WIN = []          # filled by the wrapped AlgorithmSelectorCache.log_results (one entry per autotuned GEMM)

    def __init__(self, prof_path, gpu, layout='ABT', tma=False):
        import torch
        from lala_triton.profile import load
        self.torch, self.gpu, self.layout = torch, gpu, layout
        self.prof_path = prof_path; self.prof = load(prof_path); self.tma = tma
        self.ONE = torch.tensor(1.0, device='cuda')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.autolog = []; h = logging.Handler(); h.emit = lambda r: self.autolog.append(r.getMessage())
        for n in ('torch._inductor.select_algorithm', 'torch._inductor.select_algorithm.autotuning'): 
            lg = logging.getLogger(n); lg.addHandler(h); lg.setLevel(logging.DEBUG)
        # round 7: record which choice Inductor's autotuner kept (ATen extern kernel vs Triton template) from its own timing table
        from torch._inductor import select_algorithm as SA
        self.winners = []
        if not getattr(SA.AlgorithmSelectorCache.log_results, '_lala_wrapped', False):
            orig = SA.AlgorithmSelectorCache.log_results
            def log_results(name, input_nodes, timings, *a, **kw):
                try: Bench._WIN.append(winner_of(timings))
                except Exception as e: Bench._WIN.append(dict(backend='unknown', err=repr(e)[:100]))
                return orig(name, input_nodes, timings, *a, **kw)
            log_results._lala_wrapped = True
            SA.AlgorithmSelectorCache.log_results = staticmethod(log_results)
        self.winners = Bench._WIN

    def base(self, dtype):
        t, one = self.torch, self.ONE
        if dtype == 'fp8': return lambda a, b: t._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=t.float16)
        return lambda a, b: t.mm(a, b)

    def compiled(self, dtype, mode, backends, enable_k=None):
        import torch
        import torch._inductor.config as ic
        from lala_triton import inductor
        torch._dynamo.reset()
        ic.max_autotune_gemm_backends = backends
        ic.fx_graph_cache = False
        ic.triton.enable_persistent_tma_matmul = bool(self.tma)
        # round 7: no reuse of autotune timings across methods/processes (Inductor's on-disk local autotune cache would let ind_triton reuse
        # ind_auto's Triton timings, making its first-call time meaningless and coupling the two baselines' picks)
        ic.autotune_local_cache = False
        if enable_k: inductor.enable(self.prof, k=enable_k, bf16_layout=self.layout, tma=self.tma)
        try: fn = torch.compile(self.base(dtype), mode=mode)
        finally: pass
        return fn, inductor

    def launchers(self, method, sets, dtype, shape_cfg=None):
        """Returns (fns over buffer sets, info). Compilation / autotuning happens here (first call)."""
        import torch
        from lala_triton import model as M3_
        info = {}
        if method == 'cublas': f = self.base(dtype); return [lambda a=a, b=b: f(a, b) for a, b, c in sets], info
        if method == 'oracle':        # also used for the tritonBLAS-style pick. Round 7b: on SM >= 90 the kernel Inductor compiles (same as calibration)
            from lala_triton.kernels import launch
            from lala_triton import inductor_kernel as IK
            cfg = shape_cfg; info['cfg'] = json.dumps(cfg); info['kernel'] = IK.kind()
            if IK.kind() == 'inductor':
                a0, b0, _ = sets[0]; M_, K_ = a0.shape; N_ = b0.shape[1]
                fn, meta = IK.compile_one(M_, N_, K_, dtype, self.layout, cfg, a0, b0, tma=self.tma); info.update(n_regs=meta['n_regs'], n_spills=meta['n_spills'])
                return [lambda a=a, b=b: fn(a, b) for a, b, c in sets], info
            return [lambda a=a, b=b, c=c: launch(a, b, c, cfg) for a, b, c in sets], info
        if method == 'ours1tb':      # Amendment 5b tie-break selector (flag restored right after compile)
            from lala_triton import select as S
            S.TIEBREAK = True
            fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 1)
        elif method == 'ours1pc':      # Amendment 5d: BM cap + padded-row charge (flag restored right after compile)
            M3_.PAD = True
            fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 1)
        elif method in R6_FLAGS:       # Round 6: 5d cap always on; 5e floor / 5f table / 5g auto-benchmark (flags restored right after compile)
            from lala_triton import select as S
            f = R6_FLAGS[method]; M3_.PAD = True; M3_.DEC5E = f['e']; M3_.DEC5F = f['f']; S.AUTO_EPS = AUTO_EPS if f['auto'] else None; S.AUTO_STRICT = f.get('strict', False)
            fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 5 if f['auto'] else 1)
        elif method == 'ours1naive':   # ablation: naive traffic model (flag restored right after compile)
            M3_.TRAFFIC = 'naive'
            fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 1)
        elif method == 'ours5d':       # Amendment 5c: top-5 distinct tiles (flag restored right after compile)
            from lala_triton import select as S
            S.DISTINCT = True
            fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 5)
        elif method in ('ours1', 'ours5'): fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON', 1 if method == 'ours1' else 5)
        elif method == 'ind_auto': fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'ATEN,TRITON')
        elif method == 'ind_triton': fn, ind = self.compiled(dtype, 'max-autotune-no-cudagraphs', 'TRITON')   # round 7: same search, Triton family only
        elif method == 'ind_default': fn, ind = self.compiled(dtype, 'default', 'ATEN')
        else: raise ValueError(method)
        self.autolog.clear(); self.winners.clear(); ind.STATE['log'].clear(); t0 = time.time()   # round 7: clear our hook log too (a stale entry was reported as the pick when Inductor skipped the template, e.g. bf16 M=1)
        try:
            a, b, _ = sets[0]; fn(a, b); torch.cuda.synchronize()
        finally:
            ind.disable()
            if method == 'ours1tb':
                from lala_triton import select as S; S.TIEBREAK = False
            if method == 'ours1naive': M3_.TRAFFIC = 'm3'
            if method == 'ours1pc': M3_.PAD = False
            if method in R6_FLAGS:
                from lala_triton import select as S
                M3_.PAD = False; M3_.DEC5E = False; M3_.DEC5F = False; S.AUTO_EPS = None; S.AUTO_STRICT = False
            if method == 'ours5d':
                from lala_triton import select as S; S.DISTINCT = False
        info['first_call_s'] = time.time() - t0
        if method in ('ours_auto', 'ours_auto_h'):
            from lala_triton import select as S
            if S.AUTO_STATS: info['auto'] = json.dumps(S.AUTO_STATS[-1]); S.AUTO_STATS.clear()
        info['autotune'] = ' | '.join(self.autolog)[:2000]
        # backend kept by Inductor: from the autotune hook if it ran; 'none' = no autotuning happened (no template / single choice)
        w = self.winners[-1] if self.winners else None
        info['backend'] = w['backend'] if w else ('TRITON' if (method in OURS_PICK and ind.STATE['log']) else 'none')
        if method in IND and w and w['backend'] == 'TRITON': info['pick'] = json.dumps({k: w[k] for k in ('BLOCK_M', 'BLOCK_N', 'BLOCK_K', 'GROUP_M', 'num_warps', 'num_stages') if k in w})
        if w: info['win'] = json.dumps(w)      # for ours with k > 1 this is the benchmarked winner (pick = the model's top-1)
        if method in OURS_PICK and ind.STATE['log']: info['pick'] = json.dumps(ind.STATE['log'][-1][4])
        return [lambda a=a, b=b, fn=fn: fn(a, b) for a, b, c in sets], info

POOL_LOG = {'path': None, 'ctx': None}

def _pool_row(bench, M, N, K, dtype, c, ms):
    """Round 6: one row per timed oracle-pool candidate with its predicted time under each model (5d pad charge on, so the models are comparable)."""
    from lala_triton import model as M3
    out = {}
    old = (M3.PAD, M3.DEC5E, M3.DEC5F)
    try:
        M3.PAD = True
        for nm, (e_, f_) in dict(p_cur=(False, False), p_5e=(True, False), p_5f=(False, True), p_5ef=(True, True)).items():
            M3.DEC5E, M3.DEC5F = e_, f_; out[nm] = M3.predict(M, N, K, c, dtype, bench.prof, bench.layout) * 1e3
    finally: M3.PAD, M3.DEC5E, M3.DEC5F = old
    row = dict(zip(('model', 'gemm', 'dtype', 'M', 'N', 'K'), POOL_LOG['ctx']), tile=f"{c['BM']}x{c['BN']}x{c['BK']}_w{c['num_warps']}_s{c['num_stages']}_G{c['G']}", ms=ms, **out)
    new = not os.path.exists(POOL_LOG['path'])
    with open(POOL_LOG['path'], 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new: w.writeheader()
        w.writerow(row)

def oracle_cfg(bench, sh, M, N, K, dtype, gpu, rng_seed=5):
    """Restricted oracle: model top-20 U 100 random calibrated tiles (G=8), sustained 0.3/0.8/0.3 s, best kept (R5-V)."""
    from lala_triton.select import select_scored, _space
    from lala_triton import model as M3
    from lala_triton._measure import time_cfg
    cands = [c for _, c in select_scored(M, N, K, dtype, bench.layout, bench.prof, k=20)]
    cands += [c for _, c in select_scored(M, N, K, dtype, bench.layout, bench.prof, k=5, tiebreak=True)]
    cands += [c for _, c in select_scored(M, N, K, dtype, bench.layout, bench.prof, k=5, distinct=True)]   # Amendment 5c   # Amendment 5b: tie-break picks always in the oracle pool
    cands += [c for _, c in select_scored(M, N, K, dtype, bench.layout, bench.prof, k=20, padcap=True)]    # Amendment 5d: the capped selector's top-20 are always in the oracle pool
    for e_, f_ in ((True, False), (False, True), (True, True)):    # Round 6: the 5e / 5f / 5e+5f top-20 (5d cap on) are always in the oracle pool
        old = (M3.DEC5E, M3.DEC5F); M3.DEC5E, M3.DEC5F = e_, f_
        try: cands += [c for _, c in select_scored(M, N, K, dtype, bench.layout, bench.prof, k=20, padcap=True)] if M <= 64 else []
        finally: M3.DEC5E, M3.DEC5F = old
    sp = _space(bench.prof, dtype, bench.layout); rnd = random.Random(f'{rng_seed}-{M}-{N}-{K}-{dtype}').sample(sp, min(100, len(sp)))
    cands += [dict(BM=t['BM'], BN=t['BN'], BK=t['BK'], G=8, num_warps=t['num_warps'], num_stages=t['num_stages']) for t in rnd]
    seen, best = set(), (1e9, None)
    for c in cands:
        k = tuple(sorted(c.items()))
        if k in seen: continue
        seen.add(k)
        try: res, _ = time_cfg(sh, c, gpu, 0.3, 0.8, 0.3)
        except Exception: continue
        if res and POOL_LOG['path'] and M <= 128:
            try: _pool_row(bench, M, N, K, dtype, c, res['ms_per_gemm'])
            except Exception as e: print('POOLLOG FAIL', repr(e)[:100], flush=True)
        if res and res['ms_per_gemm'] < best[0]: best = (res['ms_per_gemm'], c)
    return best[1], best[0]

# ------------------------------------------------------------------ main loop
def main():
    a = parse(); a.shard = tuple(map(int, a.shard.split('/'))); win = tuple(map(float, a.window.split(',')))
    setup_env(a.gpu)
    if a.first_call: return first_call(a)
    methods = a.methods.split(',')
    bad = [m for m in methods if m not in METHODS]
    if bad: raise SystemExit(f'unknown method(s) {bad}; known: {METHODS}')
    path = f'{a.out}/{a.tag}.csv'
    if a.dry_run:
        from lala_triton.models import gemm_shapes as _gs
        jobs = [(m, g, N, K, dt, M) for m in a.models.split(',') for g, (N, K) in _gs(m, a.tp).items() for dt in a.dtypes.split(',') for M in map(int, a.ms.split(','))][a.shard[0]::a.shard[1]]
        om = set(map(int, a.oracle_ms.split(',')))
        print(f'dry run: {len(jobs)} shapes in this shard; methods {methods}; oracle at M in {sorted(om)} ({sum(j[5] in om for j in jobs)} shapes); out {path}; tma={a.tma}'); return
    import torch, numpy as np
    from lala_triton.models import gemm_shapes
    from lala_triton._sustained import make_graph, measure
    from lala_triton._measure import Shape
    from lala_triton import model as M3
    os.makedirs(a.out, exist_ok=True); path = f'{a.out}/{a.tag}.csv'
    done = set()
    if os.path.exists(path): done = {(r['model'], r['gemm'], r['dtype'], r['M'], r['method'], r['rep']) for r in csv.DictReader(open(path))}
    if os.path.exists(path):      # append-only CSVs: refuse to append rows whose columns differ from the file's header (round 7 added columns)
        hdr = next(csv.reader(open(path)), [])
        if hdr and hdr != ROW_COLS: raise SystemExit(f'{path} has a different header (older harness?). Use a new --tag.')
    B = Bench(a.profile, a.gpu, tma=a.tma); ms = list(map(int, a.ms.split(','))); oracle_ms = set(map(int, a.oracle_ms.split(',')))
    avail = set(methods)
    if 'nvmm' in avail:
        try: import nMatmulHeuristics_probe  # noqa  (placeholder: nvMatmulHeuristics wrapper not available in this environment)
        except Exception: avail.discard('nvmm')
    if 'tritonblas' in avail:
        try: from lala_triton.baselines import tritonblas as TB
        except Exception: avail.discard('tritonblas')
    jobs = [(m, g, N, K, dt, M) for m in a.models.split(',') for g, (N, K) in gemm_shapes(m, a.tp).items() for dt in a.dtypes.split(',') for M in ms]
    if a.shapes: keep = {(x.split(':')[0], int(x.split(':')[1])) for x in a.shapes.split(',')}; jobs = [j for j in jobs if (j[1], j[5]) in keep]
    if a.gemms: jobs = [j for j in jobs if j[1] in a.gemms.split(',')]
    jobs = jobs[a.shard[0]::a.shard[1]]
    for (model, g, N, K, dt, M) in jobs:
        todo = [(me, r) for me in methods if me in avail and (me != 'oracle' or M in oracle_ms) and not (me in SMALL_M_ONLY and M > 64) for r in range(a.reps)
                if (model, g, dt, str(M), me, str(r)) not in done]
        if not todo: continue
        t0 = time.time(); sh = Shape(M, N, K, dt, B.layout); fns, infos, graphs = {}, {}, {}
        for me in sorted({me for me, _ in todo}):
            cfg = None
            if me == 'oracle': POOL_LOG.update(path=f'{a.out}/{a.tag}_oraclepool.csv', ctx=(model, g, dt, M, N, K)); cfg, o_ms = oracle_cfg(B, sh, M, N, K, dt, a.gpu); infos[me] = dict(oracle_screen_ms=o_ms)
            if me == 'tritonblas': cfg = TB.select(M, N, K, dt, B.layout, B.prof)
            try:
                ts = time.time()
                fns[me], inf = B.launchers('oracle' if me == 'tritonblas' else me, sh.sets, dt, cfg); infos[me] = dict(infos.get(me, {}), **inf, setup_s=time.time() - ts)
                if me == 'tritonblas': infos[me]['cfg'] = json.dumps(cfg)
                # capture NOW: dynamo's cache is keyed on the (shared) lambda code object, so a later torch._dynamo.reset()/compile for
                # another method would silently swap which kernel this callable runs. A captured CUDA graph is immune.
                graphs[me] = make_graph(fns[me])[:2]
            except Exception as e:
                print('LAUNCHER FAIL', model, g, dt, M, me, repr(e)[:200], flush=True)
        order = [(me, r) for me, r in todo if me in graphs]
        for r in sorted({r for _, r in order}):
            batch = [me for me, rr in order if rr == r]; random.Random(f'{model}{g}{dt}{M}{r}').shuffle(batch)
            for me in batch:
                try:
                    gr, L = graphs[me]; res, _ = measure(gr, L, a.gpu, *win)
                except Exception as e:
                    print('MEASURE FAIL', me, repr(e)[:200], flush=True); continue
                pred = ''
                if me in OURS_PICK + ('oracle', 'tritonblas') or (me in IND and infos[me].get('backend') == 'TRITON'):
                    try:
                        c = json.loads(infos[me].get('pick') or infos[me].get('cfg'))
                        c = dict(BM=c.get('BM', c.get('BLOCK_M')), BN=c.get('BN', c.get('BLOCK_N')), BK=c.get('BK', c.get('BLOCK_K')), G=c.get('G', c.get('GROUP_M', 8)),
                                 num_warps=c['num_warps'], num_stages=c['num_stages'])
                        pred = M3.predict(M, N, K, c, dt, B.prof, B.layout) * 1e3
                    except Exception: pred = ''
                row = dict(model=model, gemm=g, dtype=dt, M=M, N=N, K=K, method=me, rep=r, ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'], power=res['power_mean'],
                           temp0=res['temp0'], energy_J=res['energy_J_per_gemm'], energy_W=res['energy_power_W'], pred_ms=pred, pick=infos[me].get('pick') or infos[me].get('cfg') or '', auto=infos[me].get('auto', ''), setup_s=infos[me].get('setup_s', ''),
                           first_call_s=infos[me].get('first_call_s', ''), backend=infos[me].get('backend', ''), win=infos[me].get('win', ''), ts=time.strftime('%F %T'))
                assert list(row) == ROW_COLS
                new = not os.path.exists(path)
                with open(path, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(row)); 
                    if new: w.writeheader()
                    w.writerow(row)
        print(f'{model} {g} {dt} M={M} done in {time.time()-t0:.0f}s', flush=True)
        del fns, graphs; sh.close(); torch.cuda.empty_cache()

# ------------------------------------------------------------------ tuning cost (fresh process, fresh caches)
def first_call(a):
    import torch
    from lala_triton.models import gemm_shapes
    from lala_triton.kernels import make_inputs
    me, model, g, dt, M = a.first_call.split(':'); M = int(M); N, K = gemm_shapes(model)[g]
    B = Bench(a.profile, a.gpu); a_, b_, _ = make_inputs(M, N, K, dt, 'ABT')
    sel_s = 0.0
    if me.startswith('ours'):
        from lala_triton.select import select; t0 = time.time(); select(M, N, K, dt, 'ABT', B.prof, k=1 if me == 'ours1' else 5); sel_s = time.time() - t0
    from lala_triton._nvml import handle, energy_mJ
    hh = handle(0); time.sleep(1.0); i0, it0 = energy_mJ(hh), time.time(); time.sleep(2.0); idle_W = (energy_mJ(hh) - i0) / 1e3 / (time.time() - it0)
    e0 = energy_mJ(hh)
    t0 = time.time(); fns, info = B.launchers(me, [(a_, b_, None)], dt); total = time.time() - t0
    e_J = (energy_mJ(hh) - e0) / 1e3
    bench_s = sum(float(x) for x in re.findall(r'benchmarking takes ([\d.]+) seconds', ' '.join(B.autolog))) if B.autolog else 0.0
    print('@@' + json.dumps(dict(method=me, model=model, gemm=g, dtype=dt, M=M, select_s=sel_s, first_call_s=total, bench_s=bench_s, compile_s=total - bench_s, energy_J=e_J, idle_W=idle_W, energy_excess_J=e_J - idle_W * total)))

if __name__ == '__main__': main()
