"""Calibrate a GPU profile.  python -m lala_triton.calibrate --out profiles/<gpu>.json [--gpu 0] [--shard 0/1] [--skip-eff]
Stages (all resumable, raw rows in runs/calib_<name>_*.csv): micro (HBM_BW, L2_BW, timing-based L2-knee sanity check) ->
eff (sustained eff of every feasible tile on 8192^3, per family) -> lat (Little's-law constant on small-M calibration shapes) -> build.
Run with --shard i/n on n GPUs in parallel, then once more with --build-only. L2_eff is a documented constant (see --l2-eff-mib)
unless counters allow the ncu double-read (not implemented here; use the timing knee as a sanity check).
Round 7 (Amendment 7): the peak is resolved as --peak-bf16/--peak-fp8 > profile.KNOWN_GPUS (by GPU name) > Ada default (flagged in peak_source).
--build-only recomputes eff from the raw `ms` column with that peak, and occupancy from raw shared/n_regs with the GPU's SM limits, so a profile can be
rebuilt correctly from old raw files (--runs-dir, --calib-name). L2_eff: --l2-eff-mib X, or --l2-eff-from-knee (min of the seq/strided timing knee in
the micro JSON); for a GPU other than the RTX 6000 Ada one of them is required. l2_eff_source always says which."""
import argparse, csv, json, math, os, random, sys, time
import numpy as np
from .config import ROOT, RUNS, TRITON_CACHE
from . import model as M3
from .profile import Profile, save, known, limits_for, ADA_DEFAULT_PEAK, ADA_LIMITS

CAL_EFF = (8192, 8192, 8192)
LAT_SHAPES = [(m, n, k) for m in (1, 4, 16, 32) for (n, k) in ((8192, 8192), (16384, 4096))]
FAMS = [('bf16', 'AB'), ('bf16', 'ABT'), ('fp8', 'ABT')]
LAT_FAMS = [('bf16', 'ABT'), ('fp8', 'ABT')]

def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)

def append(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new: w.writeheader()
        w.writerow(row)

EFF_COLS = ['dtype', 'layout', 'tile', 'ok', 'n_regs', 'n_spills', 'shared', 'ms', 'sm_clk', 'power', 'eff', 'occ']
def rows(path):
    """Robust reader: a shard whose first row was an infeasible tile has a short header; reuse the full column list for those files."""
    if not os.path.exists(path): return []
    rr = list(csv.reader(open(path))); hdr, body = rr[0], rr[1:]
    if '_eff_' in path and 'eff' not in hdr: hdr = EFF_COLS
    return [dict(zip(hdr, r)) for r in body]

STD_META = ('n_regs', 'n_spills', 'shared')     # the only meta columns written to eff/lat CSVs (unchanged since round 5, so old files resume)
SKIP_COLS = ['stage', 'dtype', 'layout', 'M', 'N', 'K', 'tile', 'kernel', 'reason', 'n_regs', 'n_spills', 'shared', 'ts']
def log_skip(name, args, stage, dtype, layout, M, N, K, tk, meta):
    """Round 7b: every tile that was not timed, with the reason, in runs/calib_<name>_skipped_<i>of<n>.csv."""
    path = f'{RUNS}/calib_{name}_skipped_{args.shard[0]}of{args.shard[1]}.csv'
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SKIP_COLS)
        if new: w.writeheader()
        w.writerow(dict(stage=stage, dtype=dtype, layout=layout, M=M, N=N, K=K, tile=tk, kernel=meta.get('kernel', ''), reason=meta.get('reason', ''),
                        n_regs=meta.get('n_regs'), n_spills=meta.get('n_spills'), shared=meta.get('shared'), ts=time.strftime('%F %T')))
    log('skip', stage, dtype, layout, M, N, K, tk, meta.get('reason', ''))

def record_kernel(name, args):
    """Which kernel this shard times (inductor_kernel.kind): written once per shard, read by build."""
    from . import inductor_kernel as IK
    k = IK.kind(); open(f'{RUNS}/calib_{name}_kernel_{args.shard[0]}of{args.shard[1]}.txt', 'w').write(k + '\n'); log('timing kernel:', k); return k

# ---------------------------------------------------------------- micro
def stage_micro(args, name):
    import torch, triton
    from triton.testing import do_bench
    from . import _l2probe as P
    path = f'{RUNS}/calib_{name}_micro.json'
    if os.path.exists(path): return json.load(open(path))
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    a = torch.empty(2**30 // 4, device='cuda'); b = torch.empty_like(a)
    t = do_bench(lambda: b.copy_(a), warmup=25, rep=100, return_mode='median') / 1e3
    hbm = 2 * a.numel() * 4 / t; del a, b
    # L2 bandwidth: 32 MiB resident, 20 passes per launch
    x = torch.zeros(P.seg_elems(32, n_sm), device='cuda'); out = torch.empty(n_sm, device='cuda')
    sc = P.seg_chunk(32, n_sm)
    tl2 = do_bench(lambda: P._probe[(n_sm,)](x, out, sc, STRIDE=1, NREP=20, num_warps=8), warmup=10, rep=50, return_mode='median') / 1e3
    l2bw = 20 * x.numel() * 4 / tl2; del x
    # timing-based knee: extra cost of a 2nd pass relative to the first (hit -> ~0, miss -> ~1)
    sizes = [16, 32, 48, 64, 72, 80, 88, 96, 104, 112, 128, 160, 192, 256]
    curve = []
    for variant, stride in (('seq', 1), ('strided', 1031)):
        for s in sizes:
            x = torch.zeros(P.seg_elems(s, n_sm), device='cuda'); sc = P.seg_chunk(s, n_sm)
            t1 = do_bench(lambda: P._probe[(n_sm,)](x, out, sc, STRIDE=stride, NREP=1, num_warps=8), warmup=5, rep=30, return_mode='median')
            t2 = do_bench(lambda: P._probe[(n_sm,)](x, out, sc, STRIDE=stride, NREP=2, num_warps=8), warmup=5, rep=30, return_mode='median')
            curve.append(dict(variant=variant, MiB=s, extra=t2 / t1 - 1)); del x
    def knee(v):
        c = [(r['MiB'], r['extra']) for r in curve if r['variant'] == v]
        lo, hi = np.mean([e for _, e in c[:3]]), np.mean([e for _, e in c[-3:]]); mid = 0.5 * (lo + hi)
        for (s0, e0), (s1, e1) in zip(c, c[1:]):
            if e0 < mid <= e1: return math.exp(math.log(s0) + (mid - e0) / (e1 - e0) * (math.log(s1) - math.log(s0)))
        return None
    res = dict(hbm_bw=hbm, l2_bw=l2bw, timing_knee_MiB=dict(seq=knee('seq'), strided=knee('strided')), curve=curve, n_sm=n_sm,
               name=torch.cuda.get_device_name(0), cc=list(torch.cuda.get_device_capability(0)))
    json.dump(res, open(path, 'w'), indent=1); return res

# ---------------------------------------------------------------- eff
def eff_of(M, N, K, dtype, cfg, ms, n_sm, peak):
    """peak in FLOP/s (the profile's). eff = ideal / measured, with ideal = T_comp at eff 1, so peak * eff is independent of the peak used."""
    P = math.ceil(M / cfg['BM']) * math.ceil(N / cfg['BN'])
    ideal = math.ceil(P / n_sm) * 2 * cfg['BM'] * cfg['BN'] * K / (peak / n_sm)       # eff = 1 time under T_comp
    return ideal / (ms * 1e-3)

def resolve_peak(args, gpu_name):
    """-> ({dtype: TFLOPS}, source string)."""
    k = known(gpu_name); pk = dict(k['peak_tflops']) if k else dict(ADA_DEFAULT_PEAK)
    src = k['source'] if k else f'DEFAULT (RTX 6000 Ada datasheet values): {gpu_name!r} is not in profile.KNOWN_GPUS and no --peak-* given. eff is still self-consistent, but its absolute value is not meaningful'
    user = {d: v for d, v in (('bf16', getattr(args, 'peak_bf16', None)), ('fp8', getattr(args, 'peak_fp8', None))) if v}
    if user: pk.update(user); src = f'user-supplied --peak-* {user}' + (f'; other dtypes: {src}' if len(user) < 2 else '')
    return pk, src

def resolve_limits(micro):
    cc = micro.get('cc') or (known(micro.get('name', '')) or {}).get('cc')
    lim = limits_for(cc)
    if lim: return list(cc), lim, f'profile.SM_LIMITS for compute capability {tuple(cc)} ' + ('(recorded by micro stage)' if micro.get('cc') else '(cc inferred from GPU name)')
    return cc, ADA_LIMITS, f'DEFAULT sm_89 limits: compute capability unknown for {micro.get("name")!r}'

def resolve_l2(args, micro):
    """-> (bytes, source). Never claims a measurement that was not made."""
    if getattr(args, 'l2_eff_from_knee', False):
        kn = micro['timing_knee_MiB']; v = min(x for x in kn.values() if x)
        return v * 2**20, f"timing knee from runs/calib_*_micro.json: min(seq={kn.get('seq') or float('nan'):.1f}, strided={kn.get('strided') or float('nan'):.1f}) MiB (time-based double-read probe; NOT counter-based)"
    if args.l2_eff_mib is not None:
        return args.l2_eff_mib * 2**20, args.l2_eff_source or f'user-supplied --l2-eff-mib {args.l2_eff_mib:g} (not measured by calibrate)'
    if 'RTX 6000 Ada' in micro.get('name', ''):
        return 102 * 2**20, 'round1 REPORT.md (no misses to 88 MiB, knee ~102 MiB); NOT re-measured'
    raise SystemExit(f"L2_eff: GPU {micro.get('name')!r} is not the RTX 6000 Ada; pass --l2-eff-mib X or --l2-eff-from-knee (timing knee here: {micro.get('timing_knee_MiB')})")

def stage_eff(args, name, n_sm):
    import torch
    from . import space, _measure
    cc = torch.cuda.get_device_capability(0); lim = limits_for(cc) or ADA_LIMITS
    peak, _ = resolve_peak(args, torch.cuda.get_device_name(0))
    path = f'{RUNS}/calib_{name}_eff_{args.shard[0]}of{args.shard[1]}.csv'
    done = {(r['dtype'], r['layout'], r['tile']) for r in rows(path)}
    Mx, Nx, Kx = CAL_EFF
    for dtype, layout in FAMS:
        tiles = space.candidate_tiles(dtype, cc=cc, smem_block=lim['smem_block'])     # + HOPPER_EXTRA on SM >= 90 (round 7)
        random.Random(5).shuffle(tiles)
        tiles = [t for i, t in enumerate(tiles) if i % args.shard[1] == args.shard[0]]
        if args.quick: tiles = tiles[:8]
        sh = _measure.Shape(Mx, Nx, Kx, dtype, layout)
        for i, t in enumerate(tiles):
            tk = space.key(t)
            if (dtype, layout, tk) in done: continue
            cfg = dict(t, G=8)
            try: res, meta = _measure.time_cfg(sh, cfg, args.gpu, *args.window)
            except Exception as e: res, meta = None, dict(n_regs=-1, n_spills=-1, shared=-1, reason=f'compile/run error: {repr(e)[:150]}'); log('fail', dtype, layout, tk, repr(e)[:100])
            if res is None: log_skip(name, args, 'eff', dtype, layout, Mx, Nx, Kx, tk, meta)
            row = dict(dtype=dtype, layout=layout, tile=tk, ok=int(res is not None), **{k: meta[k] for k in STD_META})
            if res is not None:
                row.update(ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'], power=res['power_mean'], eff=eff_of(Mx, Nx, Kx, dtype, cfg, res['ms_per_gemm'], n_sm, peak[dtype] * 1e12),
                           occ=M3.occupancy(meta['shared'], meta['n_regs'], t['num_warps'], lim))       # build recomputes both from raw columns
            append(path, row)
            if i % 20 == 0: log(f'eff {dtype}/{layout} {i}/{len(tiles)} {tk}', '' if res is None else f"{res['ms_per_gemm']:.2f}ms clk={res['sm_clk_med']:.0f}")
        sh.close()

# ---------------------------------------------------------------- lat
def stage_lat(args, name, n_sm):
    import torch
    from . import space, _measure
    lim = limits_for(torch.cuda.get_device_capability(0)) or ADA_LIMITS
    path = f'{RUNS}/calib_{name}_lat_{args.shard[0]}of{args.shard[1]}.csv'
    done = {(r['dtype'], r['M'], r['N'], r['K'], r['tile']) for r in rows(path)}
    for dtype, layout in LAT_FAMS:
        tiles_all = space.candidate_tiles(dtype)
        for (M, N, K) in (LAT_SHAPES[::3] if args.quick else LAT_SHAPES)[args.shard[0]::args.shard[1]]:
            tiles = random.Random(f'lat-{dtype}-{M}-{N}').sample(tiles_all, 4 if args.quick else 20)
            sh = _measure.Shape(M, N, K, dtype, layout)
            for t in tiles:
                tk = space.key(t)
                if (dtype, str(M), str(N), str(K), tk) in done: continue
                cfg = dict(t, G=8)
                try: res, meta = _measure.time_cfg(sh, cfg, args.gpu, *args.window)
                except Exception as e: res, meta = None, dict(n_regs=-1, n_spills=-1, shared=-1, reason=f'compile/run error: {repr(e)[:150]}')
                if res is None: log_skip(name, args, 'lat', dtype, layout, M, N, K, tk, meta); continue
                append(path, dict(dtype=dtype, layout=layout, M=M, N=N, K=K, tile=tk, ms=res['ms_per_gemm'], sm_clk=res['sm_clk_med'], **{k: meta[k] for k in STD_META},
                                  occ=M3.occupancy(meta['shared'], meta['n_regs'], t['num_warps'], lim)))
            log('lat', dtype, M, N, K); sh.close()

# ---------------------------------------------------------------- build
def coverage(R, name, nshard):
    """Per family: grid size (this GPU's candidate tiles), tried, timed, skipped by reason class (from the eff CSV; reasons from the skip log
    when it exists, else inferred from n_regs/n_spills/shared as round-5/6 files have no skip log)."""
    from . import space
    micro = json.load(open(f'{R}/calib_{name}_micro.json')); cc, lim, _ = resolve_limits(micro)
    rr = sum([rows(f'{R}/calib_{name}_eff_{i}of{nshard}.csv') for i in range(nshard)], [])
    out = {}
    for dtype, layout in FAMS:
        f = [r for r in rr if r['dtype'] == dtype and r['layout'] == layout]
        grid = len(space.candidate_tiles(dtype, cc=cc, smem_block=lim['smem_block']))
        why = {}
        sk = [x for i in range(nshard) for x in rows(f'{R}/calib_{name}_skipped_{i}of{nshard}.csv') if x['stage'] == 'eff' and x['dtype'] == dtype and x['layout'] == layout]
        if sk:      # round 7b and later: the logged reason
            for x in sk:
                k = x['reason'].split('=')[0].split(' ')[0].split(':')[0]; why[k] = why.get(k, 0) + 1
        else:       # older files: infer from the stored columns
            for r in f:
                if r['ok'] == '1': continue
                k = ('compile_error' if r['n_regs'] == '-1' else 'spills' if int(r['n_spills']) > 0 else 'smem' if int(r['shared']) > lim['smem_block']
                     else 'smem>99KiB (pre-round-7 fixed limit)' if int(r['shared']) > 99 * 1024 else 'other')
                why[k] = why.get(k, 0) + 1
        out[f'{dtype}|{layout}'] = dict(grid=grid, tried=len(f), timed=sum(r['ok'] == '1' for r in f), not_tried=grid - len(f), skipped_by_reason=why)
    return out

def build(args, name):
    R = getattr(args, 'runs_dir', None) or RUNS
    micro = json.load(open(f'{R}/calib_{name}_micro.json'))
    peak, peak_src = resolve_peak(args, micro['name'])
    cc, lim, lim_src = resolve_limits(micro)
    l2, l2_src = resolve_l2(args, micro)
    n_sm = micro['n_sm']; Mx, Nx, Kx = CAL_EFF
    eff, meta = {}, {}
    for r in sum([rows(f'{R}/calib_{name}_eff_{i}of{args.shard[1]}.csv') for i in range(args.shard[1])], []):
        if r['ok'] != '1': continue
        bm, bn, bk, st, w = M3.parse_tile(r['tile']); cfg = dict(BM=bm, BN=bn, BK=bk)
        k = f"{r['dtype']}|{r['layout']}"
        eff.setdefault(k, {})[r['tile']] = eff_of(Mx, Nx, Kx, r['dtype'], cfg, float(r['ms']), n_sm, peak[r['dtype']] * 1e12)   # from raw ms, this profile's peak
        meta.setdefault(k, {})[r['tile']] = dict(occ=M3.occupancy(int(r['shared']), int(r['n_regs']), w, lim), n_regs=int(r['n_regs']), shared=int(r['shared']),
                                                 n_spills=int(r['n_spills']))      # Amendment 7c: spilling tiles can be feasible on SM >= 90; recorded per tile
    mx = {k: max(v.values()) for k, v in eff.items()}
    cov = coverage(R, name, args.shard[1])
    kfiles = [f'{R}/calib_{name}_kernel_{i}of{args.shard[1]}.txt' for i in range(args.shard[1])]
    kinds = sorted({open(f).read().strip() for f in kfiles if os.path.exists(f)})
    prof = Profile(name=name, gpu=micro['name'], n_sm=n_sm, cc=cc, l2_eff=l2, l2_eff_source=l2_src, hbm_bw=micro['hbm_bw'], l2_bw=micro['l2_bw'],
                   timing_knee_MiB=micro['timing_knee_MiB'], peak_tflops=peak, peak_source=peak_src, sm_limits=lim, sm_limits_source=lim_src,
                   eff=eff, meta=meta, eff_max=mx, lat={'bf16': 5e-7, 'fp8': 5e-7}, coverage=cov,
                   timing_kernel=(kinds[0] if len(kinds) == 1 else (','.join(kinds) if kinds else 'harness (not recorded: calibrated before round 7b)')),
                   notes='lala_triton REIMPLEMENTATION; eff calibrated sustained on 8192^3, G=8, recomputed at build from raw ms with peak_tflops; see PREREGISTRATION Amendments 5/5a/7.')
    # Amendment 7 part B (5h): clock headroom H = median SM clock on small-M latency calibration / median on 8192^3 eff calibration, clamped to [1, 3]
    ce = [float(r['sm_clk']) for r in sum([rows(f'{R}/calib_{name}_eff_{i}of{args.shard[1]}.csv') for i in range(args.shard[1])], []) if r.get('ok') == '1' and r.get('sm_clk')]
    cl = [float(r['sm_clk']) for r in sum([rows(f'{R}/calib_{name}_lat_{i}of{args.shard[1]}.csv') for i in range(args.shard[1])], []) if r.get('sm_clk')]
    if ce and cl:
        h = float(np.median(cl) / np.median(ce)); prof['clock'] = dict(eff_median_mhz=float(np.median(ce)), smallM_median_mhz=float(np.median(cl)), H_raw=h, H=min(3.0, max(1.0, h)))
    else: prof['clock'] = dict(H=1.0, note='no clock data in raw calibration files: 5h equals 5g on this profile')
    for fam, c in cov.items():
        c['timed_with_spills'] = sum(1 for v in meta.get(fam, {}).values() if v['n_spills'] > 0)
        log(f"coverage {fam}: {c['timed']}/{c['grid']} grid tiles timed ({c['timed_with_spills']} of them spill), {c['tried']} tried, skipped {c['skipped_by_reason']}")
    if any(v > 1.0 for v in mx.values()): log(f'WARNING: eff > 1 in {mx}: the peak in use ({peak}) is below what was measured; check --peak-*')
    # fit lat per dtype on calibration small-M shapes only
    lat_rows = sum([rows(f'{R}/calib_{name}_lat_{i}of{args.shard[1]}.csv') for i in range(args.shard[1])], [])
    prof['lat_fit'] = {}
    for dtype in ('bf16', 'fp8'):
        rr = [r for r in lat_rows if r['dtype'] == dtype]
        if len(rr) < (3 if args.quick else 10): continue
        def loss(lat):
            prof['lat'][dtype] = lat; e = 0
            for r in rr:
                bm, bn, bk, st, w = M3.parse_tile(r['tile'])
                cfg = dict(BM=bm, BN=bn, BK=bk, G=8, num_warps=w, num_stages=st)
                p = M3.predict(int(r['M']), int(r['N']), int(r['K']), cfg, dtype, prof, r['layout'], occ=M3.occupancy(int(r['shared']), int(r['n_regs']), w, lim))
                e += (math.log(p) - math.log(float(r['ms']) * 1e-3)) ** 2
            return e / len(rr)
        l0 = loss(1e-12); grid = np.logspace(-8, -4.5, 120); ls = [loss(l) for l in grid]; j = int(np.argmin(ls))
        prof['lat'][dtype] = float(grid[j]); prof['lat_fit'][dtype] = dict(rms_log_err=math.sqrt(ls[j]), n=len(rr),
                                                                          rms_log_err_without_term=math.sqrt(l0))
    save(prof, args.out); log('wrote', args.out, 'lat', prof['lat'], prof['lat_fit']); return prof

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--shard', default='0/1')
    ap.add_argument('--decode-table', action='store_true', help='Amendment 5f: add the small-M decode table to an EXISTING profile (--out). Run with --shard i/n per GPU, then once with --build-only.')
    ap.add_argument('--skip-eff', action='store_true'); ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--l2-eff-mib', type=float, default=None, help='L2_eff constant in MiB (required for a GPU other than the RTX 6000 Ada unless --l2-eff-from-knee)')
    ap.add_argument('--l2-eff-source', default=None, help='free text stored as l2_eff_source with --l2-eff-mib (default: says it is user-supplied)')
    ap.add_argument('--l2-eff-from-knee', action='store_true', help='round 7: L2_eff = min(seq, strided) timing knee from the micro JSON (time-based, not counters)')
    ap.add_argument('--peak-bf16', type=float, default=None, help='dense bf16 peak, TFLOPS (default: profile.KNOWN_GPUS by GPU name)')
    ap.add_argument('--peak-fp8', type=float, default=None, help='dense fp8 peak, TFLOPS (default: profile.KNOWN_GPUS by GPU name)')
    ap.add_argument('--runs-dir', default=None, help='read raw calib_* files from here (--build-only; e.g. another machine\'s runs/, read only)')
    ap.add_argument('--calib-name', default=None, help='raw-file name stem calib_<name>_* (default: basename of --out)')
    ap.add_argument('--window', default='0.5,1.5,1.0'); ap.add_argument('--quick', action='store_true', help='smoke test: 8 tiles per family, 2 latency shapes (profile is NOT usable)')
    args = ap.parse_args(); args.shard = tuple(map(int, args.shard.split('/'))); args.window = tuple(map(float, args.window.split(',')))
    name = args.calib_name or os.path.splitext(os.path.basename(args.out))[0]
    if args.l2_eff_from_knee and args.l2_eff_mib is not None: ap.error('give --l2-eff-mib or --l2-eff-from-knee, not both')
    os.makedirs(RUNS, exist_ok=True)
    if args.decode_table:
        from . import decode
        if args.build_only:
            import glob
            from .profile import load
            prof = load(args.out); n = decode.build_into(prof, sorted(glob.glob(f'{RUNS}/calib_{name}_decode_*of*.csv'))); save(prof, args.out); log('decode table tiles', n); return
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu); os.environ.setdefault('TRITON_CACHE_DIR', TRITON_CACHE); t0 = time.time()
        decode.sweep(f'{RUNS}/calib_{name}_decode_{args.shard[0]}of{args.shard[1]}.csv', shard=args.shard, log=log); log(f'decode-table shard done in {(time.time()-t0)/60:.1f} min'); return
    if args.build_only: build(args, name); return
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu); os.environ.setdefault('TRITON_CACHE_DIR', TRITON_CACHE)
    import torch
    n_sm = torch.cuda.get_device_properties(0).multi_processor_count
    t0 = time.time()
    if args.shard[0] == 0: log('micro', stage_micro(args, name)['hbm_bw'])
    else:
        while not os.path.exists(f'{RUNS}/calib_{name}_micro.json'): time.sleep(5)
    record_kernel(name, args)
    if not args.skip_eff: stage_eff(args, name, n_sm)
    stage_lat(args, name, n_sm)
    log(f'calibration shard done in {(time.time()-t0)/60:.1f} min')

if __name__ == '__main__': main()
