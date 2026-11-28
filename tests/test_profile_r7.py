"""Round 7 (Amendment 7) profile fixes: peak from the profile, eff renormalisation, SM limits, L2 source, Hopper-gated tiles. No GPU needed."""
import sys, os, json, csv, argparse, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from lala_triton import model as m, space, calibrate as C
from lala_triton.profile import Profile, known, limits_for, ADA_LIMITS

TILES = ['128x128x64_w4_s3', '64x64x32_w4_s2', '16x64x128_w2_s4', '128x256x64_w8_s3', '32x32x64_w2_s1', '64x128x64_w4_s3']

def _write_raw(d, name, gpu='NVIDIA H100 PCIe', cc=(9, 0)):
    rnd = random.Random(1)
    json.dump(dict(hbm_bw=1.84e12, l2_bw=5e12, timing_knee_MiB=dict(seq=47.0, strided=45.5), n_sm=114, name=gpu, cc=list(cc), curve=[]),
              open(f'{d}/calib_{name}_micro.json', 'w'))
    with open(f'{d}/calib_{name}_eff_0of1.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=C.EFF_COLS); w.writeheader()
        for dt, lay in C.FAMS:
            for t in TILES:     # eff column written with a deliberately wrong (Ada) peak, as an old calibration would have: build must ignore it
                w.writerow(dict(dtype=dt, layout=lay, tile=t, ok=1, n_regs=rnd.choice([96, 128, 168]), n_spills=0, shared=rnd.choice([32768, 65536, 98304]),
                                ms=rnd.uniform(1.0, 4.0), sm_clk=1500, power=330, eff=9.99, occ=1))
    with open(f'{d}/calib_{name}_lat_0of1.csv', 'w', newline='') as f:
        cols = ['dtype', 'layout', 'M', 'N', 'K', 'tile', 'ms', 'sm_clk', 'n_regs', 'n_spills', 'shared', 'occ']; w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for dt in ('bf16', 'fp8'):
            for M, N, K in C.LAT_SHAPES:
                for t in TILES[:3]:
                    w.writerow(dict(dtype=dt, layout='ABT', M=M, N=N, K=K, tile=t, ms=rnd.uniform(0.02, 0.2), sm_clk=1500, n_regs=128, n_spills=0, shared=32768, occ=1))

def _args(d, **kw):
    a = dict(shard=(0, 1), runs_dir=str(d), quick=False, peak_bf16=None, peak_fp8=None, l2_eff_mib=None, l2_eff_source=None, l2_eff_from_knee=True, out=f'{d}/p.json')
    a.update(kw); return argparse.Namespace(**a)

def test_peak_change_renormalises_eff_and_keeps_predictions(tmp_path):
    _write_raw(tmp_path, 'h')
    a = C.build(_args(tmp_path, out=f'{tmp_path}/a.json'), 'h')                              # known-GPU peak (H100 PCIe 756.5 / 1513)
    b = C.build(_args(tmp_path, out=f'{tmp_path}/b.json', peak_bf16=364.2, peak_fp8=728.5), 'h')   # the old Ada constants
    assert a['peak_tflops'] == {'bf16': 756.5, 'fp8': 1513.0} and 'H100 PCIe' in a['peak_source'] and 'user-supplied' in b['peak_source']
    for fam in a['eff']:
        dt = fam.split('|')[0]
        for t in a['eff'][fam]:
            assert a['eff'][fam][t] != 9.99                                                   # recomputed from ms, not the stored eff column
            assert math.isclose(a['eff'][fam][t] * a['peak_tflops'][dt], b['eff'][fam][t] * b['peak_tflops'][dt], rel_tol=1e-12)
    a, b = Profile(a), Profile(b)
    uncal = dict(BM=256, BN=64, BK=32, G=8, num_warps=8, num_stages=2)                         # not in the profile: median-eff fallback + estimated occ
    assert '256x64x32_w8_s2' not in a['eff']['bf16|ABT']
    for dt, lay in C.FAMS:
        for M, N, K in [(1, 4096, 4096), (32, 28672, 4096), (512, 6144, 4096), (8192, 8192, 8192), (2048, 1280, 8192)]:
            for t in TILES + ['256x64x32_w8_s2']:
                bm, bn, bk, st, w = m.parse_tile(t); cfg = dict(BM=bm, BN=bn, BK=bk, G=8, num_warps=w, num_stages=st)
                assert math.isclose(m.predict(M, N, K, cfg, dt, a, lay), m.predict(M, N, K, cfg, dt, b, lay), rel_tol=1e-12)
    assert a['lat'] == b['lat']                                                               # the lat fit goes through predict(): unchanged too

def test_predict_needs_profile_peak():
    p = Profile(n_sm=142, l2_eff=102 * 2**20, hbm_bw=8e11, l2_bw=4e12, lat=dict(bf16=5e-7, fp8=5e-7), eff={}, meta={})
    with pytest.raises(KeyError): m.predict(128, 4096, 4096, dict(BM=64, BN=64, BK=32, G=8, num_warps=4, num_stages=3), 'bf16', p, eff=0.3)
    assert not hasattr(m, 'PEAK')

def test_known_gpus_and_limits():
    assert known('NVIDIA H100 PCIe')['peak_tflops'] == {'bf16': 756.5, 'fp8': 1513.0}
    assert known('NVIDIA H100 80GB HBM3')['peak_tflops']['bf16'] == 989.5
    assert known('NVIDIA L40S')['cc'] == (8, 9) and known('NVIDIA RTX 6000 Ada Generation')['peak_tflops']['bf16'] == 364.2
    assert known('Some Unknown GPU') is None and limits_for((8, 9)) is ADA_LIMITS
    # a 96 KiB-SMEM, 8-warp tile: 1 CTA/SM on Ada, 2 on Hopper (the old code used Ada limits everywhere)
    assert m.occupancy(98304, 128, 8) == 1 and m.occupancy(98304, 128, 8, limits_for((9, 0))) == 2

def test_l2_source_is_truthful(tmp_path):
    _write_raw(tmp_path, 'h')
    p = C.build(_args(tmp_path), 'h')
    assert math.isclose(p['l2_eff'], 45.5 * 2**20) and 'timing knee' in p['l2_eff_source'] and 'NOT counter-based' in p['l2_eff_source']
    p = C.build(_args(tmp_path, l2_eff_from_knee=False, l2_eff_mib=50.0), 'h')
    assert p['l2_eff'] == 50 * 2**20 and 'user-supplied' in p['l2_eff_source'] and 'round1' not in p['l2_eff_source']
    with pytest.raises(SystemExit): C.build(_args(tmp_path, l2_eff_from_knee=False), 'h')   # non-Ada GPU, no L2 given: refuse instead of using the Ada constant
    _write_raw(tmp_path, 'ada', gpu='NVIDIA RTX 6000 Ada Generation', cc=(8, 9))
    p = C.build(_args(tmp_path, l2_eff_from_knee=False), 'ada')
    assert p['l2_eff'] == 102 * 2**20 and 'round1' in p['l2_eff_source']

def test_rebuild_recomputes_occ_with_arch_limits(tmp_path):
    _write_raw(tmp_path, 'h')
    p = C.build(_args(tmp_path), 'h')
    assert p['cc'] == [9, 0] and p['sm_limits']['smem_sm'] == 228 * 1024
    assert any(v['occ'] > 1 for fam in p['meta'].values() for v in fam.values() if v['shared'] == 98304)   # stored occ column (1) is ignored

def test_hopper_tiles_gated():
    for dt in ('bf16', 'fp8'):
        base = space.candidate_tiles(dt)
        assert space.candidate_tiles(dt, cc=(8, 9)) == base                                    # Ada / L40S grid unchanged
        hop = space.candidate_tiles(dt, cc=(9, 0)); extra = hop[len(base):]
        assert hop[:len(base)] == base and len(extra) == 2
        assert all(space.smem_est(t['BM'], t['BN'], t['BK'], t['num_stages'], 1 if dt == 'fp8' else 2) > 99 * 1024 for t in extra)
    keys = {space.key(t) for t in space.candidate_tiles('bf16', cc=(9, 0))}
    assert {'128x256x64_w8_s3', '128x256x64_w8_s4', '256x128x64_w8_s3'} <= keys
    keys = {space.key(t) for t in space.candidate_tiles('fp8', cc=(9, 0))}
    assert {'128x256x128_w8_s3', '128x256x128_w8_s4', '256x128x128_w8_s3'} <= keys

def test_5h_reduces_to_5g_and_contains_its_group():
    """Amendment 7 part B: with H = 1 the 5h rule equals 5g; with H > 1 its unsure group contains 5g's; full-GPU tiles get no band."""
    from lala_triton.profile import load
    from lala_triton import select as S
    p = os.path.join(os.path.dirname(__file__), '..', 'profiles', 'rtx6000ada.json')
    if not os.path.exists(p): return
    prof = load(p); flat = Profile(dict(prof, clock=dict(H=1.0)))
    key = lambda c: (c['BM'], c['BN'], c['BK'], c['num_warps'], c['num_stages'])
    for dt in ('bf16', 'fp8'):
        for M, N, K in [(1, 4096, 4096), (32, 28672, 4096), (128, 6144, 4096), (512, 5120, 14336), (8192, 8192, 8192)]:
            r = S.select_scored(M, N, K, dt, 'ABT', prof, k=None, padcap=True)
            g5, p5 = S.auto_pick(r, 0.03)
            gh1, ph1 = S.auto_pick_h(r, 0.03, M, N, flat)
            assert [key(c) for _, c in p5] == [key(c) for _, c in ph1] and len(g5) == len(gh1)
            gh, ph = S.auto_pick_h(r, 0.03, M, N, prof)
            assert {key(c) for _, c in g5} <= {key(c) for _, c in gh} and key(ph[0][1]) == key(p5[0][1]) and len(ph) <= 5
    big = S.select_scored(8192, 8192, 8192, 'bf16', 'ABT', prof, k=None)
    assert len(S.auto_pick_h(big, 0.03, 8192, 8192, prof)[0]) == len(S.auto_pick(big, 0.03)[0])     # every tile fills the GPU: rho = 1
