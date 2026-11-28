"""Round 7b: kernel dispatch (Ada keeps our transcription, bit-identical; SM >= 90 uses Inductor's own template), skip reasons, skip log, coverage.
No GPU needed: NVML and the timer are stubbed."""
import sys, os, types, hashlib, inspect, csv, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest

@pytest.fixture
def M(monkeypatch):
    fake = types.ModuleType('lala_triton._nvml')
    fake.handle = lambda i: None; fake.energy_mJ = lambda h: 0; fake.throttle = lambda h: 0; fake.SW_POWER, fake.HW_SLOW = 4, 8
    monkeypatch.setitem(sys.modules, 'lala_triton._nvml', fake)
    sys.modules.pop('lala_triton._sustained', None); sys.modules.pop('lala_triton._measure', None)
    import lala_triton._measure as M
    monkeypatch.setattr(M, 'smem_block_limit', lambda: 99 * 1024)
    monkeypatch.setattr(M, 'spills_allowed', lambda cc=None: False)        # Ada rule by default; Hopper tests override
    monkeypatch.setattr(M, 'make_graph', lambda fns: ('g', 1, 0.1))
    monkeypatch.setattr(M, 'measure', lambda g, L, gpu, **k: (dict(ms_per_gemm=1.0), None))
    yield M
    sys.modules.pop('lala_triton._measure', None); sys.modules.pop('lala_triton._sustained', None)

def test_kind_dispatch(monkeypatch):
    from lala_triton import inductor_kernel as IK
    monkeypatch.delenv('LALA_TRITON_KERNEL', raising=False)
    assert IK.kind((8, 9)) == 'harness' and IK.kind((8, 0)) == 'harness' and IK.kind((9, 0)) == 'inductor' and IK.kind((10, 0)) == 'inductor'
    monkeypatch.setenv('LALA_TRITON_KERNEL', 'harness'); assert IK.kind((9, 0)) == 'harness'
    monkeypatch.setenv('LALA_TRITON_KERNEL', 'inductor'); assert IK.kind((8, 9)) == 'inductor'

class _K:     # stands in for a Triton CompiledKernel
    def __init__(self, regs, spills, shared): self.n_regs, self.n_spills = regs, spills; self.metadata = types.SimpleNamespace(shared=shared)

class _Sh:
    M, N, K, dtype, layout = 512, 4096, 4096, 'fp8', 'ABT'
    sets = [('a0', 'b0', 'c0'), ('a1', 'b1', 'c1')]

def test_ada_time_cfg_uses_harness_exactly_as_before(M, monkeypatch):
    """On sm_89 the timed callables are kernels.launch(a, b, c, cfg) over every buffer set, compile_one is never called, and
    feasibility is the R5-C rule (spills or SMEM -> skipped), as before round 7b."""
    from lala_triton import inductor_kernel as IK
    monkeypatch.setattr(IK, 'kind', lambda cc=None: 'harness')
    monkeypatch.setattr(IK, 'compile_one', lambda *a, **k: (_ for _ in ()).throw(AssertionError('compile_one called on Ada')))
    calls, graphs = [], []
    monkeypatch.setattr(M, 'launch', lambda a, b, c, cfg: calls.append((a, b, c, cfg)) or _K(120, 0, 32768))
    monkeypatch.setattr(M, 'make_graph', lambda fns: graphs.append(fns) or ('g', 1, 0.1))
    import torch; monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    cfg = dict(BM=64, BN=64, BK=128, G=8, num_warps=4, num_stages=2)
    res, meta = M.time_cfg(_Sh(), cfg, 0)
    assert res == dict(ms_per_gemm=1.0) and calls == [('a0', 'b0', 'c0', cfg)]
    assert {k: meta[k] for k in ('n_regs', 'n_spills', 'shared')} == dict(n_regs=120, n_spills=0, shared=32768) and meta['kernel'] == 'harness' and meta['reason'] == ''
    for f in graphs[0]: f()
    assert calls[1:] == [('a0', 'b0', 'c0', cfg), ('a1', 'b1', 'c1', cfg)]
    monkeypatch.setattr(M, 'launch', lambda a, b, c, cfg: _K(255, 54, 98304))
    res, meta = M.time_cfg(_Sh(), cfg, 0)
    assert res is None and meta['reason'].startswith('spills=54')
    res, meta = M.time_cfg(_Sh(), cfg, 0, allow_spills=True)       # kernel check: time it anyway
    assert res is not None
    monkeypatch.setattr(M, 'launch', lambda a, b, c, cfg: _K(100, 0, 147456))
    assert M.time_cfg(_Sh(), cfg, 0)[1]['reason'].startswith('smem=')

def test_hopper_time_cfg_uses_inductor_kernel(M, monkeypatch):
    from lala_triton import inductor_kernel as IK
    monkeypatch.setattr(IK, 'kind', lambda cc=None: 'inductor')
    monkeypatch.setattr(M, 'launch', lambda *a: (_ for _ in ()).throw(AssertionError('harness launched on Hopper')))
    seen = {}
    def comp(Mm, N, K, dt, lay, cfg, a, b, tma=False):
        seen.update(shape=(Mm, N, K, dt, lay), a=a, b=b, tma=tma); return (lambda x, y: (x, y)), dict(n_regs=200, n_spills=0, shared=65536, template='triton_tem_fused__scaled_mm_0')
    monkeypatch.setattr(IK, 'compile_one', comp)
    res, meta = M.time_cfg(_Sh(), dict(BM=128, BN=128, BK=128, G=8, num_warps=4, num_stages=3), 0, tma=True)
    assert res is not None and seen == dict(shape=(512, 4096, 4096, 'fp8', 'ABT'), a='a0', b='b0', tma=True) and meta['kernel'] == 'inductor+tma'
    monkeypatch.setattr(IK, 'compile_one', lambda *a, **k: ((lambda x, y: None), dict(n_regs=-1, n_spills=-1, shared=-1, template=None)))
    res, meta = M.time_cfg(_Sh(), dict(BM=16, BN=64, BK=128, G=8, num_warps=2, num_stages=4), 0)
    assert res is None and meta['reason'].startswith('no_template')

def test_transcription_kernel_frozen():
    """Ada calibration depends on kernels._mm being exactly the round-5 transcription (no edits in round 7b)."""
    from lala_triton import kernels
    src = inspect.getsource(kernels._mm.fn)
    assert hashlib.sha256(src.encode()).hexdigest()[:16] == 'e9bd8d2f56fd517c'

def test_skip_log_and_coverage(tmp_path, monkeypatch):
    from lala_triton import calibrate as C
    from tests.test_profile_r7 import _write_raw
    _write_raw(tmp_path, 'h')
    monkeypatch.setattr(C, 'RUNS', str(tmp_path))
    a = argparse.Namespace(shard=(0, 1))
    C.log_skip('h', a, 'eff', 'fp8', 'ABT', 8192, 8192, 8192, '128x128x128_w4_s3', dict(kernel='inductor', reason='spills=54 (n_regs=255)', n_regs=255, n_spills=54, shared=98304))
    C.log_skip('h', a, 'eff', 'fp8', 'ABT', 8192, 8192, 8192, '64x256x128_w4_s3', dict(kernel='inductor', reason='spills=62 (n_regs=255)', n_regs=255, n_spills=62, shared=122880))
    rows = list(csv.DictReader(open(tmp_path / 'calib_h_skipped_0of1.csv')))
    assert [r['tile'] for r in rows] == ['128x128x128_w4_s3', '64x256x128_w4_s3'] and rows[0]['reason'].startswith('spills=54')
    cov = C.coverage(str(tmp_path), 'h', 1)
    assert cov['fp8|ABT']['skipped_by_reason'] == {'spills': 2} and cov['fp8|ABT']['grid'] == 451 and cov['fp8|ABT']['tried'] == 6
    assert cov['bf16|AB']['skipped_by_reason'] == {} and cov['bf16|AB']['timed'] == 6


def test_spill_rule_7c(M, monkeypatch):
    """Amendment 7c: spilling tiles feasible on SM >= 90 only; Ada/L40S keep R5-C."""
    from lala_triton import inductor_kernel as IK
    monkeypatch.setattr(IK, 'kind', lambda cc=None: 'harness')
    import torch; monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(M, 'launch', lambda a, b, c, cfg: _K(255, 54, 98304))
    cfg = dict(BM=128, BN=128, BK=128, G=8, num_warps=4, num_stages=3)
    assert M.time_cfg(_Sh(), cfg, 0)[0] is None                              # Ada: skipped
    monkeypatch.setattr(M, 'spills_allowed', lambda cc=None: True)
    res, meta = M.time_cfg(_Sh(), cfg, 0)
    assert res is not None and meta['reason'] == '' and meta['n_spills'] == 54     # Hopper: timed, spills recorded
    monkeypatch.setattr(M, 'launch', lambda a, b, c, cfg: _K(255, 54, 300 * 1024))
    assert M.time_cfg(_Sh(), cfg, 0)[1]['reason'].startswith('smem=')       # SMEM limit still applies

def test_spills_allowed_by_cc(M):
    assert M.spills_allowed.__name__ == '<lambda>'        # the fixture stubs it; check the real rule from the module source
    import importlib, sys
    sys.modules.pop('lala_triton._measure', None); real = importlib.import_module('lala_triton._measure'); M = real
    assert M.spills_allowed((9, 0)) and M.spills_allowed((10, 0)) and not M.spills_allowed((8, 9)) and not M.spills_allowed((8, 0))

def test_profile_records_spills(tmp_path):
    import argparse
    from lala_triton import calibrate as C
    from tests.test_profile_r7 import _write_raw, _args
    _write_raw(tmp_path, 'h')
    p = C.build(_args(tmp_path), 'h')
    assert all('n_spills' in v for fam in p['meta'].values() for v in fam.values())
    assert all('timed_with_spills' in c for c in p['coverage'].values())
