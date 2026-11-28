"""One-call Inductor integration: lala_triton.inductor.enable(profile, k=1) / disable().
Patches mm_configs/mm_options (bf16/fp16 mm, addmm) and scaled_mm_configs/scaled_mm_options (fp8 _scaled_mm) in torch 2.6's
torch._inductor.kernel.{mm,mm_scaled} to yield our top-k configs verbatim (no size-based shrinking; GROUP_M exposed).
Limitation: Inductor's config hook doesn't see B's layout; bf16 uses `bf16_layout` (default 'AB'). fp8 is always 'ABT' (scaled_mm needs column-major B).
tma=True (round 7, opt-in): also patch the persistent TMA scaled-mm path (persistent_mm_configs / scaled_mm_options_device_tma). In torch 2.6, when
torch._inductor.config.triton.enable_persistent_tma_matmul is on (SM >= 90), that path REPLACES the normal scaled-mm template, so without this patch
our picks would be silently ignored for fp8. The profile is calibrated on the non-TMA kernel; TMA picks are the same model ranking, restricted to
BLOCK_K*elem >= 32 bytes (TMA swizzle requirement), not a TMA-calibrated selection. bf16 mm has no TMA template in torch 2.6."""
import torch, triton
import torch._inductor.lowering  # noqa: F401  (import order avoids a circular import in torch 2.6)
import torch._inductor.kernel.mm as _mm
import torch._inductor.kernel.mm_scaled as _ms
from torch._inductor.virtualized import V
from .select import select
from .profile import load as _load

_ORIG = dict(mm_configs=_mm.mm_configs, mm_options=_mm.mm_options, scaled_mm_configs=_ms.scaled_mm_configs, scaled_mm_options=_ms.scaled_mm_options,
             persistent_mm_configs=getattr(_ms, 'persistent_mm_configs', None), scaled_mm_options_device_tma=getattr(_ms, 'scaled_mm_options_device_tma', None))
STATE = dict(on=False, log=[], select_s=0.0)

def _hint(x):
    return int(V.graph.sizevars.size_hint(x, fallback=torch._inductor.config.unbacked_symint_fallback))

def _gen(prof, dtype, layout, k, min_bk_bytes=0):
    def configs(m, n, kk, *args, **kw):
        M, N, K = _hint(m), _hint(n), _hint(kk)
        import time as _t; _t0 = _t.time()
        sel = select(M, N, K, dtype, layout, prof, k=k)
        if min_bk_bytes:      # TMA path: keep the model's order, drop tiles TMA cannot run; refill from the full ranking if needed
            es = 1 if dtype == 'fp8' else 2; okc = lambda c: c['BLOCK_K'] * es >= min_bk_bytes
            n0 = len(sel); sel = [c for c in sel if okc(c)]
            if len(sel) < n0: sel += [c for c in select(M, N, K, dtype, layout, prof, k=None) if okc(c) and c not in sel][:n0 - len(sel)]
        STATE['select_s'] += _t.time() - _t0
        STATE['log'].append((M, N, K, dtype, sel[0]))
        for c in sel:
            yield triton.Config(dict(BLOCK_M=c['BLOCK_M'], BLOCK_N=c['BLOCK_N'], BLOCK_K=c['BLOCK_K'], GROUP_M_OVERRIDE=c['GROUP_M']),
                                num_stages=c['num_stages'], num_warps=c['num_warps'])
    return configs

def _wrap(opt_fn):
    def options(config, *args, **kw):
        kwargs = dict(config.kwargs); g = kwargs.pop('GROUP_M_OVERRIDE', None)
        out = opt_fn(triton.Config(kwargs, num_stages=config.num_stages, num_warps=config.num_warps), *args, **kw)
        if g is not None: out['GROUP_M'] = g
        return out
    return options

def enable(profile, k=1, bf16_layout='AB', tma=False):
    prof = _load(profile) if isinstance(profile, str) else profile
    # Inductor's FX-graph cache key does not include our patch: a cache hit would skip the config hook entirely (silently stock configs).
    torch._inductor.config.fx_graph_cache = False
    _mm.mm_configs, _mm.mm_options = _gen(prof, 'bf16', bf16_layout, k), _wrap(_ORIG['mm_options'])
    _ms.scaled_mm_configs, _ms.scaled_mm_options = _gen(prof, 'fp8', 'ABT', k), _wrap(_ORIG['scaled_mm_options'])
    if tma:
        if _ORIG['persistent_mm_configs'] is None: raise RuntimeError('this torch has no persistent TMA scaled-mm path to patch')
        _ms.persistent_mm_configs = _gen(prof, 'fp8', 'ABT', k, min_bk_bytes=32)
        _ms.scaled_mm_options_device_tma = _wrap(_ORIG['scaled_mm_options_device_tma'])
    STATE['on'] = True

def disable():
    _mm.mm_configs, _mm.mm_options = _ORIG['mm_configs'], _ORIG['mm_options']
    _ms.scaled_mm_configs, _ms.scaled_mm_options = _ORIG['scaled_mm_configs'], _ORIG['scaled_mm_options']
    if _ORIG['persistent_mm_configs'] is not None:
        _ms.persistent_mm_configs, _ms.scaled_mm_options_device_tma = _ORIG['persistent_mm_configs'], _ORIG['scaled_mm_options_device_tma']
    STATE['on'] = False
