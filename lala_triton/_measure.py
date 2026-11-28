"""Sustained-protocol timing of one (shape, config) with our kernel (R5-C: warmup 0.5 s / window 1.5 s / cooldown 1 s by default).
Round 7b: which kernel is timed depends on the GPU (inductor_kernel.kind): our transcription `kernels._mm` ('harness', default below SM 90; unchanged)
or Inductor's own template compiled for exactly this config ('inductor', default on SM >= 90). meta always has n_regs, n_spills, shared, plus
kernel (which one ran) and reason (why a config was skipped, '' if it was timed)."""
import torch
from .kernels import launch
from ._sustained import make_graph, measure, buffer_sets

def smem_block_limit():
    """Per-block SMEM limit of the current GPU (profile.SM_LIMITS by compute capability; 99 KiB, the old constant, if unknown)."""
    from .profile import limits_for
    lim = limits_for(torch.cuda.get_device_capability()); return lim['smem_block'] if lim else 99 * 1024

class Shape:
    def __init__(self, M, N, K, dtype, layout):
        self.M, self.N, self.K, self.dtype, self.layout = M, N, K, dtype, layout
        self.sets = buffer_sets(M, N, K, dtype, layout)
    def close(self): del self.sets; torch.cuda.empty_cache()

def spills_allowed(cc=None):
    """Amendment 7c: register-spilling tiles are feasible on SM >= 90 (Inductor's autotuner includes them there); below 9.0 R5-C (0 spills) applies."""
    if cc is None: cc = torch.cuda.get_device_capability()
    return tuple(cc) >= (9, 0)

def skip_reason(meta, allow_spills=False):
    """'' if the config is feasible (compiles, SMEM within the per-block limit, and 0 spills unless allow_spills), else the reason."""
    if meta.get('template', '') is None: return 'no_template (Inductor lowered this GEMM without its mm template)'
    if meta['n_spills'] > 0 and not allow_spills: return f"spills={meta['n_spills']} (n_regs={meta['n_regs']})"
    if meta['shared'] > smem_block_limit(): return f"smem={meta['shared']}>{smem_block_limit()}"
    return ''

def time_cfg(sh, cfg, gpu, warmup_s=0.5, window_s=1.5, cooldown_s=1.0, kernel=None, allow_spills=None, tma=False):
    """allow_spills: None = the rule for this GPU (spills_allowed(), Amendment 7c); True/False override (the kernel check times everything)."""
    from . import inductor_kernel as IK
    kind = kernel or IK.kind()
    if allow_spills is None: allow_spills = spills_allowed()
    if kind == 'harness':
        kern = launch(*sh.sets[0], cfg); torch.cuda.synchronize()        # compile + metadata
        meta = dict(n_regs=kern.n_regs, n_spills=kern.n_spills, shared=kern.metadata.shared)
        fns = [lambda a=a, b=b, c=c: launch(a, b, c, cfg) for a, b, c in sh.sets]
    else:
        a0, b0, _ = sh.sets[0]
        fn, meta = IK.compile_one(sh.M, sh.N, sh.K, sh.dtype, sh.layout, cfg, a0, b0, tma=tma)
        fns = [lambda a=a, b=b: fn(a, b) for a, b, c in sh.sets]
    meta['kernel'] = kind + ('+tma' if tma and kind == 'inductor' else ''); meta['reason'] = skip_reason(meta, allow_spills)
    if meta['reason']: return None, meta
    g, L, est = make_graph(fns)
    res, _ = measure(g, L, gpu, warmup_s=warmup_s, window_s=window_s, cooldown_s=cooldown_s)
    del g
    return res, meta
