"""The DEPLOYED kernel for one GEMM config: Inductor's own mm / scaled_mm template (torch 2.6), compiled through real Inductor with its config list
forced to exactly that one config. Round 7b: on SM >= 90 our hand transcription (kernels._mm) is not equivalent to what Inductor compiles
(H100 bf16: transcription 7-11% slower; sizes/strides are runtime args there but literals in Inductor's kernel), so calibration, the oracle and the
kernel check use this kernel on Hopper. On Ada (sm_89) the transcription matched Inductor within ~3% (round 3, re-checked on L40S in round 7) and stays the default.
Selection of the kernel: env LALA_TRITON_KERNEL = auto (default: inductor on SM >= 90, harness otherwise) | harness | inductor.

compile_one(M, N, K, dtype, layout, cfg, tma=False) -> (fn(a, b) -> out, meta). meta: n_regs, n_spills, shared of the template kernel Inductor
compiled (from its CachingAutotuner launcher), template (kernel name), or template=None if Inductor lowered the GEMM WITHOUT a template
(e.g. bf16 M=1 under max-autotune: no GEMM kernel exists to calibrate). fp8 uses torch._scaled_mm with unit tensor-wise scales and fp16 output,
as in the evaluation harness; its compiled kernel therefore includes the (scalar) scale multiply that deployment runs."""
import os

def kind(cc=None):
    v = os.environ.get('LALA_TRITON_KERNEL', 'auto')
    if v in ('harness', 'inductor'): return v
    if cc is None:
        import torch
        cc = torch.cuda.get_device_capability()
    return 'inductor' if tuple(cc) >= (9, 0) else 'harness'

LAUNCHERS = []          # (kernel_name, n_regs, n_spills, shared) appended by the precompile hook

def _install_hook():
    from torch._inductor.runtime import triton_heuristics as TH
    if getattr(TH.CachingAutotuner.precompile, '_lala', False): return
    orig = TH.CachingAutotuner.precompile
    def precompile(self, *a, **k):
        r = orig(self, *a, **k)
        for l in self.launchers:
            LAUNCHERS.append(dict(name=self.fn.__name__, n_regs=getattr(l, 'n_regs', None), n_spills=getattr(l, 'n_spills', None), shared=getattr(l, 'shared', None),
                                  tma='TMA_SIZE' in (getattr(self.fn, 'src', '') or '')))
        return r
    precompile._lala = True
    TH.CachingAutotuner.precompile = precompile

def compile_one(M, N, K, dtype, layout, cfg, a, b, tma=False):
    """Compile (and run once, on a/b) Inductor's template forced to cfg = dict(BM,BN,BK,G,num_warps,num_stages). Returns (fn, meta)."""
    import torch
    import torch._inductor.config as ic
    from . import inductor as I
    _install_hook()
    torch._dynamo.reset()
    ic.max_autotune_gemm_backends = 'TRITON'; ic.fx_graph_cache = False; ic.autotune_local_cache = False
    ic.triton.enable_persistent_tma_matmul = bool(tma)
    forced = [dict(BLOCK_M=cfg['BM'], BLOCK_N=cfg['BN'], BLOCK_K=cfg['BK'], GROUP_M=cfg.get('G', 8), num_stages=cfg['num_stages'], num_warps=cfg['num_warps'])]
    one = torch.tensor(1.0, device='cuda')
    base = (lambda x, w: torch._scaled_mm(x, w, scale_a=one, scale_b=one, out_dtype=torch.float16)) if dtype == 'fp8' else (lambda x, w: torch.mm(x, w))
    orig = I.select; I.select = lambda *aa, **kk: [dict(c) for c in forced]
    del LAUNCHERS[:]
    try:
        I.enable({}, k=1, bf16_layout=layout, tma=tma)
        fn = torch.compile(base, mode='max-autotune-no-cudagraphs')
        fn(a, b); torch.cuda.synchronize()
    finally:
        I.select = orig; I.disable(); ic.triton.enable_persistent_tma_matmul = False
    tl = [l for l in LAUNCHERS if l['name'].startswith('triton_tem')]      # template kernels only (bf16 M=1 compiles a reduction, 'triton_red_fused_mm')
    if not tl: return fn, dict(n_regs=-1, n_spills=-1, shared=-1, template=None, template_is_tma=False)
    l = tl[-1]
    return fn, dict(n_regs=int(l['n_regs']), n_spills=int(l['n_spills']), shared=int(l['shared']), template=l['name'], template_is_tma=bool(l['tma']))
