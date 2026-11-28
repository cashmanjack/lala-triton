"""GPU profile = JSON. Keys: name, gpu, n_sm, cc, l2_eff (+ l2_eff_source), hbm_bw, l2_bw, peak_tflops{dtype} (+ peak_source), sm_limits (+ source),
lat{dtype} (Little's-law latency, s), eff{"dtype|layout": {tile_key: eff}}, meta{"dtype|layout": {tile_key: {occ,n_regs,shared}}}, notes.
Round 7: the time model reads the peak and the SM limits from the profile (no module constants at prediction time)."""
import json, os
from .config import PROFILES

# Dense tensor-core peaks (TFLOPS, no sparsity), from NVIDIA datasheets; their starred "with sparsity" numbers are halved.
KNOWN_GPUS = [   # (substring of torch.cuda.get_device_name, entry); first match wins
    ('RTX 6000 Ada', dict(cc=(8, 9), peak_tflops={'bf16': 364.2, 'fp8': 728.5},
        source='NVIDIA RTX 6000 Ada Generation datasheet: BF16 (FP32 accumulate) 364.2 dense / 728.5 sparse; FP8 728.5 dense / 1457 sparse')),
    ('L40S', dict(cc=(8, 9), peak_tflops={'bf16': 362.05, 'fp8': 733.0},
        source='NVIDIA L40S datasheet: BF16 362.05 | 733*, FP8 733 | 1,466* (*with sparsity)')),
    ('H100 PCIe', dict(cc=(9, 0), peak_tflops={'bf16': 756.5, 'fp8': 1513.0},
        source='NVIDIA H100 Tensor Core GPU datasheet, H100 PCIe column: BF16 1,513*, FP8 3,026* (*with sparsity; dense is one half)')),
    ('H100 SXM', dict(cc=(9, 0), peak_tflops={'bf16': 989.5, 'fp8': 1979.0},
        source='NVIDIA H100 Tensor Core GPU datasheet, H100 SXM column: BF16 1,979*, FP8 3,958* (*with sparsity; dense is one half)')),
    ('H100 80GB HBM3', dict(cc=(9, 0), peak_tflops={'bf16': 989.5, 'fp8': 1979.0},      # what an H100 SXM5 reports as its name
        source='NVIDIA H100 Tensor Core GPU datasheet, H100 SXM column: BF16 1,979*, FP8 3,958* (*with sparsity; dense is one half)')),
]
ADA_DEFAULT_PEAK = {'bf16': 364.2, 'fp8': 728.5}    # used ONLY to build a profile for an unknown GPU when the user gives no --peak-*; flagged in peak_source

# Per-SM limits by compute capability (CUDA C++ Programming Guide, "Technical Specifications per Compute Capability").
# smem_sm / smem_block are the usable shared memory per SM / per block (opt-in), bytes.
SM_LIMITS = {
    (8, 0): dict(smem_sm=164 * 1024, smem_block=163 * 1024, regs=65536, max_warps=64, max_cta=32),
    (8, 6): dict(smem_sm=100 * 1024, smem_block=99 * 1024, regs=65536, max_warps=48, max_cta=16),
    (8, 9): dict(smem_sm=100 * 1024, smem_block=99 * 1024, regs=65536, max_warps=48, max_cta=24),
    (9, 0): dict(smem_sm=228 * 1024, smem_block=227 * 1024, regs=65536, max_warps=64, max_cta=32),
}
ADA_LIMITS = SM_LIMITS[(8, 9)]

def known(gpu_name):
    for sub, e in KNOWN_GPUS:
        if gpu_name and sub in gpu_name: return e
    return None

def limits_for(cc):
    return SM_LIMITS.get(tuple(cc)) if cc else None

class Profile(dict):
    @property
    def n_sm(self): return self['n_sm']
    def peak(self, dtype):
        """Dense peak FLOP/s for dtype, from the profile. Raises if the profile has none (no silent Ada default at prediction time)."""
        return float(self['peak_tflops'][dtype]) * 1e12
    def sm_limits(self):
        if 'sm_limits' in self: return self['sm_limits']
        k = known(self.get('gpu', '')); return limits_for(k['cc']) if k else ADA_LIMITS     # pre-round-7 profiles (all calibrated on sm_89)
    def eff_for(self, dtype, layout, tile, default=None):
        """Calibrated eff, or (uncalibrated tile) the median calibrated eff of that family. Both are normalised by this profile's peak,
        so peak * eff (what the time model uses) does not depend on which peak the profile carries."""
        t = self['eff'].get(f'{dtype}|{layout}', {})
        if tile in t: return t[tile]
        if default is not None: return default
        v = sorted(t.values()); return v[len(v)//2] if v else 0.3
    def occ_for(self, dtype, layout, tile):
        return self['meta'].get(f'{dtype}|{layout}', {}).get(tile, {}).get('occ')

def load(path_or_name):
    p = path_or_name if os.path.exists(path_or_name) else os.path.join(PROFILES, path_or_name + ('' if path_or_name.endswith('.json') else '.json'))
    with open(p) as f: return Profile(json.load(f))

def save(prof, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f: json.dump(prof, f, indent=1)
