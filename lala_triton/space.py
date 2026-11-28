"""Candidate tile space (PREREGISTRATION R5-C). Wider than Inductor's stock list: includes BK=16 and single-stage tiles.
Round 7 (Amendment 7): on SM >= 90 (Hopper) a short list of large-tile configs that need more than the 99 KiB base SMEM cap is added
(HOPPER_EXTRA, checked against the arch's per-block limit). The base grid, and therefore Ada/L40S calibration, is unchanged."""
import itertools
from .model import tile_key

BASE_MAX_SMEM = 99 * 1024
# (BM, BN, BK, num_stages, num_warps). bf16: 128x256x64 w8 s3/s4 and 256x128x64 w8 s3/s4; fp8: the same tiles with BK=128.
# (s3 entries with SMEM <= 99 KiB are already in the base grid and are deduplicated.)
HOPPER_EXTRA = {
    'bf16': [(128, 256, 64, 3, 8), (128, 256, 64, 4, 8), (256, 128, 64, 3, 8), (256, 128, 64, 4, 8)],
    'fp8': [(128, 256, 128, 3, 8), (128, 256, 128, 4, 8), (256, 128, 128, 3, 8), (256, 128, 128, 4, 8),
            (128, 256, 64, 4, 8), (256, 128, 64, 4, 8)],
}

def smem_est(bm, bn, bk, st, s): return max(st - 1, 1) * (bm + bn) * bk * s      # Triton 3.2: (stages-1) buffers (Amendment 1)

def candidate_tiles(dtype, max_smem=BASE_MAX_SMEM, cc=None, smem_block=None):
    """cc = (major, minor) of the target GPU. For cc >= (9, 0) the HOPPER_EXTRA tiles are appended (pre-compile filter: SMEM <= smem_block)."""
    s = 1 if dtype == 'fp8' else 2
    out = []
    for bm, bn, bk, st in itertools.product((16, 32, 64, 128, 256), (32, 64, 128, 256), (16, 32, 64, 128), (1, 2, 3, 4)):
        if bm * bn < 16 * 32: continue
        if smem_est(bm, bn, bk, st, s) > max_smem: continue              # pre-compile filter (exact for bf16, optimistic for fp8)
        area = bm * bn
        for w in ((2, 4) if area <= 1024 else (4,) if area <= 8192 else (4, 8)):
            out.append(dict(BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=st))
    if cc is not None and tuple(cc) >= (9, 0):
        have = {key(t) for t in out}
        for bm, bn, bk, st, w in HOPPER_EXTRA[dtype]:
            t = dict(BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=st)
            if key(t) not in have and smem_est(bm, bn, bk, st, s) <= (smem_block or 227 * 1024): out.append(t)
    return out

def key(t): return tile_key(t['BM'], t['BN'], t['BK'], t['num_stages'], t['num_warps'])
