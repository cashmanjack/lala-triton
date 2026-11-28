# Round 7: IN PROGRESS, stopped on two blockers (2026-11-28)

**Status in two sentences.** The fair baseline (`ind_triton`), the profile fixes and the TMA/ncu checks are done and tested, and an offline look at the fp8 M=512 failure on existing Ada data gives a clear mechanism. Everything that needs Dongyoon's round-6 files or GPU timing (H100 diagnosis, 5h, the Ada regression run, the fp8 pool timing, the run kit and the slide table) is not done, because those files are not on this machine and NVML is down.

## Blockers
1. **Dongyoon's round-6 data is not on this machine.** There is no `~/dongyoon_r6/`, no `h100.json`, and no `r6_*` H100/L40S CSV anywhere under `~` or in `~/backups/*.tgz`. This blocks: rebuilding `profiles/h100.json` / `l40s.json` (Step 2.2), all of Step 3, the H100/L40S parts of Step 4, and the H100/L40S rows of the slide table.
2. **NVML is down.** `nvidia-smi` reports "Driver/library version mismatch": the user-space driver is 580.196.11 but the loaded kernel module is 580.196.07, which needs a reboot by ECN. `lala_triton._nvml` calls `nvmlInit()` on import, so **no sustained-protocol timing can run**: calibration, validation, the oracle, the Step 4 Ada run and the Step 5 pool timing. CUDA itself works, so compile-only checks ran.

## Step 1: fair baseline `ind_triton`: DONE (smoke-tested compile-only, not timed)
- `run_eval.py --methods ind_triton` runs stock max-autotune with `TRITON` backends only. Every Inductor compile records Inductor's own winner in new columns `backend` (ATEN / TRITON / none) and `win` (tile, best ATen time, best Triton time from Inductor's table). `analyze_5d.py` and `analyze_r6.py` (via `eval/verdicts.py`) report every method against both `ind_auto` and `ind_triton`, plus `cublas`. `analyze_r6.py` reproduces the round-6 numbers exactly.
- **Your point 4 is confirmed, with the mechanism.** max-autotune turns on coordinate-descent tuning, and torch 2.6's `aten.mm` decomposition then rewrites every CUDA mm with M=1 as multiply+sum (`torch/_inductor/decomposition.py`, `mm()`). So bf16 M=1 never reaches a GEMM template for any Inductor method, ours included. Smoke test: `backend=none` for `ind_auto`, `ind_triton` and `ours1`. fp8 uses `_scaled_mm` and is unaffected. The analysis now lists these shapes separately; for older runs it infers them from this rule.
- **Two harness bugs fixed.**
  - (a) Our hook log was never cleared. A shape where Inductor skipped the template (bf16 M=1) therefore reported the previous shape's pick and a `pred_ms` for it. The runtimes were unaffected.
  - (b) Inductor's on-disk autotune cache let `ind_triton` reuse `ind_auto`'s Triton timings: 97 choices "benchmarked" in 0.0001 s. The cache is now off in the harness.
- Smoke test (Ada, compile only): `ind_auto` and `ind_triton` pick the same Triton tile on all three template shapes. Inductor's own burst timing has Triton beating ATen on Ada at M=512 (bf16 0.090 vs 0.126 ms; fp8 0.041 vs 0.058 ms), which is the opposite of what you expect on H100.

## Step 2: profile fixes: DONE except the rebuilds that need the missing data
- **Peak.** The time model reads `peak_tflops` from the profile; there is no module constant left.
  - `profile.KNOWN_GPUS` holds the dense datasheet peaks: RTX 6000 Ada 364.2 / 728.5, L40S 362.05 / 733, H100 PCIe 756.5 / 1513, H100 SXM 989.5 / 1979 TFLOPS (bf16 / fp8).
  - `calibrate --peak-bf16/--peak-fp8` override them.
  - The build **recomputes eff from the raw `ms`** with the resolved peak, so peak × eff, and with it every prediction, is unchanged. A unit test covers calibrated tiles, uncalibrated tiles and the latency fit. The uncalibrated-tile fallback (median eff of the family) is normalised by the same peak, so it is also invariant. The one exception is the hard 0.3 used when a family has no calibrated tiles at all, and selection refuses to run in that case.
  - Expected effect on H100: an Ada-normalised eff of 1.04 becomes about 0.50 with the H100 PCIe peak. Predictions don't change from this alone.
- **A second Ada constant mattered more than the peak.** Occupancy used Ada's limits everywhere (100 KiB SMEM, 48 warps, 24 CTAs per SM), and feasibility was capped at 99 KiB. An H100 SM has 228 KiB, 64 warps and 32 CTAs, so H100 occupancy was underestimated. For example, a 96 KiB tile counted as 1 CTA/SM instead of 2. That changes both the wave count and the Little's-law bytes in flight. Occupancy is now recomputed at build time from the raw `shared`/`n_regs` with the GPU's limits. **This does change H100 predictions; the peak fix does not.**
- **L2.**
  - `--l2-eff-from-knee` uses min(seq, strided) of the timing knee.
  - `--l2-eff-mib` gets a "user-supplied" source.
  - A non-Ada GPU with neither flag is refused instead of being given the Ada constant.
  - `l2_eff_source` always says which of these was used.
- **Hopper tiles.** 128×256×64 w8 s3, 256×128×64 w8 s3 and the fp8 BK=128 s3 tiles were *already* in the grid, because they fit in 96 KiB. Only the s4 versions (144 KiB) were missing. On SM ≥ 90 the grid now adds 2 tiles per family, 6 in total (bf16 s4 for 128×256 and 256×128 including the 256×128 mirror, fp8 BK=128 s4), so H100 calibration takes **under 1 minute longer**. Raising the SMEM cap fully to 227 KiB would add 99 tiles instead, about 8 minutes on one GPU. Selection on Hopper automatically includes every calibrated tile.
- **Checks.** The Ada profile rebuilt from its own raw files is bit-identical: eff, occupancy, lat, and 224/224 picks with zero prediction difference. 192 tests pass.
- **Not done:** the `h100.json` / `l40s.json` rebuilds (blocker 1). The command is ready: `python3 -m lala_triton.calibrate --build-only --runs-dir <his runs/> --calib-name h100 --out profiles/h100_r7.json --l2-eff-from-knee --shard 0/<n>`.
- **Known limitation, not fixed:** `params_5e.json` (the 5e floor inside `ours_auto`) is one global Ada fit, so on H100 `ours_auto` uses Ada's per-iteration latency.

## Step 5 (offline part only; seen data, diagnostic): why fp8 M=512 fails on Ada
Using the existing Ada runs (r6 Mistral NeMo / Phi-3, Qwen, Gemma) and the predicted breakdown at M=512:
- Every failing shape (1.36–1.52× vs stock) picks a **small tile that fills the GPU**: 64×64×128 w4 s2 (640 tiles, occ 4) or 64×128×128. The fast alternative is 128×256×128 w8 s3 (80–120 tiles, *less than one wave*), measured 0.96–1.06× (it is the tritonBLAS-style pick).
- The model predicts the two within 6% of each other, with the small tile slightly ahead, and it is right about the small tile: 0.444 predicted vs 0.460 ms measured on Mistral `down`. **The miss is the big tile, over-predicted by 1.54×** (0.471 vs 0.305 ms).
- **Mechanism: clocks.** The eff of 128×256×128 was calibrated on 8192³ at the power cap, at **1065 MHz**. At M=512 the same tile leaves 62 of 142 SMs idle, the card has power headroom, and it ran at **1635 MHz**. 1635/1065 = 1.54, exactly the over-prediction. The small-tile pick also clocks up (1455 MHz) but loses about as much to its partial second occupancy wave. So this is not missing tiles or L2. **It is eff baking in the power-capped clock, which is wrong for sub-wave kernels.**
- No fix adopted. A principled fix needs a clock or power term as a function of active SMs (round-2 M4 style). That is not a one-knob change, and no fit or test on calibration shapes is possible without NVML. The full-pool timing (Step 5.1) is blocked.

## Step 6: TMA template: checked (no GPU timing)
- torch 2.6 has `torch._inductor.config.triton.enable_persistent_tma_matmul` (env `ENABLE_PERSISTENT_TMA_MATMUL=1`), **for fp8 `_scaled_mm` only**. It needs SM ≥ 90 and Triton's device-TMA API; Triton 3.2 has it.
- When on, it **replaces** the normal scaled-mm template (an if/else in `mm_scaled.py`), so our `inductor.enable()` patch would be silently bypassed. `enable(..., tma=True)` now also patches that path, keeping only tiles with BK × elem ≥ 32 B. `run_eval.py --tma` turns it on.
- The bf16 mm TMA template (`persistent_tma_mm_template`) first appears in **torch 2.7.0** (checked in the source at the `v2.6.0`/`v2.7.0` tags). Not upgraded.

## Step 7: ncu
Still `ERR_NVGPUCTRPERM`: counters are not enabled.

## Not done (blocked): Steps 3, 4 (5h), 5.1–5.3 (pool timing), 8 (run kit), 9 (slide table and verdicts)
- 5h is not registered (Amendment 7 part A says so).
- The run kit is not written, because its method list depends on 5h. The commands it will use already parse: `run_eval.py --dry-run`, `calibrate --help`.
