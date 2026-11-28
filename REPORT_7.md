# Round 7: fair baseline, profile fixes, H100 diagnosis, rule 5h, run kit (2026-11-28)

Method names, used throughout: **Model** = `ours1`, **Model+cap** = `ours1pc` (5d), **Model top5** = `ours5d` (5c), **Hybrid** = `ours_auto` (5g), **Hybrid strict** = `ours_auto_h` (5h), **Inductor autotune** = `ind_auto`, **Inductor autotune (Triton)** = `ind_triton`, **cuBLAS** = `cublas`, **tritonBLAS-style** = `tritonblas`. CSV keys are unchanged.
**`ours5` is retired.** It took the top 5 *non-distinct* configs, which in practice were the same tile at 5 GROUP_M values, so benchmarking them changed nothing (REPORT_5 F6). Model top5 (5 distinct tiles) replaces it.

**Status.** Everything offline is done. Three things still need a GPU:
- the Ada regression run for 5h, and the Ada M=512 full-pool timing (one command, after ECN reboots the machine; NVML is still down);
- Dongyoon's H100 rerun, which is the first measurement against Inductor autotune (Triton);
- the L40S held-out run.

No new timing data exists for this round. Every number below comes from data that already existed (round 5/6 Ada runs, and Dongyoon's round-6 H100/L40S runs, which are labelled seen).

## 1. Summary in two sentences
On H100, about half of the bf16 gap and almost all of the fp8 gap is our selection, not the kernel family. The best Triton kernel we measured is within 6–7% of cuBLAS on average, while Model is 1.19× (bf16) and 1.67× (fp8). The profile fixes change almost no picks, so the cause sits in the model and, for fp8 at M ≥ 512, very likely in the kernel Inductor actually compiles, which a 10-minute H100 check in the run kit will settle. Rule 5h was pre-registered before I looked at the H100 data, but it already fails one of its own criteria offline (on Ada bf16 it raises estimated tuning time 1.74× over Hybrid, above the 1.5× limit). So **Hybrid stays the recommended default**, and on H100 nothing of ours beats Inductor autotune yet.

## 2. H100: baseline, model, or kernel family? (Dongyoon's round-6 data; diagnostic, seen)
Your reading, checked point by point:

1. **Inductor autotune is cuBLAS at large M: confirmed.** At M ≥ 512, Inductor autotune matches cuBLAS within 1% on 46 of 48 shapes and within 3.8% on all 48.
   - **The family gap is real but small. Your 2.1× for fp8 is not right.** The best Triton kernel measured on each shape (any of our methods, the tritonBLAS-style pick, or the oracle) relative to cuBLAS, geomean:

     | | bf16 | fp8 |
     |---|---|---|
     | M ≤ 32 | 0.91 (Triton wins) | 0.95 (Triton wins) |
     | M = 128 | 1.09 | 1.06 |
     | M ≥ 512 | 1.10 | 1.10 |

   - fp8 Triton at large M reaches 1.02–1.24× of cuBLAS. It takes the tritonBLAS-style pick (128×256×128 w8 s2) to get there, though, not our picks.
   - Rough split of Model's geomean vs Inductor autotune (all shapes):

     | | Model total | kernel family (best Triton vs Inductor autotune) | selection (Model vs best Triton) |
     |---|---|---|---|
     | bf16 | 1.19 | ≈ 1.06 | ≈ 1.13 |
     | fp8 | 1.67 | ≈ 1.07 | ≈ 1.57 |

   - "Best Triton measured" stands in for Inductor autotune (Triton) and is not the same thing. **Results vs Inductor autotune (Triton) are pending Dongyoon's rerun.**
2. **The model ranks badly: confirmed, but the "confident and wrong" part is not.**
   - bf16 M=128: Model is 1.20–2.59× vs Inductor autotune, while the pool oracle gets 1.01–1.32×.
   - fp8 M ≥ 512: Model is 2.13–2.75×, Model top5 1.11–2.12×.
   - **Hybrid did benchmark on every one of these shapes**: 3–5 candidates at bf16 M=128, but only 2 at fp8 M ≥ 512, and both fp8 candidates were bad tiles. So Hybrid was unsure, but its "unsure" group held the wrong tiles.
3. **Profile problems: confirmed, and one more found.**
   - The peak was the Ada value; its effect is the impossible eff of 1.04/1.12.
   - The L2 source label was false.
   - **Occupancy used Ada SM limits on every GPU** (100 KiB SMEM, 48 warps, 24 CTAs per SM), which undercounts H100 occupancy by up to 2×.
   - **The H100 fp8 calibration is incomplete**: only 333 of 449 fp8 tiles were ever timed. The eff stage stopped; bf16 and the L40S are complete.
   - **None of the profile fixes explains the failures.** Rebuilt from his raw files, the peak fix changes 0 picks (as it must: peak × eff is invariant, and a unit test checks this). The L2 fix changes 0. The occupancy fix changes 1 of 56 bf16 and 3 of 56 fp8 Model picks.
   - On L40S only the L2 change (102 → 52 MiB, from the knee) moves anything: 0 bf16 and 1–7 fp8 picks.
4. **bf16 M=1 carries no selection signal: confirmed, and explained.**
   - max-autotune turns on coordinate-descent tuning, and torch 2.6 then decomposes any CUDA mm with M=1 into multiply+sum (`torch/_inductor/decomposition.py`, `mm()`). So no GEMM template is used by any Inductor method, ours included.
   - On H100 all Inductor methods agree within 0.5% on all 8 such shapes. The fp8 M=1 control spreads by 1.40×.
   - These shapes are now reported separately ("selection shapes only").

**The two failure classes, in plain words** (`results/r7/h100_breakdown.csv`, rebuilt profile):
- **bf16 M=128 is a real ranking error, from occupancy.**
  - The pick (64×128×64, 4 warps, 2 stages) is also slow when timed with our own harness kernel (regret 1.64 in the pool).
  - Its eff was measured at 8192³ with 4 CTAs sharing each SM. At M=128 it runs one CTA on 60% of the SMs, and a lone CTA cannot use the SM the way 4 can. The model still gives it the full shared throughput and under-predicts it by 1.75×.
  - The best tile fills 98% of the SMs and is predicted within 5%.
  - So this is neither the L2 term nor missing tiles. It is eff measured at full occupancy, applied to an under-occupied launch.
- **fp8 M ≥ 512 is most likely a kernel mismatch, not a ranking error.**
  - Our picks (256×128×64 w8 s4, 128×128×128 w4 s3) run through Inductor at 2.1–2.4× their predicted time.
  - In calibration, our harness kernel ran those same tiles at 8192³ at about cuBLAS speed.
  - The tritonBLAS-style tile, launched through our harness, is predicted within 1–8%.
  - At M ≤ 128, where the pool lets me compare the same tile both ways, Inductor's kernel and our harness kernel agree on H100 (medians 0.94–1.03), as on L40S and Ada.
  - So the mismatch, if real, appears only for large tiles at large M. It is unconfirmed: **the run kit's first H100 step (`eval/r7_kernel_check.py`, about 10 min) times the same tiles both ways and checks correctness against cuBLAS.**
  - The incomplete fp8 calibration (above) is a second, separate weakness; the recalibration in the kit fixes it.

## 3. Ranking on H100: old vs rebuilt profile (oracle pools, M ≤ 128, about 130 timed tiles per shape; diagnostic, seen)
| dtype, M | shapes | Kendall τ old / rebuilt | Model top-1: median rank in pool, regret geomean (max), old profile | Model+cap regret geomean old / rebuilt | picks changed (Model, Model+cap) |
|---|---|---|---|---|---|
| bf16 M=1 | 8 | 0.67 / 0.67 | 44, 1.59 (2.81) | 1.21 / 1.18 | 0, 1 |
| bf16 M=8 | 8 | 0.78 / 0.78 | 40, 1.20 (1.44) | 1.15 / 1.11 | 0, 1 |
| bf16 M=32 | 8 | 0.74 / 0.74 | 30, 1.17 (1.38) | 1.17 / 1.17 | 0, 0 |
| bf16 M=128 | 8 | 0.61 / 0.61 | 30, 1.64 (2.13) | 1.64 / 1.64 | 1, 1 |
| fp8 M=1 | 8 | 0.51 / 0.54 | 20, 1.52 (3.34) | 1.14 / 1.14 | 0, 0 |
| fp8 M=8 | 8 | 0.72 / 0.72 | 17, 1.10 (1.40) | 1.02 / 1.02 | 0, 0 |
| fp8 M=32 | 8 | 0.76 / 0.76 | 28, 1.12 (1.24) | 1.09 / 1.09 | 1, 1 |
| fp8 M=128 | 8 | 0.74 / 0.74 | 1, 1.03 (1.16) | 1.03 / 1.00 | 2, 2 |

The rebuilt profile barely changes the ranking. τ is the same except at fp8 M=1, and 7 of the 64 picks change. Where a changed pick is in the pool it helps slightly (fp8 M=128: regret 1.03 → 1.00; bf16 M=8: 1.15 → 1.11).

What can't be evaluated offline:
- **M ≥ 512 has no pool**, so there are no measured re-rankings there.
- bf16 M=1 pool numbers describe our harness kernel, which Inductor doesn't use at bf16 M=1 (point 4).

Files: `results/r7/h100_ranking.csv`, `h100_diag.json`.

## 4. Rule 5h (Hybrid strict): FAILS its pre-registered criterion 2, so not adopted
**The rule** (Amendment 7 part B, committed at 13:02 before any file in `~/dongyoon_r6` was read).
- It works like Hybrid, but a tile also joins the "unsure, benchmark it" group if its *optimistic* time is within 3% of the best predicted time.
- Optimistic time = predicted / ρ, with ρ = 1 + (H−1) × (fraction of SMs the tile leaves idle).
- H is the GPU's clock headroom, measured from its own calibration: Ada 2.56, L40S 1.57, H100 1.34. That makes it one derived number per GPU and zero tuned knobs.
- The basis is the Step 5 finding: eff carries the power-capped clock, so tiles that under-fill the GPU run faster than predicted.

**Offline results** (`results/r7/5h_offline.json`; cost = fitted per-GPU first-call model, 0.34–0.38 s per candidate):

| | trigger 5g → 5h | est. tuning 5h / 5g (criterion 2: ≤ 1.5) | est. 5h vs stock | pool regret at M ≤ 128, 5g → 5h (geomean / max) |
|---|---|---|---|---|
| Ada bf16 | 64% → 74% | **1.74 FAIL** | 0.11 | 1.016 / 1.09 → 1.010 / 1.09 |
| Ada fp8 | 100% → 100% | 1.13 pass | 0.07 | 1.012 / 1.07 → 1.020 / 1.10 |
| L40S bf16 | 100% → 100% | 1.11 pass | 0.25 | 1.017 / 1.20 → 1.020 / 1.20 |
| L40S fp8 | 100% → 100% | 1.02 pass | 0.07 | 1.020 / 1.07 → 1.031 / 1.18 |
| H100 bf16 (diag.) | 86% → 86% | 1.06 | 0.15 | 1.020 / 1.24 → 1.020 / 1.24 |
| H100 fp8 (diag.) | 100% → 100% | 1.12 | 0.04 | 1.017 / 1.11 → 1.023 / 1.31 |

**Reading.**
- With the rebuilt profiles, Hybrid already benchmarks nearly every shape on L40S and H100. 5h mostly adds more diverse candidates, and on the small-M pools that doesn't help: slightly worse geomean, and a worse max in fp8.
- On H100, 5h does add the good fp8 tile (128×256×128) at M=512. It changes nothing at M ≥ 2048, where every tile fills the GPU, and that is where most fp8 failures are. So **5h aims at the clock effect, while H100's fp8 problem is something else** (section 2).
- **Verdict: 5h fails criterion 2 on Ada bf16, so by the registered rule it is not adopted.** Its absolute cost is still low (0.11× stock).
- Criterion 1 (the Ada regression run) and criteria 3–4 (L40S and H100 runs) will still be measured, for information. The Ada run is in `eval/r7_launch_ada.sh`.

## 5. fp8 M=512 diagnosis; no fix adopted
- **Ada (seen data):**
  - The failing picks are small tiles that fill the GPU (64×64×128, 640 tiles), and the model predicts them correctly.
  - The model over-predicts the good big tile (128×256×128, 80 tiles on 142 SMs) by 1.54×. It was calibrated at 1065 MHz at the power cap, but runs at 1635 MHz when it leaves SMs idle, and 1635/1065 = 1.54.
  - So eff bakes in the power-capped clock. It is not wave quantization alone, not the L2 term, and not missing tiles.
- **H100:** see section 2. That looks like a different mechanism (a kernel mismatch at large tiles).
- **No fix adopted.** Amendment 7 part B puts a ranking-level clock correction explicitly out of scope this round: it would need a clock/power model fitted on calibration shapes under the sustained protocol, plus a fresh held-out set. The full-pool timing (M=512, qkv with o/down as controls, both models) is scripted (`eval/r7_pool_m512.py`) and waits for NVML.

## 6. TMA and ncu
- **TMA:** torch 2.6 has a persistent TMA template only for fp8 `_scaled_mm` (SM ≥ 90; `ENABLE_PERSISTENT_TMA_MATMUL=1`). When on, it *replaces* the normal template, so `inductor.enable(tma=True)` now patches that path too, and `run_eval.py --tma` turns it on (H100 extra run H4 in the kit). bf16 TMA first appears in torch 2.7.0.
- **ncu:** still `ERR_NVGPUCTRPERM`; the counters are not enabled.

## 7. Table for the slides (all measured; in-run first-call tuning ratios)
| GPU | dtype | data | Model | Model+cap | Model top5 | Hybrid | vs Inductor autotune (Triton) | tuning vs stock: Model, Model+cap, Model top5, Hybrid |
|---|---|---|---|---|---|---|---|---|
| RTX 6000 Ada | bf16 | held-out | 0.950 / 1.06 | 0.950 / 1.06 | 0.942 / 1.06 | 0.950 / 1.06 | pending | 0.058, 0.015, 0.261, 0.042 |
| RTX 6000 Ada | fp8 | held-out | 1.116 / 1.71 | 1.080 / 1.51 | 1.018 / 1.36 | 1.026 / 1.37 | pending | 0.017, 0.003, 0.082, 0.018 |
| L40S | bf16 | seen shapes, new GPU | 1.001 / 1.50 | 1.001 / 1.50 | 0.986 / 1.12 | 0.985 / 1.07 | pending | 0.087, 0.020, 0.257, 0.068 |
| L40S | fp8 | seen shapes, new GPU | 1.207 / 7.59 | 1.037 / 1.48 | 1.008 / 1.28 | 0.996 / 1.28 | pending | 0.024, 0.005, 0.089, 0.027 |
| H100 PCIe | bf16 | seen shapes, new GPU (diagnosed) | 1.194 / 2.59 | 1.180 / 2.59 | 1.080 / 1.26 | 1.065 / 1.26 | pending | 0.052, 0.015, 0.232, 0.040 |
| H100 PCIe | fp8 | seen shapes, new GPU (diagnosed) | 1.671 / 3.48 | 1.575 / 2.75 | 1.330 / 2.12 | 1.359 / 2.42 | pending | 0.012, 0.004, 0.078, 0.014 |

How to read the table:
- Cells are runtime geomean / worst shape vs Inductor autotune (lower is better).
- Ada = Mistral NeMo 12B + Phi-3 medium (round 6, held out when run). L40S = Llama 3 8B, Qwen 2.5 7B, Llama 3 70B TP=8. H100 = Llama 3 8B, Qwen 2.5 7B.
- bf16 includes the M=1 rows, where every Inductor method ties.
- The tuning columns are first calls inside the evaluation process, measured the same way for every method. Fresh-process first calls are higher for every method: Ada Model 0.36× bf16 and 0.095× fp8 (REPORT_5).
- "Pending" columns fill in from the Ada post-reboot run and Dongyoon's reruns.
- File: `results/r7/slide_table.md`.

## 8. Recommendation and headline
- **Default: Hybrid** (5d cap + 5e floor + benchmark up to 5 distinct tiles when unsure). It is best or tied-best on Ada and L40S in both dtypes, at about 2–7% of stock tuning time in-run. Hybrid strict is not adopted (section 4).
- **On H100, recommend Inductor autotune**, i.e. don't use ours, until the kernel check and the rerun are back. Hybrid is 1.07× (bf16) and 1.36× (fp8) there.
- **Honest headline for Dec 3:** "On Ada-class GPUs (RTX 6000 Ada, L40S), a model-guided selector that benchmarks at most 5 Triton configs matches or beats Inductor's max-autotune on average (geomean 0.95–1.03; worst single shape 1.06–1.37×) at 2–7% of its tuning time. On H100 it does not yet: there it is 7–36% slower than cuBLAS-backed autotuning, mostly because of our selection and a suspected calibration-vs-compiled-kernel mismatch for fp8, not because Triton kernels are inherently slow (the best measured Triton kernel is within 10% of cuBLAS)."

## 9. Other answers
- **The 5e constant (fitted on Ada) on other GPUs** (pool top-1 regret, current → with 5e, M ≤ 32):

  | | bf16 | fp8 |
  |---|---|---|
  | L40S | 1.066 → 1.063 | 1.111 → 1.073 |
  | H100 | 1.163 → 1.034 | 1.108 → 1.158 (worst 1.85 → 2.81) |

  - So the Ada constant helps or is neutral on L40S, helps H100 bf16, and **plausibly hurts H100 fp8 decode**. Inside Hybrid, the benchmark step covers this: H100 fp8 M ≤ 32 Hybrid is 1.23 vs oracle at worst.
  - A per-GPU refit needs the full decode sweep (about 75 min on one GPU), which is over the 20-minute bar, so it is not in the kit.
- **Compile budget (Step 10; offline, predicted except the measured compile constants; `results/r7/compile_budget.json`).**
  - **Kernel counts.** Over the 28 shapes per (model, dtype), Model+cap needs only 6–9 distinct configs. Hybrid needs 21–42 distinct and 75–138 compiles with static shapes (Hybrid strict 25–46 and 96–140); Model top5 needs 140.
  - **Measured compile cost.** An extra candidate costs only 0.22–0.32 s on all three GPUs (Inductor compiles candidates in parallel). The fixed per-GEMM cost is 1.7–3.4 s.
  - **The k-config rule** (at most k configs per model and dtype, chosen greedily by predicted total time):
    - k ≥ 6 costs nothing.
    - k=4 costs 0.1–1.0% of predicted total time (per-shape geomean 1–7%; worst single shape up to 2.15×, at small M, where the total-time objective barely counts). Where the pool covers the choices (L40S/H100, M ≤ 128), the measured geomean is 0.91–1.08.
    - It saves 2–5 kernels, i.e. **about 0.5–1.5 s per model and dtype**, and only if kernels are reused across shapes. **Inductor's static-shape compilation saves nothing**, because every shape compiles its own kernel.
  - Conclusion: compile time is dominated by the fixed per-GEMM cost and by how many candidates Hybrid benchmarks, not by config diversity. Restricting configs pays only in a dynamic-shape or precompiled-table setting.
- **Harness fixes this round.**
  - A stale pick was reported when Inductor skipped the template.
  - Inductor autotune (Triton) reused Inductor autotune's autotune cache.
  - The backend Inductor kept is now recorded per row.

## Files
- **Pre-registration:** `PREREGISTRATION.md` Amendment 7 parts A and B.
- **Code:** `eval/verdicts.py` and `eval/r7_*.py`; `profiles/{h100,l40s}_r7.json` (rebuilt from Dongyoon's raw files).
- **Results:** `results/r7/`.
- **Run kit:** `RUN_DONGYOON.md`.
- **Ada GPU work after the reboot:** `bash eval/r7_launch_ada.sh`.

## 10. Round 7b: Dongyoon's kernel check, and why fp8 spills on H100 (2026-11-28)
**What he measured.**
- L40S: our transcription ("harness") and Inductor's kernel agree within 1–5% for every tile.
- H100 bf16: the harness is 7–11% slower than Inductor's kernel.
- H100 fp8: every harness tile is skipped as "infeasible" (255 registers, 34–62 spills). The Inductor versions run, but slowly.

**(1) Why fp8 spills on sm_90, and why Inductor "doesn't fail".** I compiled both kernels for sm_90 on this machine (Triton 3.2 with its bundled ptxas, target sm_90a), using the same specialization as a real launch, and read registers and stack from the cubins. This reproduces his numbers exactly: harness 128×128×128 w4 s3 uses 255 registers and 216 bytes of stack, i.e. 54 spills, the count he reported.
- **Inductor's own `scaled_mm` kernel spills too.** For that tile it uses 255 registers and 232 bytes of stack. "Doesn't fail" only means Inductor doesn't reject spilling template kernels: it compiles and benchmarks them, which is why they run slowly. Our calibration rejects any kernel with spills (R5-C), so ours shows up as "infeasible".
- **Diff of the two kernels (torch 2.6):**

  | | Inductor `scaled_mm` template | harness `_mm` |
  |---|---|---|
  | K loop | `acc += tl.dot(a, b, out_dtype=fp32)` (`USE_FAST_ACCUM=False`) | `acc += tl.dot(a, b)` |
  | upcasts in the loop | none (`B_PROLOGUE_CAST_TYPE=None` for fp8) | none |
  | scale | `acc *= scale_a * scale_b` once, after the loop | none |
  | sizes / strides | literals baked into the kernel | runtime arguments |
  | index hints | `tl.multiple_of` / `tl.max_contiguous` | none |

  The accumulation is the same, and so are the spills.
- **The cause is the accumulation form.** `acc += tl.dot(a, b)` keeps the dot's own fp32 result tile live next to the accumulator. For fp8 on sm_90 (`wgmma`), Triton does not fold this into in-place accumulation; for bf16 it does (bf16 tiles don't spill). This is inferred from the compiled outputs; I didn't read Triton's pass.
  - Per thread this needs 2 × BM·BN/(32·warps) fp32 registers. Every fp8 tile at 128 accumulator values per thread spills, and every tile at 64 doesn't:

    | tile (fp8, sm_90) | accumulator values / thread | registers | spill stack |
    |---|---|---|---|
    | 128×128 w4, 128×256 w8, 256×128 w8, 64×256 w4 | 128 | 255 | 136–248 bytes |
    | 128×128 w8, 64×256 w8, 128×64 w4, 64×128 w4 | 64 | 164–181 | 0 |

  - Rewriting the loop as in-place (`acc = tl.dot(a, b, acc)`, which is Inductor's `USE_FAST_ACCUM=True`) removes the spills in both kernels (0 stack). But on Hopper that is a different numeric (reduced-precision fp8 accumulation across K steps), so I didn't change it: the harness should match what `torch._scaled_mm` runs by default.
  - **The persistent TMA template** (Inductor's code, generated here with our forced 128×128×128 w8 s3 config) compiles for sm_90 with 167 registers and no spills (128 with fast accumulation). `ptxas` rejects it on sm_89, as expected.
- **bf16 (harness 7–11% slower):** the memory instructions are the same (36 16-byte `cp.async`, same `wgmma` count). The visible difference is integer index math: 12 runtime `rem` against 1, because our sizes and strides are runtime arguments while Inductor's are literals. That is plausibly the cost, but not proven.
- **An inconsistency in Dongyoon's files, unresolved.** His round-6 H100 calibration recorded these same fp8 tiles with fewer registers and no spills: 128×128×128 w4 s3 at 201 registers (vs 255 + 54 spills now), 128×256×128 w8 s2 at 183, 64×64×128 at 72 (vs 96). His kernel check matches what Triton 3.2 produces here. **So his calibration was almost certainly compiled by a different compiler (Triton or ptxas) than his kernel check, and probably than his round-6 evaluation.** That would also explain section 2's finding that fp8 picks ran 2.2× slower than predicted: the eff came from non-spilling kernels, the runs used spilling ones. **We need the `env.txt` for both runs**, and the Triton version used for the round-6 calibration, if he can recover it.
- **Also new:** on sm_90 a compiled tile can use more shared memory than our pre-compile estimate (sm_89 allocates stages − 1 pipeline buffers, Amendment 1; on sm_90 some 99 KiB-estimate tiles compiled at 144 KiB). 20–22 bf16 tiles per layout in his calibration were rejected at the old fixed 99 KiB limit. With the per-arch limit (227 KiB) they are now feasible.

**(2) Fix.** `lala_triton/inductor_kernel.py` compiles **Inductor's own template** through real Inductor, with its config list forced to exactly one tile. It reports that kernel's registers, spills and shared memory from Inductor's compiled launcher, and flags GEMMs that Inductor lowers without a template (bf16 M=1). On SM ≥ 90, `_measure.time_cfg` (calibration, decode sweep, the oracle screen) and `run_eval`'s oracle and tritonBLAS-style launches use it; `LALA_TRITON_KERNEL=harness|inductor` overrides. On Ada nothing changes:
- `kernels.py` is byte-identical, with its hash pinned in a test;
- a test checks that the sm_89 path calls exactly the same launches and applies the same feasibility rule;
- the three profiles rebuilt from raw files are identical in eff, occupancy, latency, L2 and clock (they only gain `coverage` and `timing_kernel` metadata);
- on Ada, Inductor's kernel and the harness give bit-identical outputs for fp8 and bf16.

**(3) Kernel check.** It now times spilling kernels anyway, reports registers, spills, SMEM and the calibration-feasibility verdict for both kernels, and has `--tma` (an `inductor+tma` row per fp8 tile, with `template_is_tma`, so a fallback to the normal template is visible). `eval/r7_kernel_check_verdict.py` turns the CSV into PASS/FAIL for the fp8 reruns:
1. every Inductor kernel is within the pre-registered error tolerance;
2. for each fp8 shape, the fastest non-spilling tile is within 1.10× of the fastest tile.

**(4) Calibration coverage.** Every skipped tile is now logged with its reason (`runs/calib_<name>_skipped_*.csv`), and the profile stores per-family coverage:

| GPU (round-6 calibration) | fp8 tiles timed / grid | fp8 tried | fp8 skipped (reason) |
|---|---|---|---|
| RTX 6000 Ada | 383 / 449 | 449 | 66 spills |
| L40S | 383 / 449 | 449 | 66 spills |
| H100 | **276 / 451** | **333** (eff stage stopped) | 48 spills, 9 over the old 99 KiB limit |

For H100 bf16: 331 / 412 and 335 / 412 timed, with 55–57 spills and 20–22 over the old 99 KiB limit per layout.

**What this means.**
- On H100, fp8 tiles with 128 accumulator values per thread spill in *every* Triton GEMM kernel this torch/Triton version produces for `_scaled_mm`'s default precision. That includes the large tiles that the tritonBLAS-style baseline and Inductor time as fastest.
- The pre-registered no-spill rule therefore removes the large fp8 tiles from our search space on H100. Whether to admit spilling tiles is a decision for you. It needs an amendment to R5-C. The H1 verdict will show whether those tiles are actually the fast ones (criterion 2).
- The H100 bf16 and fp8 results in sections 2–7 used a calibration whose fp8 kernels were not the ones that ran. Treat the H100 fp8 diagnosis as superseded by this section, pending the env check.

**Decision (Amendment 7c, 2026-11-28, before any new H100 data).**
- On SM ≥ 90, spilling tiles are feasible for calibration, selection and the oracle; profiles record n_regs, n_spills and shared per tile.
- Ada and L40S keep R5-C, so the L40S held-out run is unaffected.
- Kernel-check criterion 2 is now information only. The fp8 reruns are gated on correctness (criterion 1) alone.
