# Round 7 run kit (H100 and L40S)

Run the commands in order, from the repo root. Each long job runs under `nohup` and writes a log to `logs/r7/`. Every job is resumable: if one stops, run the same command again and it skips finished rows. Times are estimates for one GPU. If you have two GPUs, the notes say how to split.

## 0. Both GPUs: update and record the environment (2 min)
```bash
git checkout main && git pull
pip install -e . --no-deps
python3 -m pytest -p no:anyio tests -q                         # expect 201 passed, no GPU needed
G=H100      # on the L40S machine: G=L40S
mkdir -p results/$G logs/r7
python3 - <<'EOF' | tee results/$G/env.txt
import torch, triton, subprocess, platform
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| triton', triton.__version__, '| python', platform.python_version())
p = torch.cuda.get_device_properties(0)
print('gpu', p.name, '| cc', torch.cuda.get_device_capability(0), '| SMs', p.multi_processor_count, '| L2 MiB', p.L2_cache_size / 2**20)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,power.limit,clocks.max.sm,clocks.max.mem', '--format=csv'], capture_output=True, text=True).stdout)
EOF
```
**H100 machine only, one more question.** If you still know them, please add the **torch, Triton and ptxas versions used for your round-6 H100 calibration** (`runs/calib_h100_*`, about Nov 22–24) to `results/H100/env.txt`, plus how you know (pip history, the venv you used, a log). That calibration recorded large fp8 tiles with no register spills, which today's torch 2.6 / Triton 3.2 cannot reproduce (REPORT_7 section 10). If you don't know, write "unknown".
```bash
echo "round-6 calibration env: torch=?, triton=?, ptxas=? (source: ?)" >> results/H100/env.txt     # edit the ? before running
```

## H100
**What changed after your kernel check (round 7b).** Your fp8 "infeasible" tiles are real, but not specific to our kernel. On sm_90 Inductor's own fp8 template spills exactly the same way, because `_scaled_mm`'s default (`use_fast_accum=False`) is written as `acc += tl.dot(a, b)`, which keeps a second fp32 tile live. Inductor just doesn't reject spilling kernels. See REPORT_7, section 10. Two changes on SM >= 90:
- calibration, the oracle and the tritonBLAS-style launch now time **Inductor's own compiled kernel** for each config, not our transcription;
- **spilling tiles are now feasible** (Amendment 7c): they are timed like any other tile, can be picked, and are in the oracle pool. The profile records registers and spills per tile.

Nothing changes on the L40S. The order below is fixed: kernel check, then calibration, then bf16 reruns, then fp8 reruns **only if the check passes**.

**H1. Kernel check with the TMA template, and its verdict (about 25 min).** Use the new output file name: the old `r7_kernel_check.csv` has different columns.
```bash
nohup python3 eval/r7_kernel_check.py --gpu 0 --tma --profile profiles/h100_r7.json --out results/H100/r7b_kernel_check.csv > logs/r7/h100_kernel_check_b.log 2>&1 &
# when the log says "kernel check done":
python3 eval/r7_kernel_check_verdict.py results/H100/r7b_kernel_check.csv | tee results/H100/r7b_kernel_check_verdict.txt
```
The verdict is PASS when every Inductor kernel matches cuBLAS within the pre-registered tolerance (fp8 5e-2, bf16 1e-2). The verdict also prints, as information only, how much slower the fastest non-spilling fp8 tile is than the fastest tile overall. If it says FAIL, run H2 and H3 but **not H4 or H5**, and send everything back.

**H2. Recalibrate (about 2–3 h; it now compiles every tile through Inductor).** Run it after H1, on the same GPU. The name `h100_r7c` is new on purpose: do not resume an earlier `h100_r7b` calibration, which timed a different kernel.
```bash
nohup python3 -m lala_triton.calibrate --out profiles/h100_r7c.json --gpu 0 --shard 0/1 > logs/r7/h100_calib_c.log 2>&1 &
# when the log says "calibration shard done":
python3 -m lala_triton.calibrate --out profiles/h100_r7c.json --shard 0/1 --build-only --l2-eff-from-knee 2>&1 | tee logs/r7/h100_build_c.log
python3 -c "import json; p=json.load(open('profiles/h100_r7c.json')); print(p['timing_kernel'], p['peak_source'][:40], p['clock']); [print(k, v) for k, v in p['coverage'].items()]"
```
The last line should print `inductor`, the H100 PCIe peak, a `clock` entry with H > 1, and per-family coverage. Every skipped tile and its reason is in `runs/calib_h100_r7c_skipped_0of1.csv`. Spilling tiles are now timed, not skipped. Expect coverage to show many fp8 tiles under `timed_with_spills` (those with 128 accumulator values per thread, e.g. 128x128 with 4 warps, 128x256 with 8 warps). That is expected. If coverage shows `not_tried` > 0, rerun the calibrate command: it resumes.

**H3. bf16 reruns, Llama 3 8B and Qwen 2.5 7B (about 3–4 h per model).**
```bash
M_ALL=ind_auto,ind_triton,cublas,ours1,ours1pc,ours5d,ours_auto,ours_auto_h,tritonblas,oracle
nohup bash -c "
python3 eval/run_eval.py --profile profiles/h100_r7c.json --models llama3-8b  --dtypes bf16 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_bf16_llama3-8b  --out results/H100 --gpu 0 &&
python3 eval/run_eval.py --profile profiles/h100_r7c.json --models qwen2.5-7b --dtypes bf16 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_bf16_qwen2.5-7b --out results/H100 --gpu 0
" > logs/r7/h100_bf16.log 2>&1 &
```
With a second GPU, run the Qwen command separately with `--gpu 1`.

**H4. fp8 reruns, ONLY if H1 printed `VERDICT: PASS` (about 3–4 h per model).**
```bash
M_ALL=ind_auto,ind_triton,cublas,ours1,ours1pc,ours5d,ours_auto,ours_auto_h,tritonblas,oracle
grep -q "VERDICT: PASS" results/H100/r7b_kernel_check_verdict.txt && nohup bash -c "
python3 eval/run_eval.py --profile profiles/h100_r7c.json --models llama3-8b  --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_fp8_llama3-8b  --out results/H100 --gpu 0 &&
python3 eval/run_eval.py --profile profiles/h100_r7c.json --models qwen2.5-7b --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_fp8_qwen2.5-7b --out results/H100 --gpu 0
" > logs/r7/h100_fp8.log 2>&1 &
```

**H5. Extra run, also only if H1 passed: Inductor's persistent TMA template on (fp8 only, about 1–2 h per model).**
```bash
grep -q "VERDICT: PASS" results/H100/r7b_kernel_check_verdict.txt && nohup bash -c "
python3 eval/run_eval.py --tma --profile profiles/h100_r7c.json --models llama3-8b  --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods ind_auto,ind_triton,ours1pc,ours5d,ours_auto,ours_auto_h --tag r7_h100_tma_llama3-8b  --out results/H100 --gpu 0 &&
python3 eval/run_eval.py --tma --profile profiles/h100_r7c.json --models qwen2.5-7b --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods ind_auto,ind_triton,ours1pc,ours5d,ours_auto,ours_auto_h --tag r7_h100_tma_qwen2.5-7b --out results/H100 --gpu 0
" > logs/r7/h100_tma.log 2>&1 &
```

**Send back** (H100 total: about 9–11 h with fp8, 5–6 h without):
```bash
zip -r r7_H100.zip results/H100 profiles/h100_r7c.json runs/calib_h100_r7c_* logs/r7
```

## L40S: the pre-registered held-out test
The L40S run on **Gemma 2 9B, Mistral NeMo 12B and Phi-3 medium** is the held-out test. Its rules are pre-registered in `PREREGISTRATION.md`: Amendments 5e/5f/5g for Hybrid (`ours_auto`) and Amendment 7 part B, criterion 3, for Hybrid strict (`ours_auto_h`). None of these models has been run on an L40S. Please run them exactly as written, and do not look at intermediate results to change anything. No recalibration is needed: `profiles/l40s_r7.json` in the repo was rebuilt from your round-6 calibration files.

**L1. Kernel equivalence check (already done in round 7; skip unless asked). The L40S keeps our transcription kernel (it matched Inductor within 1–5%).**
```bash
nohup python3 eval/r7_kernel_check.py --gpu 0 --profile profiles/l40s_r7.json --out results/L40S/r7_kernel_check.csv > logs/r7/l40s_kernel_check.log 2>&1 &
```

**L2. Held-out models with every method (about 4.5 h per model, about 13.5 h for all three on one GPU).**
```bash
M_ALL=ind_auto,ind_triton,cublas,ours1,ours1pc,ours5d,ours_auto,ours_auto_h,tritonblas,oracle
nohup python3 eval/run_eval.py --profile profiles/l40s_r7.json --models gemma2-9b,mistral-nemo-12b,phi3-medium --dtypes bf16,fp8 --ms 1,8,32,128,512,2048,8192 \
  --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_l40s_heldout_s0 --out results/L40S --gpu 0 > logs/r7/l40s_heldout_s0.log 2>&1 &
```
With two GPUs, use `--shard 0/2 --tag r7_l40s_heldout_s0 --gpu 0` and `--shard 1/2 --tag r7_l40s_heldout_s1 --gpu 1` (log `..._s1.log`). That takes about 7 h.

**Send back:**
```bash
zip -r r7_L40S.zip results/L40S logs/r7
```

## Notes
- The 5e floor inside Hybrid uses the constant fitted on the RTX 6000 Ada. Refitting it per GPU needs the full decode sweep (about 75 min on one GPU), so it is not in this kit.
- Method names in the CSVs, and the names used in the reports: `ours1` Model, `ours1pc` Model+cap, `ours5d` Model top5, `ours_auto` Hybrid, `ours_auto_h` Hybrid strict, `ind_auto` Inductor autotune, `ind_triton` Inductor autotune (Triton), `cublas` cuBLAS, `tritonblas` tritonBLAS-style, `oracle` restricted oracle.
- If a job prints `has a different header (older harness?)`, a CSV with that tag already exists from an older version. Use a new `--tag`.
