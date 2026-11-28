# Round 7 run kit (H100 and L40S)

Run the commands in order, from the repo root. Each long job runs under `nohup` and writes a log to `logs/r7/`. Every job is resumable: if one stops, run the same command again and it skips finished rows. Times are estimates for one GPU. If you have two GPUs, the notes say how to split.

## 0. Both GPUs: update and record the environment (2 min)
```bash
git fetch && git checkout r7 && git pull
pip install -e . --no-deps
python3 -m pytest -p no:anyio tests -q                         # expect 193 passed, no GPU needed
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

## H100

**H1. Kernel equivalence check (about 10 min).** This times the same tiles through our calibration kernel and through Inductor's own kernel, and checks both against cuBLAS. It tests the main hypothesis from your round-6 data (REPORT_7, Step 3).
```bash
nohup python3 eval/r7_kernel_check.py --gpu 0 --profile profiles/h100_r7.json --out results/H100/r7_kernel_check.csv > logs/r7/h100_kernel_check.log 2>&1 &
```

**H2. Recalibrate with the new grid, the datasheet peak, H100 SM limits, and L2 from the knee (about 90 min).** Run it after H1 finishes, on the same GPU.
```bash
nohup python3 -m lala_triton.calibrate --out profiles/h100_r7b.json --gpu 0 --shard 0/1 > logs/r7/h100_calib.log 2>&1 &
# when the log says "calibration shard done":
python3 -m lala_triton.calibrate --out profiles/h100_r7b.json --shard 0/1 --build-only --l2-eff-from-knee
python3 -c "import json; p=json.load(open('profiles/h100_r7b.json')); print(p['peak_source']); print(p['l2_eff_source']); print(p['clock']); print({k: len(v) for k, v in p['eff'].items()})"
```
The last line should print the H100 PCIe datasheet peak, a timing-knee L2 source, and a `clock` entry with H > 1. The tile counts should be about 330 for each bf16 layout and about 370 for fp8. In round 6, fp8 had only 276, because the fp8 eff stage stopped after 333 of its 449 tiles. If fp8 comes out low again, rerun the calibrate command: it resumes where it stopped.

**H3. Rerun Llama 3 8B and Qwen 2.5 7B with every method (about 4.5 h per model).**
```bash
M_ALL=ind_auto,ind_triton,cublas,ours1,ours1pc,ours5d,ours_auto,ours_auto_h,tritonblas,oracle
nohup bash -c "
python3 eval/run_eval.py --profile profiles/h100_r7b.json --models llama3-8b  --dtypes bf16,fp8 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_llama3-8b  --out results/H100 --gpu 0 &&
python3 eval/run_eval.py --profile profiles/h100_r7b.json --models qwen2.5-7b --dtypes bf16,fp8 --ms 1,8,32,128,512,2048,8192 --methods $M_ALL --oracle-ms 1,8,32,128 --tag r7_h100_qwen2.5-7b --out results/H100 --gpu 0
" > logs/r7/h100_runs.log 2>&1 &
```
With a second GPU, run the Qwen command separately with `--gpu 1`, at the same time as Llama.

**H4. Extra run: Inductor's persistent TMA template on (fp8 only, about 1 h per model).** In torch 2.6 this template exists only for fp8, and only on SM ≥ 90.
```bash
nohup bash -c "
python3 eval/run_eval.py --tma --profile profiles/h100_r7b.json --models llama3-8b  --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods ind_auto,ind_triton,ours1pc,ours5d,ours_auto,ours_auto_h --tag r7_h100_tma_llama3-8b  --out results/H100 --gpu 0 &&
python3 eval/run_eval.py --tma --profile profiles/h100_r7b.json --models qwen2.5-7b --dtypes fp8 --ms 1,8,32,128,512,2048,8192 --methods ind_auto,ind_triton,ours1pc,ours5d,ours_auto,ours_auto_h --tag r7_h100_tma_qwen2.5-7b --out results/H100 --gpu 0
" > logs/r7/h100_tma.log 2>&1 &
```

**Send back** (H100 total: about 12 h on one GPU):
```bash
zip -r r7_H100.zip results/H100 profiles/h100_r7b.json runs/calib_h100_r7b_* logs/r7
```

## L40S: the pre-registered held-out test
The L40S run on **Gemma 2 9B, Mistral NeMo 12B and Phi-3 medium** is the held-out test. Its rules are pre-registered in `PREREGISTRATION.md`: Amendments 5e/5f/5g for Hybrid (`ours_auto`) and Amendment 7 part B, criterion 3, for Hybrid strict (`ours_auto_h`). None of these models has been run on an L40S. Please run them exactly as written, and do not look at intermediate results to change anything. No recalibration is needed: `profiles/l40s_r7.json` in the repo was rebuilt from your round-6 calibration files.

**L1. Kernel equivalence check (about 10 min; a control for the H100 check).**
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
