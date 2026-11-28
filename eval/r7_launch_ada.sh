#!/usr/bin/env bash
# Round 7: launch the GPU work that waited for the NVML fix, on both RTX 6000 Ada GPUs.   bash eval/r7_launch_ada.sh
#   GPU i: (1) Step 4 regression, Llama 3 8B + Qwen 2.5 7B, ind_auto / ind_triton / ours_auto (5g) / ours_auto_h (5h), 3 interleaved reps, shard i/2 (~1.5 h)
#          (2) Step 5 full-pool timing, fp8 M=512, qkv/o/down of both models, shard i/2 (~45 min)
#          (3) kernel-equivalence check on GPU 0 only (~10 min; Ada control for the H100 check)
# Logs: logs/r7/*.log. Results: results/r7/. Caches it creates (.cache_r7/) are deleted at the end. Resumable: rerunning skips finished rows.
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi > /dev/null 2>&1 || { echo "nvidia-smi fails (NVML / driver mismatch?). Not starting."; (nvidia-smi 2>&1 | head -3) || true; exit 1; }
python3 -c "import pynvml; pynvml.nvmlInit(); print('NVML ok:', pynvml.nvmlDeviceGetCount(), 'GPUs')" || { echo "NVML init fails. Not starting."; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
quota -s | tail -1
avail_mb=$(quota -s | tail -1 | awk '{l=$3; u=$2; gsub("M","",l); gsub("M","",u); print l-u}')
if [ "${avail_mb:-0}" -lt 3000 ] 2>/dev/null; then echo "Less than 3 GB of quota left (${avail_mb} MB). Free space first."; exit 1; fi
mkdir -p logs/r7 results/r7 .cache_r7
export TRITON_CACHE_DIR=$PWD/.cache_r7/triton TORCHINDUCTOR_CACHE_DIR=$PWD/.cache_r7/inductor
for i in 0 1; do
  nohup bash -c "
    python3 eval/run_eval.py --profile profiles/rtx6000ada.json --models llama3-8b,qwen2.5-7b --dtypes bf16,fp8 --ms 1,8,32,128,512,2048,8192 \
      --methods ind_auto,ind_triton,ours_auto,ours_auto_h --tag r7_ada_5h_s$i --out results/r7 --gpu $i --shard $i/2 &&
    python3 eval/r7_pool_m512.py --gpu $i --shard $i/2 --out results/r7/pool_m512_ada_s$i.csv &&
    if [ $i = 0 ]; then python3 eval/r7_kernel_check.py --gpu 0 --out results/r7/kernel_check_ada.csv; fi
    echo GPU$i ALL DONE" > logs/r7/ada_gpu$i.log 2>&1 &
  echo "GPU $i started (pid $!), log logs/r7/ada_gpu$i.log"
done
nohup bash -c "while pgrep -f 'r7_ada_5h_s|r7_pool_m512|r7_kernel_check' > /dev/null; do sleep 60; done; rm -rf $PWD/.cache_r7; echo caches removed" > logs/r7/ada_cleanup.log 2>&1 &
echo "When both logs say ALL DONE: python3 eval/analyze_5d.py r7_ada_5h --dir results/r7   (5h criterion 1)"
