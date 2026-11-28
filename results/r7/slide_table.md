| GPU | dtype | data | Model vs Inductor autotune (geomean / worst) | Model+cap vs Inductor autotune (geomean / worst) | Model top5 vs Inductor autotune (geomean / worst) | Hybrid vs Inductor autotune (geomean / worst) | vs Inductor autotune (Triton) | tuning time vs stock: Model, Model+cap, Model top5, Hybrid |
|---|---|---|---|---|---|---|---|---|
| RTX 6000 Ada | bf16 | HELD-OUT | 0.950 / 1.06 | 0.950 / 1.06 | 0.942 / 1.06 | 0.950 / 1.06 | pending | 0.058, 0.015, 0.261, 0.042 |
| RTX 6000 Ada | fp8 | HELD-OUT | 1.116 / 1.71 | 1.080 / 1.51 | 1.018 / 1.36 | 1.026 / 1.37 | pending | 0.017, 0.003, 0.082, 0.018 |
| L40S | bf16 | SEEN shapes, new GPU | 1.001 / 1.50 | 1.001 / 1.50 | 0.986 / 1.12 | 0.985 / 1.07 | pending | 0.087, 0.020, 0.257, 0.068 |
| L40S | fp8 | SEEN shapes, new GPU | 1.207 / 7.59 | 1.037 / 1.48 | 1.008 / 1.28 | 0.996 / 1.28 | pending | 0.024, 0.005, 0.089, 0.027 |
| H100 PCIe | bf16 | SEEN shapes, new GPU, DIAGNOSED in round 7 | 1.194 / 2.59 | 1.180 / 2.59 | 1.080 / 1.26 | 1.065 / 1.26 | pending | 0.052, 0.015, 0.232, 0.040 |
| H100 PCIe | fp8 | SEEN shapes, new GPU, DIAGNOSED in round 7 | 1.671 / 3.48 | 1.575 / 2.75 | 1.330 / 2.12 | 1.359 / 2.42 | pending | 0.012, 0.004, 0.078, 0.014 |

Data: RTX 6000 Ada: HELD-OUT (Mistral NeMo 12B + Phi-3 medium, round 6; rules registered before the run); L40S: SEEN shapes, new GPU (Llama 3 8B, Qwen 2.5 7B, Llama 3 70B TP=8; Dongyoon round 6); H100 PCIe: SEEN shapes, new GPU, DIAGNOSED in round 7 (Llama 3 8B, Qwen 2.5 7B; Dongyoon round 6)
