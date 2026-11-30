# Project Nexar — 50-Clip Controlled Ablation Summary

| System | F1 | Prec | Recall | FAR | ROC-AUC | AP | Brier | Alert MAE | Event MAE | mTTA (TP) | Early-Exit | Cost/100 (₹) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: Edge Scout Only** | 0.690 | 0.606 | 0.800 | 0.520 | 0.712 | 0.647 | 0.248 | 6.46s | 5.89s | 3.95s | 34.0% | ₹0.00 |
| **Baseline L: Edge + Bonsai-2 4B (Local)** | 0.585 | 0.750 | 0.480 | 0.160 | 0.658 | 0.693 | 0.280 | 9.72s | 11.18s | 8.44s | 34.0% | ₹0.00 |
| **Baseline B: Uniform-6 Cloud VLM** | 0.312 | 0.714 | 0.200 | 0.080 | 0.710 | 0.694 | 0.313 | 4.90s | 8.57s | 0.84s | 0.0% | ₹7.37 |
| **Baseline B2: Edge + Single-Pass Qwen3.8** | 0.750 | 0.783 | 0.720 | 0.200 | 0.786 | 0.720 | 0.194 | 4.92s | 4.79s | 4.26s | 34.0% | ₹7.93 |
| **Full Swarm (Ours)** | 0.696 | 0.762 | 0.640 | 0.200 | 0.794 | 0.821 | 0.211 | 3.54s | 3.28s | 2.61s | 34.0% | ₹31.96 |

## Active-Vision & Cross-Family Critic Flip Audit
- Escalated clips audited: **33**
- Clips invoking Active Vision (`crop_and_zoom` / `expand_temporal`): **24** (72.7%)
- Total Analyst -> Judge flips: **2** (Helpful: **0**, Harmful: **2**, Net Gain: **-2** clips)

## Edge Scout Threshold Sweep (50 Clips)
| Threshold (τ) | Escalated | Edge Recall | Edge FAR | Offline Early-Exit |
| :---: | :---: | :---: | :---: | :---: |
| 1.8 | 44/50 | 96.0% | 80.0% | 12.0% |
| 2.0 | 43/50 | 96.0% | 76.0% | 14.0% |
| 2.2 | 38/50 | 92.0% | 60.0% | 24.0% |
| 2.4 | 36/50 | 88.0% | 56.0% | 28.0% |
| 2.6 | 33/50 | 80.0% | 52.0% | 34.0% |
| 2.8 | 33/50 | 80.0% | 52.0% | 34.0% |
| 3.0 | 33/50 | 80.0% | 52.0% | 34.0% |
| 3.2 | 32/50 | 80.0% | 48.0% | 36.0% |
| 3.5 | 29/50 | 76.0% | 40.0% | 42.0% |
| 4.0 | 24/50 | 68.0% | 28.0% | 52.0% |
| 4.5 | 18/50 | 48.0% | 24.0% | 64.0% |
