# 🚘 Project Nexar: Hybrid Edge–Cloud Multi-Agent Dashcam Triage

**A Training-Free, Active-Vision LangGraph Swarm for Long-Video Collision & Near-Miss Anticipation**

[![Benchmark](https://img.shields.io/badge/Benchmark-Nexar%20CVPRW%202025-0f766e)](https://huggingface.co/datasets/empiricearth/nexar_collision_prediction)
[![Edge Envelope](https://img.shields.io/badge/Edge%20Budget-%3C4GB%20VRAM%20%7C%20%3C8GB%20RAM-1e293b)](#architecture)
[![Orchestration](https://img.shields.io/badge/Orchestration-LangGraph%20Cyclic%20Swarm-3730a3)](#architecture)
[![Training](https://img.shields.io/badge/Paradigm-100%25%20Training--Free-b45309)](#key-research-findings)

> 📄 **Full Research Dossier:** Read the complete technical report (Tickets 1–4, mathematical formulations, iterative run logs, and forensic error analysis) in [`docs/Project_Nexar_Master_Technical_Report.pdf`](docs/Project_Nexar_Master_Technical_Report.pdf).

---

## 1. Overview & Motivation

Commercial fleets, ADAS teams, and automotive insurers process massive volumes of 40-second egocentric dashcam clips where routine driving dominates, yet collisions and near-misses unfold within **2–4 seconds**. Existing triage pipelines fail at two extremes:

- **Edge-Only Vision Detectors** suffer from prohibitive false-alarm rates (**52.0% FAR** in our benchmark) under sun glare, night reflections, and dense urban traffic.
- **Naive Cloud VLMs** viewing uniformly sampled frames waste API tokens on uneventful driving and leave ~7-second blind gaps, collapsing to **0.200 Recall / 0.312 F1**.

**Project Nexar** resolves this trade-off with a **two-tier ("Fast / Slow") training-free architecture**:
1. **Fast Path (Local Edge Scout — GTX 1050 Ti, ₹0.00):** Streams 40s `.mp4` clips lazily at 5 FPS (~3× real-time) using `YOLO11n + ByteTrack` (with automatic low-light LAB-CLAHE) and RANSAC ego-motion-compensated Farneback optical flow. Routine clips exit offline (**34.0% early-exit rate at ₹0.00**); suspicious windows are compressed into a single **2×3 Set-of-Mark (SoM) contact sheet**.
2. **Slow Path (Cross-Family LangGraph Swarm):** Routes escalated sheets across three independent model families—**Lead Analyst** (`qwen/qwen3.8-flash`), **De-Anchored Adversarial Critic** (`google/gemini-3.5-flash-lite`), and **Multimodal Visual Judge** (`openai/gpt-5-mini`)—paired with **deterministic ₹0.00 OpenCV Active-Vision tools** (`crop_and_zoom_actor` and `expand_temporal_window`).

---

## 2. Architecture

```text
40s Dashcam .mp4 (Lazy OpenCV Seek, Flat RAM)
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│  FAST PATH: Local Edge Scout (YOLO11n + ByteTrack + RANSAC) │
│  • Actor Looming + Lateral Intrusion + Corridor Invasion    │
│  • Ego-Compensated Residual Flow + Ego-Jerk (Median/MAD z)  │
└──────────────────┬──────────────────────────┬───────────────┘
       peak < 2.8  │                          │ peak ≥ 2.8
       (34% clips) ▼                          ▼ (66% clips)
        [EARLY_EXIT_NORMAL]          2×3 Set-of-Mark Contact Sheet
             (₹0.00)                          │
                                              ▼
                       ┌──────────────────────────────────────┐
                       │  Lead Analyst (qwen/qwen3.8-flash)   │
                       └──────────────────┬───────────────────┘
                                          │
                           [Physics & Uncertainty Gate]
                           (conf < 0.75 OR ego_jerk_z < 1.0)
                                 ┌────────┴────────┐
                                 ▼                 │
                    ┌─────────────────────────┐    │
                    │  Active-Vision OpenCV   │    │
                    │  crop_and_zoom / scrub  │    │
                    │  (₹0.00, Night CLAHE)   │    │
                    └────────────┬────────────┘    │
                                 └────────┬────────┘
                                          ▼
                       ┌──────────────────────────────────────┐
                       │  De-Anchored Adversarial Critic      │
                       │  (google/gemini-3.5-flash-lite)      │
                       │  *Narrative withheld on Round 1*     │
                       └──────────────────┬───────────────────┘
                                          │ (bounded max_loops = 2)
                                          ▼
                       ┌──────────────────────────────────────┐
                       │  Visual Judge (openai/gpt-5-mini)    │
                       │  Grounded in Sheet + Active Crops    │
                       └──────────────────┬───────────────────┘
                                          ▼
                           Calibrated FinalVerdict JSON
```

---

## 3. 50-Clip Controlled Ablation Results

Evaluated on **50 stratified Nexar clips** (25 Positive / 25 Negative; 13 Dark, 8 Twilight, 21 Normal, 8 Bright) with **strict post-inference ground-truth isolation** (`eval/ground_truth/nexar_50_gt.json` is never accessed during inference). Total cloud spend for the entire 50-clip benchmark (Full Swarm + Uniform-6) was **₹19.67**.

| System | F1 | Prec | Recall | FAR | ROC-AUC | AP | Brier | Alert MAE | Event MAE | mTTA (TP) | Early-Exit | Cost / 100 Clips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A:** Edge Scout Only | 0.690 | 0.606 | 0.800 | 0.520 | 0.712 | 0.647 | 0.248 | 6.46s | 5.89s | 3.95s | 34.0% | ₹0.00 |
| **Baseline L:** Edge + `bonsai-2:4b` (Local) | 0.585 | 0.750 | 0.480 | 0.160 | 0.658 | 0.693 | 0.280 | 9.72s | 11.18s | 8.44s | 34.0% | ₹0.00 |
| **Baseline B:** Uniform-6 Cloud VLM | 0.312 | 0.714 | 0.200 | 0.080 | 0.710 | 0.694 | 0.313 | 4.90s | 8.57s | 0.84s | 0.0% | ₹7.37 |
| **Baseline B2:** Edge + Single-Pass `Qwen3.8` | **0.750** | **0.783** | 0.720 | 0.200 | 0.786 | 0.720 | **0.194** | 4.92s | 4.79s | 4.26s | 34.0% | ₹7.93 |
| **Full Swarm (Ours)** | 0.696 | 0.762 | 0.640 | 0.200 | **0.794** | **0.821** | 0.211 | **3.54s** | **3.28s** | 2.61s | 34.0% | ₹31.96 |

### Benchmark Visualizations

<p align="center">
  <img src="eval/results/figures/fig1_pareto_f1_cost.png" alt="Pareto Frontier: F1 vs Cloud Spend" width="49%" />
  <img src="eval/results/figures/fig3_scout_threshold_sweep.png" alt="Edge Scout Threshold Sweep" width="49%" />
</p>
<p align="center">
  <img src="eval/results/figures/fig2_roc_pr_curves.png" alt="ROC and Precision-Recall Curves" width="98%" />
</p>

---

## 4. Key Research Findings

1. **Edge Localization Beats Uniform Sampling (+140% F1 at Equal Cost):** Pairing `qwen/qwen3.8-flash` with the local Edge Scout (`Baseline B2`, ₹7.93/100 clips) jumped F1 from **0.312 → 0.750**, Recall by **3.6× (0.200 → 0.720)**, and early-warning mTTA by **5× (0.84s → 4.26s)** over naive Uniform-6 sampling (`Baseline B`, ₹7.37/100 clips), while slashing Edge-Only FAR from **52.0% → 20.0%**.
2. **Full Swarm Leads Ranking Precision (+10.1 AP) & Temporal Grounding (-32% Event MAE):** Across all five systems, Full Swarm achieved the highest **Average Precision (0.821)**—maintaining **1.00 precision out to ~32% recall**—the highest **ROC-AUC (0.794)**, and the lowest **Alert MAE (3.54s)** and **Event MAE (3.28s)**.
3. **The "Honest Critic vs. Lucky Analyst" Discovery:** Active vision fired on **24/33 escalated clips (72.7%)** and overturned 2 Analyst hazard claims (`00877` and `00331`). Forensic crop audits proved the Critic and Judge were **100% visually truthful**:
   - On `00877`, Top-1 fired at `t=1.00s` on a YOLO double-box artifact (`[2] truck` and `[1] car` on the same SUV). Single-Pass Qwen hallucinated a merge and got a *lucky clip-level TP*, whereas the zoomed crop exposed the duplicate box. Edge Scout's *Peak #2* at `22.0s` (`ego_jerk ≈ 9.1`) had already detected the real incident.
   - On `00331`, Top-1 fired at `t=5.31s` on clean parallel night traffic (truthfully rejected), while the real crash occurred at *Peak #2* (`15.8s–19.0s`).
4. **Multi-Agent Failure Modes Resolved During Development:** Documented and mitigated *reasoning-token starvation* (`max_tokens` floor + `T_total - T_in` billing capture), *adversarial over-suppression* (resolved by giving the Judge direct visual access), and *Critic sycophancy* (resolved by withholding Analyst prose on Round 1 and adding the physics/uncertainty auto-zoom gate).

---

## 5. Repository Structure

```text
nexar/
├── app.py                              # Ticket 5: 3-Panel Interactive Streamlit Triage Console
├── docs/
│   └── Project_Nexar_Master_Technical_Report.pdf
├── src/
│   ├── data/nexar_sampler.py           # Ticket 1: Stratified HF sampler & zero-leakage GT isolation
│   ├── tools/vision_tools.py           # Ticket 1: Lazy-seek .mp4 reader & post-resize 2×3 SoM sheets
│   ├── agents/scout.py                 # Ticket 2: Local Edge Scout (YOLO11n + ByteTrack + RANSAC)
│   └── swarm/
│       ├── state.py                    # Ticket 3: Pydantic schemas, LangGraph state & INR ledger
│       ├── active_tools.py             # Ticket 3: Deterministic OpenCV zoom & temporal scrub (₹0.00)
│       ├── nodes.py                    # Ticket 3: Analyst, De-Anchored Critic, Tool & Visual Judge
│       └── graph.py                    # Ticket 3: Cyclic LangGraph StateGraph & CLI runner
└── eval/
    ├── run_benchmark.py                # Ticket 4: Checkpointed 50-clip runner (swarm/uniform/bonsai)
    ├── evaluate_benchmark.py           # Ticket 4: External GT evaluator, Flip Audit & Pareto plots
    └── results/
        ├── benchmark_report.json
        ├── benchmark_summary.md
        └── figures/                    # Publication-ready Pareto, ROC/PR & Threshold Sweep PNGs
```

---

## 6. Quickstart & Reproducibility

### Prerequisites
- Python 3.10+, PyTorch (CUDA optional; runs on 4 GB VRAM GTX 1050 Ti), OpenCV, Ultralytics (`yolo11n.pt`), LangGraph, `langchain-openai`, `langchain-ollama`, Streamlit.
- Optional local baseline: [Ollama](https://ollama.com/) with `bonsai-2:4b` (`ollama pull bonsai-2:4b`).
- Cloud gateway env vars:
  ```bash
  export AICREDITS_API_KEY="your_key"
  export AICREDITS_BASE_URL="https://api.aicredits.in/v1"
  export HF_TOKEN="your_hf_token"
  ```

### Step-by-Step Pipeline Execution

```bash
# 1. Curate & download stratified 50-clip Nexar benchmark (locks GT separately)
python src/data/nexar_sampler.py --download_limit 50

# 2. Run local Edge Scout (Fast Path) across all 50 clips (₹0.00)
python -m src.agents.scout --save-plots --out data/workspace_cache/scout_50_summary.json

# 3. Run checkpointed 50-clip benchmark modes
python eval/run_benchmark.py --mode bonsai                 # All-Local Baseline (₹0.00)
python eval/run_benchmark.py --mode swarm --workers 2      # Full Active-Vision Swarm
python eval/run_benchmark.py --mode uniform --workers 3    # Uniform-6 Cloud Baseline

# 4. Unlock locked GT externally & generate metrics + figures
python eval/evaluate_benchmark.py

# 5. Launch the 3-Panel Interactive Triage Console (₹0.00, reads cached results)
streamlit run app.py
```

---

## 7. Project Nexar v2 Roadmap

1. **Top-2 Distinct Peak Escalation:** Forward up to two temporally separated peaks (`Δt ≥ 6s`), prioritizing multi-modal peaks corroborated by `ego_jerk` + `residual_flow` over looming-only blips—directly resolving `00877` and `00331`.
2. **Adaptive Confidence Routing (Hybrid B2 + Swarm):** Invoke the Critic + Visual Judge only when Analyst confidence is uncertain (`0.35 < conf < 0.85`) or uncorroborated by ego-jerk, cutting Swarm spend from ~₹32 to ~₹15 per 100 clips while preserving `0.82+ AP`.
3. **Safety-Critical Threshold Calibration (`τ = 2.2–2.4`):** Lifts Edge Recall from **80.0% → 92.0%** while still filtering 24–28% of routine video offline at ₹0.00.