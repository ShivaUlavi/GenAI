# DataScienceAgentV2

**A Leakage-Free, Docker-Sandboxed Autonomous ML Engineering Agent & Empirical Testbed for Energy-Aware Hybrid LLM Routing**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1E3A5F)](https://github.com/langchain-ai/langgraph)
[![Docker Sandbox](https://img.shields.io/badge/Sandbox-Hardened%20Docker-0D9488?logo=docker&logoColor=white)](https://www.docker.com/)
[![CodeCarbon](https://img.shields.io/badge/Telemetry-CodeCarbon%20EMI%2FRAPL-0F766E)](https://codecarbon.io/)

**DataScienceAgentV2** is a human-in-the-loop (HITL) tabular machine learning agent built with **LangGraph** that takes any tabular CSV dataset and target column, performs deterministic leakage-free EDA and train/test splitting, consults the user on preprocessing and modeling decisions, generates executable `scikit-learn` or `PyTorch` pipelines, audits code statically via Python AST, executes training inside a kernel-hardened Docker container, and exports both the trained model artifact and a standalone reproducible training script.

Beyond serving as a reliable ML assistant, **DataScienceAgentV2** is engineered as a controlled empirical testbed for **sustainable, trustworthy agentic AI**—quantifying data-leakage bias, containerization security taxes, prompt-induced local LLM failure modes, hidden cloud reasoning-token energy taxes, and pre-execution hybrid routing across **15 OpenML-CC18 and regression benchmarks**.

---

## Core Research Findings (Phases 2A–2D)

1. **Leakage-Free Split-First Architecture (Phase 2A):** Refactoring the monolithic V1 notebook into a deterministic split-first `StateGraph` with training-only `ColumnTransformer` + `Pipeline` fitting exposed a **+3.89 pp** accuracy inflation bias on `Diabetes_Missing_Data.csv` (`0.7727` leaky V1 vs. `0.7338` honest V2 held-out).
2. **Two-Tier Verification & Honest Telemetry (Phase 2B):** Combining a ~10 ms Python `ast` critic with hardware-grounded telemetry (Intel EMI/RAPL CPU, 2 Hz NVML GPU TDP bounds, and cloud token accounting) uncovered small-model parametric lock-in, 3B critic rubber-stamping, an uncapped `90°C` local GPU thermal loop (fixed via `num_predict=1536` and `repeat_penalty=1.1`), and a **~35% hidden cloud reasoning-token billing gap**.
3. **Workload-Dependent Docker Security Tax (Phase 2C):** Kernel-enforced container isolation (`--network none`, `--read-only`, `--cap-drop=ALL`, non-root `sandboxuser`) passed **5/5 adversarial security probes** and produced a *negative* energy tax on small workloads (**−69.4%** on Diabetes sklearn via POSIX worker caps; **−56.3%** on Diabetes PyTorch via CPU-only race-to-idle), while revealing a modest **+9.2% latency / +23.6% energy** positive tax under sustained 20k-row cross-validation.
4. **Prompt Specialization & Calibrated Pre-Execution Routing (Phase 2D):** Across **45 hardened Docker runs** on 15 datasets, replacing monolithic negative-constraint prompts (v2.0) with deterministic positive-only specialization (v2.1) lifted local `qwen2.5-coder:3b` offload from **0.0% to 66.7% (10/15)** and cut combined energy by **66.4% (222.98 kJ → 74.88 kJ)** while matching frontier cloud accuracy bit-for-bit (**Mean Δ vs. FLAML = −0.0049**, 7/15 wins). Applying a single pre-execution schema rule (`n_cat > 0 → Cloud`, **93.3% accuracy**) eliminated 4 of 5 wasted local escalations and achieved the global energy optimum of **4,460 J/run (−70.0% vs. v2.0)**.

---

## System Architecture

```text
START ──▶ eda_and_split_node (deterministic profiling, task inference, 80/20 split -> data/splits/)
            │
            ▼
       [HITL Gates via LangGraph interrupt() / Command(resume=...)]
       ask_imputation ──▶ ask_encoding ──▶ ask_scaling ──▶ ask_model ──▶ ask_tuning
            │
            ▼
       generate_training_code_node (local / cloud / hybrid; v2.1 positive-only prompts + 5xx retry)
            │
            ▼
       code_critic_node (Tier 1: ~10 ms Python AST  ──▶  Optional Tier 2: Exhaustive JSON LLM)
            ├── [rejected & retries < 3] ───────────────────────────┐
            ▼ [approved]                                            │
       execute_training_node (Subprocess or Hardened Docker :ro)    │
            ├── [runtime error & retries < 3] ──────────────────────┴──▶ loop to codegen (cloud escalation)
            ▼ [success]
       END (persisted .pkl/.pt artifact + standalone *_train.py + telemetry JSON)
```

### Hardened Docker Sandbox (`Dockerfile.sandbox` & `src/sandbox.py`)

* **Defense-in-Depth:** `--rm`, `--network none`, `--read-only` root filesystem, `--cap-drop=ALL`, `--security-opt no-new-privileges`, non-root `sandboxuser`, and strict cgroup limits (`--memory=1536m`, `--cpus=2.0`, `--pids-limit=128`).
* **Data Integrity:** `data/splits/` and staged training scripts are mounted read-only (`:ro`); only `/workspace/models/` is writable for artifact persistence.
* **Hardware Right-Sizing:** Uses CPU-only `torch 2.15.0+cpu` inside the container to eliminate multi-GB CUDA bloat, avoid VRAM contention with local Ollama, and achieve 2.55× faster race-to-idle execution on small tabular MLPs.

---

## Phase 2D Benchmarks (15 OpenML-CC18 & Regression Datasets)

All 45 agent runs executed inside hardened Docker on a Windows 11 laptop (Intel i7-8750H, 8 GB RAM, NVIDIA GTX 1050 Ti 4 GB) using local `qwen2.5-coder:3b` (Ollama) and cloud `google/gemini-3.7-flash`, benchmarked against **FLAML AutoML (`30s` budget)** on identical 80/20 splits.

### Aggregate Architecture & Energy Comparison

| Configuration | Pass@1 | Overall Success | Pure Local Offload | Mean Δ vs. FLAML (Wins) | Mean Wall Time | Local CPU/RAM (EMI) | Est. GPU (TDP) | Cloud API (Vis / Hidden Rsn) | **Mean Combined Energy** | **Total 15-Run Energy** | Mean Cloud Reasoning Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2.0 Monolithic Hybrid** | 0.0% | 100.0% | 0.0% | −0.0073 (5/15) | 152.5s | 4,432.7 J | 5,112.7 J | 2,095.4 / 3,224.3 J | **14,865 J** | **222.98 kJ** | 2,559 |
| **v2.1 Specialized Hybrid** | 66.7% | 100.0% | 66.7% | **−0.0049 (7/15)** | 68.4s | 2,131.8 J | 2,078.3 J | 347.5 / 434.3 J | **4,992 J** | **74.88 kJ (−66.4%)** | **345** |
| **v2.1 Direct Cloud** | **100.0%** | 100.0% | 0.0% | **−0.0049 (7/15)** | **41.9s** | **1,132.1 J** | **212.4 J** | 955.5 / 2,464.0 J | **4,764 J** | **71.46 kJ (−68.0%)** | 1,956 |
| **Calibrated Router (`n_cat > 0 → Cloud`)** | **93.3%** | **100.0%** | **66.7%** | **−0.0049 (7/15)** | 59.0s | 1,817.3 J | 1,532.1 J | 348.3 / 762.0 J | **4,460 J** | **66.90 kJ (−70.0%)** | 605 |
| *FLAML AutoML (30s Baseline)* | — | 100.0% | — | *Baseline* | *30.5s* | *1,045.3 J* | *0.0 J* | *0.0 / 0.0 J* | *1,045 J* | *15.68 kJ* | *0* |

### Benchmark Visualizations

#### 1. Prompt Specialization & Routing Architecture Ablation

![Prompt Specialization Hero Dashboard](results/plots/03_prompt_specialization_hero.png)

#### 2. Mean Energy Decomposition per Run (Local CPU/RAM, GPU, Cloud Visible vs. Hidden Reasoning)

![Mean Energy Decomposition](results/plots/01_energy_decomposition_3way.png)

#### 3. Downstream ML Quality: Hardened Docker Agent vs. FLAML AutoML (15 Datasets)

![Agent vs FLAML Parity](results/plots/02_agent_vs_flaml_parity.png)

#### 4. Calibrated Pre-Execution Schema Routing Boundary (`n_cat == 0` vs. `n_cat > 0`)

![Calibrated Router Boundary](results/plots/04_calibrated_router_boundary.png)

---

## Repository Structure

```text
DataScienceAgentV2/
├── Dockerfile.sandbox            # Hardened non-root Python 3.11 + sklearn + CPU-only PyTorch image
├── README.md                     # Project overview, architecture, and Phase 2A–2D benchmarks
├── .gitignore                    # Excludes .env secrets, large binaries, caches, and temporary splits
├── docs/
│   ├── DataScienceAgentV2_Technical_Summary.pdf  # Master technical dossier (Phases 2A–2D)
│   └── DataScienceAgentV2_Phase2D_Summary.pdf    # Phase 2D benchmark report (Technical + Plain English)
├── src/
│   ├── state.py                  # Typed DataScienceState, LLM factory, decoding caps, hybrid router
│   ├── nodes.py                  # Deterministic EDA/split, 5 HITL gates, v2.1 positive-only prompts, 5xx retry
│   ├── critic.py                 # Tier 1 (~10 ms Python AST) + optional Tier 2 exhaustive JSON LLM critic
│   ├── sandbox.py                # Dual-backend runner (subprocess vs. hardened Docker) + 5 security self-tests
│   ├── telemetry.py              # CodeCarbon EMI/RAPL, NVML GPU TDP bounds, hidden reasoning-token tracking
│   └── graph_builder.py          # Cyclic LangGraph StateGraph, headless smoke tests, A/B sandbox benchmarks
├── eval/
│   ├── prepare_datasets.py       # Fetches & prepares 15 OpenML-CC18 + regression datasets (liac-arff)
│   ├── benchmark.py              # Resumable Docker benchmark harness + cached FLAML (30s) baselines
│   ├── fix_and_diagnose.py       # Metric audit repair + local 3B AST diagnostic probe
│   └── plot_phase2d_charts.py    # Generates 300 DPI publication/LinkedIn benchmark figures
├── results/
│   ├── phase2d_v20_monolithic_baseline.csv
│   ├── phase2d_benchmark_results.csv
│   ├── phase2d_flaml_baselines.json
│   ├── phase2d_summary.md
│   └── plots/                    # 300 DPI PNG benchmark charts
├── notebooks/                    # V1 baseline prototype notebook (archived for leakage comparison)
├── data/                         # Raw datasets and deterministic 80/20 train/test splits
├── models/                       # Exported .pkl/.pt model artifacts and standalone *_train.py scripts
└── plots/                        # Auto-generated EDA feature distribution histograms
```

---

## Quickstart & Reproducing Benchmarks

### 1. Environment & Local Model Setup

```bash
# Create/activate Python 3.11 environment and install dependencies
pip install langgraph langchain-core langchain-openai langchain-ollama \
            pandas numpy scikit-learn scipy joblib matplotlib torch \
            codecarbon pynvml liac-arff "flaml[automl]"

# Pull the local 3B coder model in Ollama
ollama pull qwen2.5-coder:3b
```

Create a `.env` file in the project root (never committed to Git):

```env
AICREDITS_API_KEY=your_api_key_here
```

### 2. Build & Verify the Hardened Docker Sandbox

```bash
# Build the non-root sandbox image
docker build -f Dockerfile.sandbox -t dsa-v2-sandbox:latest .

# Run all 5 kernel-level isolation & secret-stripping self-tests
python src/sandbox.py

# Run Tier 1 AST critic and telemetry self-tests
python src/critic.py
python src/telemetry.py
```

### 3. Reproduce the 15-Dataset Phase 2D Benchmark Suite

```bash
# 1. Fetch and prepare all 15 OpenML-CC18 + regression datasets
python eval/prepare_datasets.py

# 2. Run v2.1 Hybrid and Direct Cloud sweeps inside hardened Docker (resumable)
python eval/benchmark.py --modes hybrid:ast_only cloud:ast_only

# 3. Export all 4 high-DPI (300 DPI) benchmark charts to results/plots/
python eval/plot_phase2d_charts.py
```

---

## Research Documentation

* [**`DataScienceAgentV2_Technical_Summary.pdf`**](docs/DataScienceAgentV2_Technical_Summary.pdf) — Consolidated technical dossier across Phases 2A–2D (architecture, security verification, hardware telemetry methodology, ablations, and threats to validity).
* [**`DataScienceAgentV2_Phase2D_Summary.pdf`**](docs/DataScienceAgentV2_Phase2D_Summary.pdf) — Deep-dive Phase 2D benchmark report pairing technical analysis with plain-English explanations.

---

## Author

**Shivachetan Ulavi**