"""
Generates publication- and LinkedIn-ready Phase 2D benchmark charts (300 DPI PNGs)
from the saved CSVs in results/ and exports them to results/plots/.

Charts generated:
  1. 01_energy_decomposition_3way.png   - Stacked energy breakdown (Local CPU/RAM, GPU, Cloud Visible, Cloud Reasoning)
  2. 02_agent_vs_flaml_parity.png       - 15-dataset held-out accuracy parity + score delta vs FLAML
  3. 03_prompt_specialization_hero.png  - 4-panel executive summary (Pass@1, Wall Time, Reasoning Tokens, Total kJ)
  4. 04_calibrated_router_boundary.png  - Pre-execution schema routing boundary (n_cat == 0 vs n_cat > 0) + measured savings

Usage:
  python eval/plot_phase2d_charts.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

V20_CSV = RESULTS_DIR / "phase2d_v20_monolithic_baseline.csv"
V21_CSV = RESULTS_DIR / "phase2d_benchmark_results.csv"

# Colorblind-friendly, LinkedIn/print-crisp palette
PALETTE = {
    "navy": "#1E3A5F",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "slate": "#64748B",
    "light_slate": "#CBD5E1",
    "sky": "#0284C7",
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "subtext": "#475569",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["subtext"],
            "ytick.color": PALETTE["subtext"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.3,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _to_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _short_ds_name(name: str) -> str:
    s = name.replace(".csv", "").replace("openml_", "")
    mapping = {
        "Diabetes_Missing_Data": "Diabetes",
        "blood_transfusion": "Blood Transf.",
        "credit_approval": "Credit Appr.",
        "california_housing": "Cal. Housing",
        "steel_plates": "Steel Plates",
        "tic_tac_toe": "Tic-Tac-Toe",
        "qsar_biodeg": "QSAR Biodeg",
        "breast_w": "Breast-W",
        "credit_g": "Credit-G",
        "banknote": "Banknote",
        "spambase": "Spambase",
        "vehicle": "Vehicle (4c)",
        "cmc": "CMC (3c)",
        "wdbc": "WDBC",
        "ilpd": "ILPD",
    }
    return mapping.get(s, s)


def load_benchmark_frames() -> Tuple[Optional[pd.DataFrame], pd.DataFrame, Optional[pd.DataFrame]]:
    if not V21_CSV.exists():
        raise FileNotFoundError(f"Missing {V21_CSV}. Run eval/benchmark.py first.")

    df_all = pd.read_csv(V21_CSV)
    for col in ("succeeded", "pass_at_1", "recovered_after_retry", "escalated_to_cloud", "resolved_purely_local"):
        if col in df_all.columns:
            df_all[col] = _to_bool(df_all[col])

    df_v21_hybrid = df_all[df_all["coder_provider"] == "hybrid"].copy().reset_index(drop=True)
    df_v21_cloud = df_all[df_all["coder_provider"] == "cloud"].copy().reset_index(drop=True)
    if df_v21_cloud.empty:
        df_v21_cloud = None

    df_v20 = None
    if V20_CSV.exists():
        df_v20 = pd.read_csv(V20_CSV)
        for col in ("succeeded", "pass_at_1", "recovered_after_retry", "escalated_to_cloud", "resolved_purely_local"):
            if col in df_v20.columns:
                df_v20[col] = _to_bool(df_v20[col])

    return df_v20, df_v21_hybrid, df_v21_cloud


def _energy_components(df: pd.DataFrame) -> Dict[str, float]:
    local_cpu = float(df["local_cpu_ram_joules"].fillna(0.0).mean())
    local_gpu = float(df["gpu_est_joules"].fillna(0.0).mean())
    cloud_tot = float(df["cloud_est_mid_joules"].fillna(0.0).mean())
    cloud_vis = float(df["cloud_visible_only_mid_joules"].fillna(0.0).mean())
    cloud_reason = max(0.0, cloud_tot - cloud_vis)
    return {
        "local_cpu": local_cpu,
        "local_gpu": local_gpu,
        "cloud_vis": cloud_vis,
        "cloud_reason": cloud_reason,
        "total": local_cpu + local_gpu + cloud_vis + cloud_reason,
    }


def plot_energy_decomposition(
    df_v20: Optional[pd.DataFrame],
    df_v21_hybrid: pd.DataFrame,
    df_v21_cloud: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    labels: List[str] = []
    comps: List[Dict[str, float]] = []

    if df_v20 is not None and not df_v20.empty:
        labels.append(f"v2.0 Monolithic\nHybrid (n={len(df_v20)})")
        comps.append(_energy_components(df_v20))

    labels.append(f"v2.1 Specialized\nHybrid (n={len(df_v21_hybrid)})")
    comps.append(_energy_components(df_v21_hybrid))

    if df_v21_cloud is not None and not df_v21_cloud.empty:
        labels.append(f"v2.1 Direct\nCloud (n={len(df_v21_cloud)})")
        comps.append(_energy_components(df_v21_cloud))

    flaml_j = float(df_v21_hybrid["flaml_cpu_ram_joules"].dropna().mean())
    labels.append(f"FLAML AutoML\n30s Baseline (n={len(df_v21_hybrid)})")
    comps.append({"local_cpu": flaml_j, "local_gpu": 0.0, "cloud_vis": 0.0, "cloud_reason": 0.0, "total": flaml_j})

    x = np.arange(len(labels))
    width = 0.54

    c_cpu = np.array([c["local_cpu"] for c in comps])
    c_gpu = np.array([c["local_gpu"] for c in comps])
    c_vis = np.array([c["cloud_vis"] for c in comps])
    c_rsn = np.array([c["cloud_reason"] for c in comps])
    totals = c_cpu + c_gpu + c_vis + c_rsn

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    ax.bar(x, c_cpu, width, label="Local CPU/RAM (Measured EMI)", color=PALETTE["navy"])
    ax.bar(x, c_gpu, width, bottom=c_cpu, label="Local GPU (Est. TDP Model)", color=PALETTE["sky"])
    ax.bar(x, c_vis, width, bottom=c_cpu + c_gpu, label="Cloud API: Visible Output (Est. Mid)", color=PALETTE["amber"])
    ax.bar(
        x, c_rsn, width, bottom=c_cpu + c_gpu + c_vis,
        label="Cloud API: Hidden Reasoning Tokens (Est. Mid)", color=PALETTE["coral"]
    )

    max_y = float(totals.max()) if len(totals) else 1.0
    for i, tot in enumerate(totals):
        sub_note = ""
        if df_v20 is not None and i > 0 and totals[0] > 0 and i < len(totals) - 1:
            pct = (tot - totals[0]) / totals[0] * 100.0
            sub_note = f"\n({pct:+.1f}% vs v2.0)"
        ax.text(
            x[i], tot + max_y * 0.02, f"{tot:,.0f} J{sub_note}",
            ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=PALETTE["text"]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold", color=PALETTE["text"])
    ax.set_ylabel("Mean Energy per Dataset Run (Joules)")
    ax.set_ylim(0, max_y * 1.24)
    ax.set_title(
        "CodeCarbon EMI CPU/RAM, NVML TDP-scaled GPU estimate, and EcoLogits-style cloud bounds (visible vs. hidden reasoning).",
        fontsize=9.4, fontweight="normal", color=PALETTE["subtext"], loc="left", pad=10
    )
    fig.suptitle(
        "DataScienceAgentV2 — Mean Energy Decomposition per Run (15 Hardened Docker Benchmarks)",
        fontsize=13.2, fontweight="bold", x=0.06, ha="left", y=0.98, color=PALETTE["text"]
    )
    ax.legend(loc="upper right", ncol=1)
    _clean_spines(ax)
    ax.xaxis.grid(False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def plot_agent_vs_flaml_parity(
    df_v21_hybrid: pd.DataFrame,
    df_v21_cloud: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    df = df_v21_hybrid.copy()
    df["short_name"] = df["dataset"].apply(_short_ds_name)

    task_colors = {
        "binary_classification": PALETTE["navy"],
        "multiclass_classification": PALETTE["teal"],
        "regression": PALETTE["amber"],
    }
    task_labels = {
        "binary_classification": "Binary (ROC-AUC)",
        "multiclass_classification": "Multiclass (F1)",
        "regression": "Regression (R²)",
    }

    # Verified zero-overlap annotation offsets (dx, dy, horizontal_alignment)
    label_offsets = {
        "Credit-G": (-12, 14, "right"),
        "Steel Plates": (-12, 14, "right"),
        "Vehicle (4c)": (10, -14, "left"),
        "Cal. Housing": (10, -4, "left"),
        "ILPD": (10, -4, "left"),
        "Credit Appr.": (0, -22, "center"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: Parity scatter
    lo = min(df["flaml_primary_score"].min(), df["agent_primary_score"].min()) - 0.04
    lo = max(0.0, round(lo, 2))
    ax1.plot([lo, 1.02], [lo, 1.02], linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Parity Line (Agent = FLAML)")

    for ttype, grp in df.groupby("task_type"):
        ax1.scatter(
            grp["flaml_primary_score"], grp["agent_primary_score"],
            s=85, color=task_colors.get(ttype, PALETTE["navy"]),
            edgecolor="white", linewidth=0.9, zorder=4,
            label=f"v2.1 Hybrid — {task_labels.get(ttype, ttype)}"
        )

    if df_v21_cloud is not None and not df_v21_cloud.empty:
        ax1.scatter(
            df_v21_cloud["flaml_primary_score"], df_v21_cloud["agent_primary_score"],
            s=55, marker="D", facecolors="none", edgecolors=PALETTE["coral"],
            linewidth=1.3, zorder=5, label=f"v2.1 Direct Cloud (n={len(df_v21_cloud)})"
        )

    for _, r in df.iterrows():
        name = r["short_name"]
        if name in label_offsets:
            dx, dy, ha = label_offsets[name]
            ax1.annotate(
                name,
                (r["flaml_primary_score"], r["agent_primary_score"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.6,
                color=PALETTE["text"],
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=0, shrinkB=5),
                zorder=6,
            )

    ax1.set_xlim(lo, 1.03)
    ax1.set_ylim(lo, 1.025)
    ax1.set_xlabel("FLAML AutoML (30s) Held-Out Score")
    ax1.set_ylabel("DataScienceAgentV2 Held-Out Score")
    ax1.set_title("A. Held-Out Accuracy Parity (Identical Splits)", loc="left")
    ax1.legend(loc="lower right", fontsize=8.5)
    _clean_spines(ax1)

    # Right panel: Sorted horizontal delta bars
    df_sorted = df.sort_values("score_delta_vs_flaml", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_sorted))
    colors = [PALETTE["teal"] if d >= 0 else PALETTE["coral"] for d in df_sorted["score_delta_vs_flaml"]]

    ax2.barh(y, df_sorted["score_delta_vs_flaml"], height=0.65, color=colors, alpha=0.9)
    ax2.axvline(0.0, color=PALETTE["text"], linewidth=1.0)

    mean_delta = df_sorted["score_delta_vs_flaml"].mean()
    wins = int((df_sorted["score_delta_vs_flaml"] > 0).sum())
    ax2.axvline(
        mean_delta, color=PALETTE["navy"], linestyle=":", linewidth=1.4,
        label=f"Mean Δ = {mean_delta:+.4f} ({wins}/{len(df_sorted)} wins)"
    )

    for i, r in df_sorted.iterrows():
        val = r["score_delta_vs_flaml"]
        tag = " [L]" if r["resolved_purely_local"] else " [C]"
        offset = 0.002 if val >= 0 else -0.002
        ha = "left" if val >= 0 else "right"
        ax2.text(
            val + offset, i, f"{val:+.4f}{tag}", va="center", ha=ha,
            fontsize=8.3, color=PALETTE["text"],
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85)
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(df_sorted["short_name"], fontsize=9.3, color=PALETTE["text"])
    min_d, max_d = df_sorted["score_delta_vs_flaml"].min(), df_sorted["score_delta_vs_flaml"].max()
    ax2.set_xlim(min_d - 0.026, max_d + 0.026)
    ax2.set_xlabel("Score Delta (v2.1 Hybrid − FLAML)   |   [L] Pure Local  [C] Cloud Escalated")
    ax2.set_title("B. Per-Dataset Score Delta vs. FLAML", loc="left")
    ax2.legend(loc="lower right", fontsize=9.0)
    _clean_spines(ax2)
    ax2.yaxis.grid(False)

    fig.suptitle(
        "Downstream ML Quality: Hardened Docker Agent vs. FLAML AutoML (15 Datasets)",
        fontsize=13.5, fontweight="bold", x=0.05, ha="left", y=0.99, color=PALETTE["text"]
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path)
    plt.close(fig)

def plot_prompt_specialization_hero(
    df_v20: Optional[pd.DataFrame],
    df_v21_hybrid: pd.DataFrame,
    df_v21_cloud: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    configs: List[Tuple[str, pd.DataFrame, str]] = []
    if df_v20 is not None and not df_v20.empty:
        configs.append(("v2.0 Monolithic\nHybrid", df_v20, PALETTE["slate"]))
    configs.append(("v2.1 Specialized\nHybrid", df_v21_hybrid, PALETTE["teal"]))
    if df_v21_cloud is not None and not df_v21_cloud.empty:
        configs.append(("v2.1 Direct\nCloud", df_v21_cloud, PALETTE["navy"]))

    names = [c[0] for c in configs]
    bar_colors = [c[2] for c in configs]
    x = np.arange(len(configs))
    width = 0.52

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    ax_p1, ax_wall, ax_rtok, ax_kj = axes.flat

    # Panel A: Pass@1 and Pure Local Offload %
    pass1 = [c[1]["pass_at_1"].mean() * 100.0 for c in configs]
    offload = [c[1]["resolved_purely_local"].mean() * 100.0 for c in configs]
    w2 = 0.34
    ax_p1.bar(x - w2 / 2, pass1, w2, label="First-Pass Success (pass@1)", color=PALETTE["navy"])
    ax_p1.bar(x + w2 / 2, offload, w2, label="Pure Local 3B Offload (%)", color=PALETTE["teal"])
    for i in range(len(configs)):
        ax_p1.text(x[i] - w2 / 2, pass1[i] + 2.5, f"{pass1[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_p1.text(x[i] + w2 / 2, offload[i] + 2.5, f"{offload[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_p1.set_ylim(0, 120)
    ax_p1.set_xticks(x)
    ax_p1.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax_p1.set_ylabel("Percentage of Runs (%)")
    ax_p1.set_title("A. First-Pass Reliability & Local Offload", loc="left")
    ax_p1.legend(loc="upper left", fontsize=8.5)
    _clean_spines(ax_p1)
    ax_p1.xaxis.grid(False)

    # Panel B: Mean Wall Time (Stacked: Codegen vs Docker Exec vs Other)
    codegen = np.array([c[1]["codegen_sec"].mean() for c in configs])
    exec_s = np.array([c[1]["exec_sec"].mean() for c in configs])
    other_s = np.maximum(0.0, np.array([c[1]["wall_sec"].mean() for c in configs]) - codegen - exec_s)
    tot_wall = codegen + exec_s + other_s

    ax_wall.bar(x, codegen, width, label="LLM Codegen", color=PALETTE["sky"])
    ax_wall.bar(x, exec_s, width, bottom=codegen, label="Docker Execution", color=PALETTE["navy"])
    ax_wall.bar(x, other_s, width, bottom=codegen + exec_s, label="EDA / AST / Overhead", color=PALETTE["light_slate"])
    for i, tw in enumerate(tot_wall):
        ax_wall.text(x[i], tw + max(tot_wall) * 0.03, f"{tw:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_wall.set_ylim(0, max(tot_wall) * 1.24)
    ax_wall.set_xticks(x)
    ax_wall.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax_wall.set_ylabel("Mean Wall Time per Run (s)")
    ax_wall.set_title("B. Latency Breakdown (Codegen vs. Docker)", loc="left")
    ax_wall.legend(loc="upper right", fontsize=8.5)
    _clean_spines(ax_wall)
    ax_wall.xaxis.grid(False)

    # Panel C: Mean Cloud Hidden Reasoning Tokens per Run
    rtoks = [c[1]["cloud_reasoning_tokens"].mean() for c in configs]
    ax_rtok.bar(x, rtoks, width, color=PALETTE["coral"], alpha=0.9)
    max_r = max(rtoks) if max(rtoks) > 0 else 1.0
    for i, val in enumerate(rtoks):
        ax_rtok.text(x[i], val + max_r * 0.03, f"{val:,.0f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_rtok.set_ylim(0, max_r * 1.24)
    ax_rtok.set_xticks(x)
    ax_rtok.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax_rtok.set_ylabel("Mean Hidden Reasoning Tokens / Run")
    ax_rtok.set_title("C. Cloud Hidden Reasoning-Token Tax", loc="left")
    _clean_spines(ax_rtok)
    ax_rtok.xaxis.grid(False)

    # Panel D: Total 15-Dataset Combined Energy (kJ)
    tot_kj = []
    for _, df_c, _ in configs:
        e_j = (
            df_c["local_cpu_ram_joules"].fillna(0.0).sum()
            + df_c["gpu_est_joules"].fillna(0.0).sum()
            + df_c["cloud_est_mid_joules"].fillna(0.0).sum()
        )
        tot_kj.append(e_j / 1000.0)
    ax_kj.bar(x, tot_kj, width, color=bar_colors)
    max_kj = max(tot_kj) if max(tot_kj) > 0 else 1.0
    for i, val in enumerate(tot_kj):
        note = ""
        if i > 0 and tot_kj[0] > 0:
            note = f"\n({(val - tot_kj[0]) / tot_kj[0] * 100:+.1f}%)"
        ax_kj.text(x[i], val + max_kj * 0.03, f"{val:.1f} kJ{note}", ha="center", va="bottom", fontsize=9.3, fontweight="bold")
    ax_kj.set_ylim(0, max_kj * 1.26)
    ax_kj.set_xticks(x)
    ax_kj.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax_kj.set_ylabel("Total Combined Energy Across Sweep (kJ)")
    ax_kj.set_title("D. Total System + Cloud Energy Footprint", loc="left")
    _clean_spines(ax_kj)
    ax_kj.xaxis.grid(False)

    fig.suptitle(
        "DataScienceAgentV2 — Prompt Specialization & Routing Architecture Ablation (15 Datasets, Hardened Docker)",
        fontsize=13.4, fontweight="bold", x=0.04, ha="left", y=0.99, color=PALETTE["text"]
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path)
    plt.close(fig)


def plot_calibrated_router_boundary(
    df_v21_hybrid: pd.DataFrame,
    df_v21_cloud: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    num_only = df_v21_hybrid[df_v21_hybrid["n_cat"] == 0]
    has_cat = df_v21_hybrid[df_v21_hybrid["n_cat"] > 0]

    num_pass = int(num_only["pass_at_1"].sum())
    cat_pass = int(has_cat["pass_at_1"].sum())
    num_rate = (num_pass / max(len(num_only), 1)) * 100.0
    cat_rate = (cat_pass / max(len(has_cat), 1)) * 100.0
    rule_acc = ((num_pass + (len(has_cat) - cat_pass)) / max(len(df_v21_hybrid), 1)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.22]})

    # Left panel: Schema boundary pass@1
    x1 = np.arange(2)
    rates = [num_rate, cat_rate]
    lbls1 = [
        f"Purely Numeric\n(n_cat = 0, n={len(num_only)})",
        f"Contains Categoricals\n(n_cat > 0, n={len(has_cat)})",
    ]
    ax1.bar(x1, rates, width=0.5, color=[PALETTE["teal"], PALETTE["coral"]])
    ax1.text(0, num_rate + 3.0, f"{num_rate:.1f}%\n({num_pass}/{len(num_only)} local pass)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.text(1, cat_rate + 3.0, f"{cat_rate:.1f}%\n({cat_pass}/{len(has_cat)} local pass)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 120)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls1, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Local 3B First-Pass Success Rate (%)")
    ax1.set_title(f"A. Schema Complexity Boundary (Rule Acc = {rule_acc:.1f}%)", loc="left")
    _clean_spines(ax1)
    ax1.xaxis.grid(False)

    # Right panel: Static Hybrid vs Direct Cloud vs Calibrated Pre-Execution Router
    if df_v21_cloud is not None and not df_v21_cloud.empty:
        cloud_map = df_v21_cloud.set_index("dataset")
        routed_rows = []
        for _, r in df_v21_hybrid.iterrows():
            ds = r["dataset"]
            if r["n_cat"] > 0 and ds in cloud_map.index:
                routed_rows.append(cloud_map.loc[ds])
            else:
                routed_rows.append(r)
        df_routed = pd.DataFrame(routed_rows)

        e_static = _energy_components(df_v21_hybrid)
        e_cloud = _energy_components(df_v21_cloud)
        e_routed = _energy_components(df_routed)

        w_static = df_v21_hybrid["wall_sec"].mean()
        w_cloud = df_v21_cloud["wall_sec"].mean()
        w_routed = df_routed["wall_sec"].mean()

        lbls2 = ["v2.1 Static\nHybrid", "v2.1 Direct\nCloud", "Calibrated Router\n(n_cat > 0 → Cloud)"]
        tots2 = [e_static["total"], e_cloud["total"], e_routed["total"]]
        walls2 = [w_static, w_cloud, w_routed]
        cols2 = [PALETTE["slate"], PALETTE["navy"], PALETTE["teal"]]
        x2 = np.arange(3)

        ax2.bar(x2, tots2, width=0.52, color=cols2)
        max_t = max(tots2)
        for i, (tj, ws) in enumerate(zip(tots2, walls2)):
            delta_s = f"\n({(tj - tots2[0]) / tots2[0] * 100:+.1f}% vs Hybrid)" if i == 2 else ""
            ax2.text(
                x2[i], tj + max_t * 0.03, f"{tj:,.0f} J | {ws:.1f}s{delta_s}",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold"
            )
        ax2.set_ylim(0, max_t * 1.28)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lbls2, fontsize=9.8, fontweight="bold")
        ax2.set_ylabel("Mean Combined Energy per Run (Joules)")
        ax2.set_title("B. Measured Pre-Execution Routing Impact", loc="left")
        _clean_spines(ax2)
        ax2.xaxis.grid(False)
    else:
        loc_df = df_v21_hybrid[df_v21_hybrid["pass_at_1"]]
        esc_df = df_v21_hybrid[~df_v21_hybrid["pass_at_1"]]
        e_loc = _energy_components(loc_df)["total"]
        e_esc = _energy_components(esc_df)["total"]
        x2 = np.arange(2)
        ax2.bar(x2, [e_loc, e_esc], width=0.5, color=[PALETTE["teal"], PALETTE["coral"]])
        ax2.text(0, e_loc + e_esc * 0.03, f"{e_loc:,.0f} J\n(n={len(loc_df)})", ha="center", va="bottom", fontweight="bold")
        ax2.text(1, e_esc + e_esc * 0.03, f"{e_esc:,.0f} J\n(n={len(esc_df)})", ha="center", va="bottom", fontweight="bold")
        ax2.set_ylim(0, e_esc * 1.26)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["Resolved Locally\n(0 Retries)", "Failed Local → Cloud\n(Wasted Attempt)"], fontsize=9.8, fontweight="bold")
        ax2.set_ylabel("Mean Combined Energy per Run (Joules)")
        ax2.set_title("B. Cost of Failed Local Attempts", loc="left")
        _clean_spines(ax2)
        ax2.xaxis.grid(False)

    fig.suptitle(
        "Calibrated Pre-Execution Routing Signal — Bypassing Doomed Local Attempts Before Inference",
        fontsize=13.2, fontweight="bold", x=0.05, ha="left", y=0.99, color=PALETTE["text"]
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    setup_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_v20, df_v21_hybrid, df_v21_cloud = load_benchmark_frames()

    outputs = [
        (PLOTS_DIR / "01_energy_decomposition_3way.png", lambda p: plot_energy_decomposition(df_v20, df_v21_hybrid, df_v21_cloud, p)),
        (PLOTS_DIR / "02_agent_vs_flaml_parity.png", lambda p: plot_agent_vs_flaml_parity(df_v21_hybrid, df_v21_cloud, p)),
        (PLOTS_DIR / "03_prompt_specialization_hero.png", lambda p: plot_prompt_specialization_hero(df_v20, df_v21_hybrid, df_v21_cloud, p)),
        (PLOTS_DIR / "04_calibrated_router_boundary.png", lambda p: plot_calibrated_router_boundary(df_v21_hybrid, df_v21_cloud, p)),
    ]

    for path, fn in outputs:
        fn(path)
        print(f"Saved chart -> {path}")

    print(f"\nAll 4 high-DPI (300 DPI) Phase 2D charts saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()