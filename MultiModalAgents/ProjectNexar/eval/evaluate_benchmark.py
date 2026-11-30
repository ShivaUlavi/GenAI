# eval/evaluate_benchmark.py
"""
Ticket 4: Strict External Evaluation & Ablation Harness for Project Nexar.
Unlocks eval/ground_truth/nexar_50_gt.json ONLY here (post-inference) to evaluate:
  1) Baseline A  : Edge Scout Only (YOLO11n + ByteTrack + RANSAC Flow, INR 0.00)
  2) Baseline L  : Edge Scout + Local Ollama bonsai-2:4b (INR 0.00)
  3) Baseline B  : Uniform-6 Single-Pass Cloud VLM (Qwen3.8 Flash, no Edge Scout)
  4) Baseline B2 : Edge Scout + Single-Pass Cloud VLM (Qwen3.8 Flash, free from Swarm logs)
  5) Full Swarm  : Edge Scout + Qwen3.8 + De-anchored Active-Vision Gemini + Visual GPT-5 Mini

Outputs:
  - eval/results/benchmark_report.json
  - eval/results/benchmark_summary.md
  - eval/results/figures/fig1_pareto_f1_cost.png
  - eval/results/figures/fig2_roc_pr_curves.png
  - eval/results/figures/fig3_scout_threshold_sweep.png
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


#_TRAPZ = getattr(np, "trapezoid", np.trapz)
_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# ---------------------------------------------------------------------------
# Pure-NumPy Tie-Safe Ranking & Calibration Metrics
# ---------------------------------------------------------------------------

def compute_roc_curve(
    y_true: np.ndarray, y_score: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes exact tie-safe ROC curve (FPR, TPR) and ROC-AUC."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    desc_idx = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[desc_idx]
    s_sorted = y_score[desc_idx]

    # Group tied scores at their last occurrence
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    fpr = np.r_[0.0, fps / float(neg)]
    tpr = np.r_[0.0, tps / float(pos)]
    auc = float(_TRAPZ(tpr, fpr))
    return fpr, tpr, round(auc, 4)


def compute_pr_curve(
    y_true: np.ndarray, y_score: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes exact tie-safe Precision-Recall curve and Average Precision (AP)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y_true == 1))
    if pos == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0]), float("nan")

    desc_idx = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[desc_idx]
    s_sorted = y_score[desc_idx]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    pred_pos = 1 + threshold_idxs

    precision = tps / np.maximum(1, pred_pos)
    recall = tps / float(pos)

    rec_ext = np.r_[0.0, recall]
    prec_ext = np.r_[1.0, precision]
    ap = float(np.sum((rec_ext[1:] - rec_ext[:-1]) * prec_ext[1:]))
    return rec_ext, prec_ext, round(ap, 4)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return round(float(np.mean((np.asarray(y_prob, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)) ** 2)), 4)


# ---------------------------------------------------------------------------
# System Extraction Helpers
# ---------------------------------------------------------------------------

def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_edge_only(scout_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Baseline A: Local Edge Scout heuristic only (INR 0.00)."""
    records: Dict[str, Dict[str, Any]] = {}
    for cid, rep in scout_data.items():
        peak = float(rep.get("peak_score", 0.0))
        thr = float(rep.get("escalate_threshold", 2.8))
        is_pos = 1 if rep.get("decision") == "ESCALATE_TO_SWARM" else 0
        # Smooth logistic probability centered at threshold for calibrated ranking/Brier
        prob = 1.0 / (1.0 + math.exp(-(peak - thr)))
        peak_t = float(rep.get("peak_timestamp_s", 0.0))
        records[cid] = {
            "binary_label": is_pos,
            "probability": round(prob, 4),
            "predicted_alert_time_s": peak_t if is_pos else None,
            "predicted_event_time_s": peak_t if is_pos else None,
            "early_exit": is_pos == 0,
            "vlm_calls": 0,
            "loops_used": 0,
            "cost_inr": 0.0,
            "runtime_s": float(rep.get("runtime_s", 0.0)),
        }
    return records


def _extract_single_pass_from_swarm(
    swarm_data: Dict[str, Any], scout_data: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Baseline B2: Edge Scout + Single-Pass Qwen3.8 Flash Analyst (zero extra API cost)."""
    records: Dict[str, Dict[str, Any]] = {}
    for cid, rec in swarm_data.items():
        scout_rt = float(scout_data.get(cid, {}).get("runtime_s", 0.0))
        if rec.get("path") == "FAST_PATH_EARLY_EXIT":
            v = rec["final_verdict"]
            records[cid] = {
                "binary_label": 0,
                "probability": float(v["probability"]),
                "predicted_alert_time_s": None,
                "predicted_event_time_s": None,
                "early_exit": True,
                "vlm_calls": 0,
                "loops_used": 0,
                "cost_inr": 0.0,
                "runtime_s": scout_rt,
            }
            continue

        hyp = rec.get("analyst_hypothesis") or {}
        is_haz = bool(hyp.get("is_hazard_likely", False))
        conf = float(np.clip(float(hyp.get("confidence", 0.5)), 0.0, 1.0))
        prob = round(max(0.50, conf) if is_haz else min(0.49, 1.0 - conf), 4)

        analyst_entries = [
            c for c in rec.get("cost_log", []) if c.get("node") == "analyst"
        ]
        a_cost = sum(float(c.get("cost_inr", 0.0)) for c in analyst_entries)
        a_rt = sum(float(c.get("latency_s", 0.0)) for c in analyst_entries)

        records[cid] = {
            "binary_label": 1 if is_haz else 0,
            "probability": prob,
            "predicted_alert_time_s": hyp.get("estimated_alert_time_s") if is_haz else None,
            "predicted_event_time_s": hyp.get("estimated_event_time_s") if is_haz else None,
            "early_exit": False,
            "vlm_calls": 1,
            "loops_used": 0,
            "cost_inr": round(a_cost, 6),
            "runtime_s": round(scout_rt + a_rt, 2),
        }
    return records


def _extract_standard_system(
    sys_data: Dict[str, Any],
    scout_data: Dict[str, Any],
    include_scout_runtime: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Normalizes swarm_50, uniform_50, or bonsai_50 JSONs into a common record format."""
    records: Dict[str, Dict[str, Any]] = {}
    for cid, rec in sys_data.items():
        v = rec["final_verdict"]
        early_exit = rec.get("path") == "FAST_PATH_EARLY_EXIT"
        scout_rt = float(scout_data.get(cid, {}).get("runtime_s", 0.0)) if include_scout_runtime else 0.0
        vlm_rt = float(rec.get("swarm_runtime_s", rec.get("runtime_s", 0.0)))

        cost_log = rec.get("cost_log") or []
        if early_exit:
            vlm_calls = 0
        elif cost_log:
            vlm_calls = len(cost_log)
        else:
            vlm_calls = 1  # local Ollama bonsai call

        records[cid] = {
            "binary_label": int(v["binary_label"]),
            "probability": float(v["probability"]),
            "predicted_alert_time_s": v.get("predicted_alert_time_s"),
            "predicted_event_time_s": v.get("predicted_event_time_s"),
            "early_exit": early_exit,
            "vlm_calls": vlm_calls,
            "loops_used": int(rec.get("loops_used", 0)),
            "cost_inr": float(rec.get("total_cost_inr", 0.0)),
            "runtime_s": round(scout_rt + vlm_rt, 2),
        }
    return records


# ---------------------------------------------------------------------------
# Comprehensive System Scoring
# ---------------------------------------------------------------------------

def evaluate_system(
    name: str,
    preds: Dict[str, Dict[str, Any]],
    gt: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    clip_ids = sorted(set(preds.keys()) & set(gt.keys()))
    n = len(clip_ids)
    if n == 0:
        raise ValueError(f"No overlapping clip IDs between predictions ({name}) and GT.")

    y_true = np.array([int(gt[c]["label"]) for c in clip_ids], dtype=np.int32)
    y_pred = np.array([int(preds[c]["binary_label"]) for c in clip_ids], dtype=np.int32)
    y_prob = np.array([float(preds[c]["probability"]) for c in clip_ids], dtype=np.float64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(1, n)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    far = fp / max(1, fp + tn)  # False Alarm Rate on negative clips
    spec = tn / max(1, fp + tn)

    fpr_arr, tpr_arr, roc_auc = compute_roc_curve(y_true, y_prob)
    rec_arr, prec_arr, ap = compute_pr_curve(y_true, y_prob)
    brier = compute_brier_score(y_true, y_prob)

    # Temporal Anticipation Metrics (evaluated strictly on positive clips)
    alert_errors: List[float] = []
    event_errors: List[float] = []
    tta_tp: List[float] = []
    tta_all_pos: List[float] = []
    early_warnings = 0
    tp_with_alert = 0

    for c in clip_ids:
        if int(gt[c]["label"]) != 1:
            continue
        gt_alert = gt[c].get("time_of_alert")
        gt_event = gt[c].get("time_of_event")
        p_alert = preds[c].get("predicted_alert_time_s")
        p_event = preds[c].get("predicted_event_time_s")

        if int(preds[c]["binary_label"]) == 1:
            if gt_alert is not None and p_alert is not None:
                alert_errors.append(abs(float(p_alert) - float(gt_alert)))
            if gt_event is not None and p_event is not None:
                event_errors.append(abs(float(p_event) - float(gt_event)))
            if gt_event is not None and p_alert is not None:
                tp_with_alert += 1
                lead = float(gt_event) - float(p_alert)
                if lead > 0.0:
                    early_warnings += 1
                tta_val = max(0.0, lead)
                tta_tp.append(tta_val)
                tta_all_pos.append(tta_val)
            else:
                tta_all_pos.append(0.0)
        else:
            tta_all_pos.append(0.0)

    # Efficiency & Economics
    early_exits = sum(1 for c in clip_ids if preds[c]["early_exit"])
    total_cost = sum(float(preds[c]["cost_inr"]) for c in clip_ids)
    avg_calls = float(np.mean([preds[c]["vlm_calls"] for c in clip_ids]))
    avg_runtime = float(np.mean([preds[c]["runtime_s"] for c in clip_ids]))
    avg_loops = float(np.mean([preds[c]["loops_used"] for c in clip_ids]))

    # Day vs Dark/Twilight Stratification (if metadata present in GT)
    strata: Dict[str, Dict[str, Any]] = {}
    for bucket_name, light_set in [
        ("Daylight (Normal/Bright)", {"Normal", "Bright"}),
        ("Low-Light (Dark/Twilight)", {"Dark", "Twilight"}),
    ]:
        sub_ids = [
            c for c in clip_ids
            if str(gt[c].get("light_conditions", gt[c].get("light", ""))) in light_set
        ]
        if sub_ids:
            yt = np.array([int(gt[c]["label"]) for c in sub_ids])
            yp = np.array([int(preds[c]["binary_label"]) for c in sub_ids])
            s_tp = int(np.sum((yt == 1) & (yp == 1)))
            s_fp = int(np.sum((yt == 0) & (yp == 1)))
            s_tn = int(np.sum((yt == 0) & (yp == 0)))
            s_fn = int(np.sum((yt == 1) & (yp == 0)))
            s_p = s_tp / max(1, s_tp + s_fp)
            s_r = s_tp / max(1, s_tp + s_fn)
            s_f1 = (2 * s_p * s_r) / max(1e-9, s_p + s_r)
            strata[bucket_name] = {
                "n": len(sub_ids),
                "f1": round(s_f1, 4),
                "recall": round(s_r, 4),
                "far": round(s_fp / max(1, s_fp + s_tn), 4),
            }

    return {
        "system": name,
        "n_clips": n,
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "detection": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "false_alarm_rate": round(far, 4),
            "specificity": round(spec, 4),
            "roc_auc": roc_auc,
            "average_precision": ap,
            "brier_score": brier,
        },
        "anticipation": {
            "alert_mae_s": round(float(np.mean(alert_errors)), 3) if alert_errors else None,
            "event_mae_s": round(float(np.mean(event_errors)), 3) if event_errors else None,
            "mtta_on_tp_s": round(float(np.mean(tta_tp)), 3) if tta_tp else None,
            "mtta_all_pos_s": round(float(np.mean(tta_all_pos)), 3) if tta_all_pos else None,
            "early_warning_rate_on_tp": (
                round(early_warnings / max(1, tp_with_alert), 4) if tp_with_alert else None
            ),
        },
        "efficiency": {
            "offline_early_exit_rate": round(early_exits / max(1, n), 4),
            "avg_vlm_calls_per_clip": round(avg_calls, 2),
            "avg_active_loops_per_clip": round(avg_loops, 2),
            "avg_end_to_end_runtime_s": round(avg_runtime, 2),
            "total_cost_inr": round(total_cost, 4),
            "cost_per_100_clips_inr": round((total_cost / max(1, n)) * 100.0, 2),
        },
        "light_stratification": strata,
        "_curves": {
            "fpr": fpr_arr.tolist(),
            "tpr": tpr_arr.tolist(),
            "pr_recall": rec_arr.tolist(),
            "pr_precision": prec_arr.tolist(),
        },
    }


def audit_active_vision_flips(
    swarm_data: Dict[str, Any], gt: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """Quantifies exact value added by Critic + Active Vision + Judge over Single-Pass Analyst."""
    escalated = 0
    loops_triggered = 0
    flips_total = 0
    flips_helpful = 0
    flips_harmful = 0
    flip_details: List[Dict[str, Any]] = []

    for cid, rec in sorted(swarm_data.items()):
        if cid not in gt or rec.get("path") != "SLOW_PATH_SWARM":
            continue
        escalated += 1
        loops = int(rec.get("loops_used", 0))
        if loops > 0:
            loops_triggered += 1

        analyst_pred = 1 if (rec.get("analyst_hypothesis") or {}).get("is_hazard_likely") else 0
        final_pred = int(rec["final_verdict"]["binary_label"])
        gt_label = int(gt[cid]["label"])

        if analyst_pred != final_pred:
            flips_total += 1
            helped = final_pred == gt_label
            if helped:
                flips_helpful += 1
            else:
                flips_harmful += 1
            flip_details.append(
                {
                    "clip_id": cid,
                    "gt_label": gt_label,
                    "analyst_pred": analyst_pred,
                    "final_pred": final_pred,
                    "final_prob": rec["final_verdict"]["probability"],
                    "loops_used": loops,
                    "outcome": "HELPFUL_FLIP" if helped else "HARMFUL_FLIP",
                }
            )

    return {
        "escalated_clips": escalated,
        "clips_using_active_vision": loops_triggered,
        "active_vision_rate_on_escalated": round(loops_triggered / max(1, escalated), 4),
        "flips_total": flips_total,
        "flips_helpful": flips_helpful,
        "flips_harmful": flips_harmful,
        "net_accuracy_gain_clips": flips_helpful - flips_harmful,
        "flip_details": flip_details,
    }


def run_scout_threshold_sweep(
    scout_data: Dict[str, Any], gt: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Sweeps Edge Scout escalation threshold tau offline to plot Recall vs Compute Savings."""
    thresholds = [1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.5, 4.0, 4.5]
    clip_ids = sorted(set(scout_data.keys()) & set(gt.keys()))
    rows: List[Dict[str, Any]] = []

    for tau in thresholds:
        tp = fp = tn = fn = 0
        for c in clip_ids:
            y = int(gt[c]["label"])
            p = 1 if float(scout_data[c]["peak_score"]) >= tau else 0
            if y == 1 and p == 1:
                tp += 1
            elif y == 0 and p == 1:
                fp += 1
            elif y == 0 and p == 0:
                tn += 1
            else:
                fn += 1
        rec = tp / max(1, tp + fn)
        far = fp / max(1, fp + tn)
        early_exit = (tn + fn) / max(1, len(clip_ids))
        rows.append(
            {
                "threshold": tau,
                "recall": round(rec, 4),
                "false_alarm_rate": round(far, 4),
                "offline_early_exit_rate": round(early_exit, 4),
                "escalated_count": tp + fp,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Publication-Ready Plots
# ---------------------------------------------------------------------------

def plot_pareto_frontier(reports: List[Dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    palette = ["#6c757d", "#2a9d8f", "#e9c46a", "#f4a261", "#d62828"]

    # Explicit non-overlapping label offsets keyed by substring
    offsets = {
        "Baseline A": (10, -24),
        "Baseline L": (10, -22),
        "Baseline B:": (10, 10),
        "Baseline B2": (10, 10),
        "Full Swarm": (-165, 14),
    }

    max_x = max(r["efficiency"]["cost_per_100_clips_inr"] for r in reports)
    for idx, r in enumerate(reports):
        cost100 = r["efficiency"]["cost_per_100_clips_inr"]
        f1 = r["detection"]["f1"]
        auc = r["detection"]["roc_auc"]
        ap = r["detection"]["average_precision"]
        color = palette[idx % len(palette)]
        is_swarm = "Full Swarm" in r["system"]
        ax.scatter(
            cost100,
            f1,
            s=220 if is_swarm else 130,
            color=color,
            marker="*" if is_swarm else "o",
            edgecolors="#111",
            zorder=4,
        )
        xytext = next((v for k, v in offsets.items() if k in r["system"]), (10, 8))
        ax.annotate(
            f"{r['system']}\n(F1={f1:.2f}, AP={ap:.2f}, AUC={auc:.2f}, ₹{cost100:.1f}/100)",
            (cost100, f1),
            textcoords="offset points",
            xytext=xytext,
            fontsize=8.3,
            fontweight="bold" if is_swarm else "normal",
        )

    ax.set_title(
        "Project Nexar (50-Clip Benchmark): Detection F1 vs. Cloud Spend Pareto Frontier",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Estimated Cloud API Spend per 100 Clips (INR ₹)", fontsize=10)
    ax.set_ylabel("Clip-Level F1 Score", fontsize=10)
    ax.set_xlim(-1.5, max_x + 5.0)
    ax.set_ylim(0.15, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=240)
    plt.close(fig)

def plot_roc_and_pr(reports: List[Dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    palette = ["#6c757d", "#2a9d8f", "#e9c46a", "#f4a261", "#d62828"]

    for idx, r in enumerate(reports):
        c = r["_curves"]
        color = palette[idx % len(palette)]
        lw = 2.6 if "Full Swarm" in r["system"] else 1.7
        ax1.plot(c["fpr"], c["tpr"], label=f"{r['system']} (AUC={r['detection']['roc_auc']:.3f})", color=color, linewidth=lw)
        ax2.plot(c["pr_recall"], c["pr_precision"], label=f"{r['system']} (AP={r['detection']['average_precision']:.3f})", color=color, linewidth=lw)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.35, label="Random (0.500)")
    ax1.set_title("ROC Curve (50 Stratified Nexar Clips)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FAR)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Precision-Recall Curve", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=240)
    plt.close(fig)


def plot_threshold_sweep(sweep_rows: List[Dict[str, Any]], out_path: Path) -> None:
    taus = [r["threshold"] for r in sweep_rows]
    recs = [r["recall"] for r in sweep_rows]
    exits = [r["offline_early_exit_rate"] for r in sweep_rows]
    fars = [r["false_alarm_rate"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(taus, recs, marker="o", color="#d62828", linewidth=2.2, label="Edge Recall (Positives Escalated)")
    ax.plot(taus, exits, marker="s", color="#2a9d8f", linewidth=2.2, label="Offline Early-Exit Rate (₹0.00 Savings)")
    ax.plot(taus, fars, marker="^", color="#457b9d", linestyle="--", linewidth=1.7, label="Raw Edge False-Alarm Rate (FAR)")
    ax.axvline(2.8, color="#1d3557", linestyle=":", linewidth=1.8, label="Operating Point (τ = 2.8)")

    ax.set_title("Local Edge Scout: Threshold Sweep (Recall vs. Offline Compute Savings)", fontweight="bold")
    ax.set_xlabel("Escalation Threshold (τ)")
    ax.set_ylabel("Rate (0.0 – 1.0)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown Table Formatter & CLI
# ---------------------------------------------------------------------------

def build_markdown_summary(
    reports: List[Dict[str, Any]],
    flip_audit: Optional[Dict[str, Any]],
    sweep_rows: List[Dict[str, Any]],
) -> str:
    lines = [
        "# Project Nexar — 50-Clip Controlled Ablation Summary",
        "",
        "| System | F1 | Prec | Recall | FAR | ROC-AUC | AP | Brier | Alert MAE | Event MAE | mTTA (TP) | Early-Exit | Cost/100 (₹) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        d, a, e = r["detection"], r["anticipation"], r["efficiency"]
        am = f"{a['alert_mae_s']:.2f}s" if a["alert_mae_s"] is not None else "—"
        em = f"{a['event_mae_s']:.2f}s" if a["event_mae_s"] is not None else "—"
        mtta = f"{a['mtta_on_tp_s']:.2f}s" if a["mtta_on_tp_s"] is not None else "—"
        lines.append(
            f"| **{r['system']}** | {d['f1']:.3f} | {d['precision']:.3f} | {d['recall']:.3f} | "
            f"{d['false_alarm_rate']:.3f} | {d['roc_auc']:.3f} | {d['average_precision']:.3f} | "
            f"{d['brier_score']:.3f} | {am} | {em} | {mtta} | "
            f"{e['offline_early_exit_rate']*100:.1f}% | ₹{e['cost_per_100_clips_inr']:.2f} |"
        )

    if flip_audit:
        lines += [
            "",
            "## Active-Vision & Cross-Family Critic Flip Audit",
            f"- Escalated clips audited: **{flip_audit['escalated_clips']}**",
            f"- Clips invoking Active Vision (`crop_and_zoom` / `expand_temporal`): **{flip_audit['clips_using_active_vision']}** ({flip_audit['active_vision_rate_on_escalated']*100:.1f}%)",
            f"- Total Analyst -> Judge flips: **{flip_audit['flips_total']}** "
            f"(Helpful: **{flip_audit['flips_helpful']}**, Harmful: **{flip_audit['flips_harmful']}**, "
            f"Net Gain: **{flip_audit['net_accuracy_gain_clips']:+d}** clips)",
        ]

    lines += [
        "",
        "## Edge Scout Threshold Sweep (50 Clips)",
        "| Threshold (τ) | Escalated | Edge Recall | Edge FAR | Offline Early-Exit |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in sweep_rows:
        lines.append(
            f"| {row['threshold']:.1f} | {row['escalated_count']}/50 | "
            f"{row['recall']*100:.1f}% | {row['false_alarm_rate']*100:.1f}% | "
            f"{row['offline_early_exit_rate']*100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Ticket 4: External Ground-Truth Benchmark Evaluation.")
    parser.add_argument("--gt", type=Path, default=Path("eval/ground_truth/nexar_50_gt.json"))
    parser.add_argument("--scout", type=Path, default=Path("data/workspace_cache/scout_50_summary.json"))
    parser.add_argument("--bonsai", type=Path, default=Path("data/workspace_cache/bonsai_50_results.json"))
    parser.add_argument("--uniform", type=Path, default=Path("data/workspace_cache/uniform_50_results.json"))
    parser.add_argument("--swarm", type=Path, default=Path("data/workspace_cache/swarm_50_results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    gt = _safe_load_json(args.gt)
    scout = _safe_load_json(args.scout)
    if not gt or not scout:
        raise FileNotFoundError("Both GT JSON and scout_50_summary.json are required.")

    reports: List[Dict[str, Any]] = []
    reports.append(evaluate_system("Baseline A: Edge Scout Only", _extract_edge_only(scout), gt))

    bonsai = _safe_load_json(args.bonsai)
    if bonsai:
        reports.append(
            evaluate_system(
                "Baseline L: Edge + Bonsai-2 4B (Local)",
                _extract_standard_system(bonsai, scout, include_scout_runtime=True),
                gt,
            )
        )

    uniform = _safe_load_json(args.uniform)
    if uniform:
        reports.append(
            evaluate_system(
                "Baseline B: Uniform-6 Cloud VLM",
                _extract_standard_system(uniform, scout, include_scout_runtime=False),
                gt,
            )
        )

    swarm = _safe_load_json(args.swarm)
    flip_audit = None
    if swarm:
        reports.append(
            evaluate_system(
                "Baseline B2: Edge + Single-Pass Qwen3.8",
                _extract_single_pass_from_swarm(swarm, scout),
                gt,
            )
        )
        reports.append(
            evaluate_system(
                "Full Swarm (Ours)",
                _extract_standard_system(swarm, scout, include_scout_runtime=True),
                gt,
            )
        )
        flip_audit = audit_active_vision_flips(swarm, gt)

    sweep_rows = run_scout_threshold_sweep(scout, gt)

    # Export JSON, Markdown, and 3 Publication Figures
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"

    plot_pareto_frontier(reports, fig_dir / "fig1_pareto_f1_cost.png")
    plot_roc_and_pr(reports, fig_dir / "fig2_roc_pr_curves.png")
    plot_threshold_sweep(sweep_rows, fig_dir / "fig3_scout_threshold_sweep.png")

    md_text = build_markdown_summary(reports, flip_audit, sweep_rows)
    md_path = args.out_dir / "benchmark_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    # Strip raw curve arrays only if desired? Keep them so Ticket 5 Streamlit can plot interactively!
    payload = {
        "systems": reports,
        "active_vision_flip_audit": flip_audit,
        "scout_threshold_sweep": sweep_rows,
    }
    json_path = args.out_dir / "benchmark_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n" + md_text)

    #print("\n" + md_text)
    print(f"Saved JSON report -> {json_path}")
    print(f"Saved Markdown    -> {md_path}")
    print(f"Saved 3 Figures   -> {fig_dir}")


if __name__ == "__main__":
    main()