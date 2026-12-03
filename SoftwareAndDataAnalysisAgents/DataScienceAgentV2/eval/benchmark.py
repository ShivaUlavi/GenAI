"""
Phase 2D Automated Headless Benchmark Harness for DataScienceAgentV2.

Runs the hardened Docker agent across the 15-dataset OpenML-CC18 + regression suite,
compares held-out test scores against FLAML on identical train/test splits, logs
complexity signals for calibrated routing, and outputs aggregate reliability,
offload, and energy-efficiency tables.

Usage examples:
  # 1) Full 15-dataset hybrid + AST sweep (recommended first run, ~20-30 min)
  python eval/benchmark.py --modes hybrid:ast_only

  # 2) Quick 3-dataset smoke test before the full sweep
  python eval/benchmark.py --modes hybrid:ast_only --limit 3

  # 3) Routing ablation on first 5 datasets (local vs hybrid vs cloud)
  python eval/benchmark.py --modes local:ast_only hybrid:ast_only cloud:ast_only --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_builder import run_headless_smoke_test
from src.telemetry import RunTelemetry

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = RESULTS_DIR / "phase2d_benchmark_results.csv"
FLAML_CACHE_PATH = RESULTS_DIR / "phase2d_flaml_baselines.json"
SUMMARY_MD_PATH = RESULTS_DIR / "phase2d_summary.md"

BENCHMARK_DATASETS: List[Dict[str, str]] = [
    {"path": "data/raw/Diabetes_Missing_Data.csv",    "target": "Class"},
    {"path": "data/raw/openml_credit_g.csv",          "target": "target"},
    {"path": "data/raw/openml_breast_w.csv",          "target": "target"},
    {"path": "data/raw/openml_wdbc.csv",              "target": "target"},
    {"path": "data/raw/openml_blood_transfusion.csv", "target": "target"},
    {"path": "data/raw/openml_ilpd.csv",              "target": "target"},
    {"path": "data/raw/openml_qsar_biodeg.csv",       "target": "target"},
    {"path": "data/raw/openml_tic_tac_toe.csv",       "target": "target"},
    {"path": "data/raw/openml_banknote.csv",          "target": "target"},
    {"path": "data/raw/openml_credit_approval.csv",   "target": "target"},
    {"path": "data/raw/openml_spambase.csv",          "target": "target"},
    {"path": "data/raw/openml_vehicle.csv",           "target": "target"},
    {"path": "data/raw/openml_cmc.csv",               "target": "target"},
    {"path": "data/raw/openml_steel_plates.csv",      "target": "target"},
    {"path": "data/raw/california_housing.csv",       "target": "MedHouseVal"},
]

CSV_FIELDS = [
    "dataset", "task_type", "coder_provider", "critic_provider", "sandbox_backend",
    "n_rows", "n_features", "n_num", "n_cat", "missing_ratio", "n_classes",
    "succeeded", "pass_at_1", "recovered_after_retry", "retry_count",
    "ast_catches", "llm_catches", "escalated_to_cloud", "resolved_purely_local",
    "leakage_free", "primary_metric_name", "agent_primary_score", "flaml_primary_score",
    "score_delta_vs_flaml", "agent_acc", "agent_f1", "agent_auc", "agent_rmse", "agent_r2",
    "wall_sec", "codegen_sec", "exec_sec",
    "local_tokens", "cloud_visible_tokens", "cloud_reasoning_tokens",
    "local_cpu_ram_joules", "gpu_est_joules", "cloud_est_mid_joules", "cloud_visible_only_mid_joules",
    "flaml_wall_sec", "flaml_cpu_ram_joules", "error_class", "thread_id",
]


def compute_complexity_signals(csv_path: Path, target_col: str) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    n_num = len(X.select_dtypes(include=["number"]).columns)
    n_cat = len(X.select_dtypes(exclude=["number"]).columns)
    miss_ratio = round(float(X.isna().sum().sum()) / max(1, X.size), 4)
    n_classes = int(y.nunique()) if y.nunique() <= 20 else 0
    return {
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "n_num": int(n_num),
        "n_cat": int(n_cat),
        "missing_ratio": miss_ratio,
        "n_classes": n_classes,
    }


def parse_agent_metrics(stdout_text: Optional[str]) -> Dict[str, Optional[float]]:
    if not stdout_text:
        return {"acc": None, "f1": None, "auc": None, "rmse": None, "r2": None}

    def _find(pattern: str) -> Optional[float]:
        m = re.search(pattern, stdout_text, flags=re.IGNORECASE)
        return round(float(m.group(1)), 4) if m else None

    return {
        "acc": _find(r"(?:Test\s+)?Accuracy[^0-9\-]*([0-9]*\.?[0-9]+)"),
        "f1": _find(r"(?:Test\s+)?(?:Macro\s+|Weighted\s+)?F1(?:\s*Score)?[^0-9\-]*([0-9]*\.?[0-9]+)"),
        "auc": _find(r"(?:Test\s+)?ROC[-_\s]?AUC[^0-9\-]*([0-9]*\.?[0-9]+)"),
        "rmse": _find(r"(?:Test\s+)?RMSE[^0-9\-]*([0-9]*\.?[0-9]+)"),
        "r2": _find(r"(?:Test\s+)?R2(?:\s*Score)?[^0-9\-]*(-?[0-9]*\.?[0-9]+)"),
    }


def run_flaml_baseline(
    dataset_name: str,
    train_path: str,
    test_path: str,
    target_col: str,
    task_type: str,
    time_budget: int = 30,
) -> Dict[str, Any]:
    cache: Dict[str, Any] = {}
    if FLAML_CACHE_PATH.exists():
        cache = json.loads(FLAML_CACHE_PATH.read_text(encoding="utf-8"))
    if dataset_name in cache:
        return cache[dataset_name]

    from flaml import AutoML

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train, y_train = train_df.drop(columns=[target_col]), train_df[target_col]
    X_test, y_test = test_df.drop(columns=[target_col]), test_df[target_col]

    for col in X_train.select_dtypes(include=["object"]).columns:
        X_train[col] = X_train[col].astype("category")
        X_test[col] = X_test[col].astype("category")

    flaml_task = "regression" if task_type == "regression" else "classification"
    automl = AutoML()

    tel = RunTelemetry(country_iso_code="IND")
    tel.start()
    try:
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            task=flaml_task,
            time_budget=time_budget,
            verbose=0,
            seed=42,
        )
        y_pred = automl.predict(X_test)
        metrics: Dict[str, Any] = {"best_estimator": getattr(automl, "best_estimator", "unknown")}

        if task_type == "regression":
            metrics["rmse"] = round(float(root_mean_squared_error(y_test, y_pred)), 4)
            metrics["mae"] = round(float(mean_absolute_error(y_test, y_pred)), 4)
            metrics["r2"] = round(float(r2_score(y_test, y_pred)), 4)
            metrics["primary_metric_name"] = "R2"
            metrics["primary_score"] = metrics["r2"]
        else:
            metrics["acc"] = round(float(accuracy_score(y_test, y_pred)), 4)
            avg = "binary" if task_type == "binary_classification" else "weighted"
            metrics["f1"] = round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4)
            try:
                y_prob = automl.predict_proba(X_test)
                if task_type == "binary_classification":
                    metrics["auc"] = round(float(roc_auc_score(y_test, y_prob[:, 1])), 4)
                else:
                    metrics["auc"] = round(float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")), 4)
            except Exception:
                metrics["auc"] = None
            metrics["primary_metric_name"] = "ROC-AUC" if metrics["auc"] is not None else "F1"
            metrics["primary_score"] = metrics["auc"] if metrics["auc"] is not None else metrics["f1"]
    finally:
        rep = tel.stop()

    metrics["wall_sec"] = rep["workload_wall_seconds"]
    metrics["cpu_ram_joules"] = rep["local_hardware_energy"].get("codecarbon_reported_total_joules", 0.0)

    cache[dataset_name] = metrics
    FLAML_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return metrics


def load_completed_keys() -> set[Tuple[str, str, str]]:
    done: set[Tuple[str, str, str]] = set()
    if not CSV_PATH.exists():
        return done
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            done.add((row["dataset"], row["coder_provider"], row["critic_provider"]))
    return done


def append_csv_row(row: Dict[str, Any]) -> None:
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in CSV_FIELDS})


def write_markdown_summary() -> None:
    if not CSV_PATH.exists():
        return
    df = pd.read_csv(CSV_PATH)
    lines = ["# DataScienceAgentV2 — Phase 2D Benchmark Summary\n"]

    lines.append("## Aggregate Metrics by Configuration\n")
    lines.append(
        "| Mode (Coder / Critic) | Runs | Pass@1 | Overall Success | Post-Retry Recovery | "
        "AST Catch Rate | Local Offload | Mean Δ vs FLAML | Avg Local J | Avg Cloud Reasoning Tok |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for (coder, critic), grp in df.groupby(["coder_provider", "critic_provider"]):
        n = len(grp)
        pass1 = grp["pass_at_1"].mean() * 100
        succ = grp["succeeded"].mean() * 100
        failed_first = grp[~grp["pass_at_1"]]
        rec = (failed_first["recovered_after_retry"].mean() * 100) if len(failed_first) > 0 else 100.0
        ast_rate = (grp["ast_catches"] > 0).mean() * 100
        local_off = grp["resolved_purely_local"].mean() * 100
        delta = grp["score_delta_vs_flaml"].dropna().mean()
        delta_str = f"{delta:+.4f}" if pd.notna(delta) else "N/A"
        avg_j = grp["local_cpu_ram_joules"].mean()
        avg_rtok = grp["cloud_reasoning_tokens"].mean()
        lines.append(
            f"| `{coder}` / `{critic}` | {n} | {pass1:.1f}% | {succ:.1f}% | {rec:.1f}% | "
            f"{ast_rate:.1f}% | {local_off:.1f}% | {delta_str} | {avg_j:.1f} J | {avg_rtok:.0f} |"
        )

    lines.append("\n## Per-Dataset Results\n")
    lines.append(
        "| Dataset | Task | Mode | Succeeded | Retries | AST Catches | Local Only | Metric | Agent | FLAML | Δ | Local J | Wall (s) |"
    )
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df.iterrows():
        d_str = f"{r['score_delta_vs_flaml']:+.4f}" if pd.notna(r["score_delta_vs_flaml"]) else "N/A"
        a_str = f"{r['agent_primary_score']:.4f}" if pd.notna(r["agent_primary_score"]) else "N/A"
        f_str = f"{r['flaml_primary_score']:.4f}" if pd.notna(r["flaml_primary_score"]) else "N/A"
        lines.append(
            f"| `{r['dataset']}` | {r['task_type']} | `{r['coder_provider']}/{r['critic_provider']}` | "
            f"{r['succeeded']} | {r['retry_count']} | {r['ast_catches']} | {r['resolved_purely_local']} | "
            f"{r['primary_metric_name']} | {a_str} | {f_str} | {d_str} | {r['local_cpu_ram_joules']:.1f} | {r['wall_sec']:.1f} |"
        )

    md_text = "\n".join(lines) + "\n"
    SUMMARY_MD_PATH.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"Saved Markdown summary -> {SUMMARY_MD_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2D OpenML-CC18 Benchmark Harness")
    parser.add_argument("--modes", nargs="+", default=["hybrid:ast_only"], help="List of coder:critic pairs")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N datasets")
    parser.add_argument("--flaml-budget", type=int, default=30, help="FLAML time budget (seconds)")
    parser.add_argument("--skip-flaml", action="store_true", help="Skip FLAML baseline comparison")
    args = parser.parse_args()

    datasets = BENCHMARK_DATASETS[: args.limit] if args.limit else BENCHMARK_DATASETS
    completed = load_completed_keys()

    for mode_spec in args.modes:
        coder_provider, critic_provider = mode_spec.split(":", 1)
        for ds in datasets:
            ds_path = PROJECT_ROOT / ds["path"]
            ds_name = ds_path.name
            if not ds_path.exists():
                print(f"[SKIP] Missing dataset: {ds_path}")
                continue
            if (ds_name, coder_provider, critic_provider) in completed:
                print(f"[RESUME-SKIP] Already logged: {ds_name} ({coder_provider}/{critic_provider})")
                continue

            print(f"\n>>> BENCHMARKING {ds_name} | coder={coder_provider} | critic={critic_provider} | sandbox=docker")
            signals = compute_complexity_signals(ds_path, ds["target"])

            rec = run_headless_smoke_test(
                dataset_path=ds["path"],
                target_column=ds["target"],
                coder_provider=coder_provider,
                critic_provider=critic_provider,
                sandbox_backend="docker",
                hitl_policy={
                    "Imputation": "KNN",
                    "Encoding": "OneHotEncoding",
                    "Scaling": "StandardScaler",
                    "Model Architecture": "Gradient Boosting",
                    "Hyperparameter Tuning": "RandomizedSearchCV",
                },
            )

            flaml_res: Dict[str, Any] = {}
            if not args.skip_flaml and rec.get("train_path") and rec.get("test_path"):
                print(f"  Running FLAML baseline ({args.flaml_budget}s) on identical splits...")
                flaml_res = run_flaml_baseline(
                    dataset_name=ds_name,
                    train_path=rec["train_path"],
                    test_path=rec["test_path"],
                    target_col=ds["target"],
                    task_type=rec.get("task_type") or "binary_classification",
                    time_budget=args.flaml_budget,
                )

            parsed = parse_agent_metrics(rec.get("model_metrics"))
            task_type = rec.get("task_type") or "binary_classification"
            if task_type == "regression":
                p_name, a_score = "R2", parsed["r2"]
            else:
                p_name = "ROC-AUC" if parsed["auc"] is not None else "F1"
                a_score = parsed["auc"] if parsed["auc"] is not None else parsed["f1"]

            #f_score = flaml_res.get("primary_score")
            #delta = round(a_score - f_score, 4) if (a_score is not None and f_score is not None) else None
            metric_key_map = {"ROC-AUC": "auc", "F1": "f1", "R2": "r2", "Accuracy": "acc"}
            matched_key = metric_key_map.get(p_name)
            f_score = flaml_res.get(matched_key) if matched_key else flaml_res.get("primary_score")
            delta = round(a_score - f_score, 4) if (a_score is not None and f_score is not None) else None

            tel = rec["telemetry"]
            tok = tel["tokens"]
            err_text = rec.get("execution_error") or ""
            err_class = err_text.splitlines()[-1].split(":")[0] if err_text else "None"

            succeeded = bool(rec["succeeded"])
            retries = int(rec.get("retry_count") or 0)
            escalated = bool(rec.get("escalated_to_cloud", False))
            resolved_local = succeeded and (coder_provider != "cloud") and (not escalated)

            row = {
                "dataset": ds_name,
                "task_type": task_type,
                "coder_provider": coder_provider,
                "critic_provider": critic_provider,
                "sandbox_backend": "docker",
                **signals,
                "succeeded": succeeded,
                "pass_at_1": succeeded and retries == 0,
                "recovered_after_retry": succeeded and retries > 0,
                "retry_count": retries,
                "ast_catches": int(rec.get("ast_catches") or 0),
                "llm_catches": int(rec.get("llm_catches") or 0),
                "escalated_to_cloud": escalated,
                "resolved_purely_local": resolved_local,
                "leakage_free": succeeded,
                "primary_metric_name": p_name,
                "agent_primary_score": a_score,
                "flaml_primary_score": f_score,
                "score_delta_vs_flaml": delta,
                "agent_acc": parsed["acc"],
                "agent_f1": parsed["f1"],
                "agent_auc": parsed["auc"],
                "agent_rmse": parsed["rmse"],
                "agent_r2": parsed["r2"],
                "wall_sec": tel["workload_wall_seconds"],
                "codegen_sec": tel["stage_seconds"].get("codegen", 0.0),
                "exec_sec": tel["stage_seconds"].get("execution", 0.0),
                "local_tokens": tok["local_total"],
                "cloud_visible_tokens": tok["cloud_total"],
                "cloud_reasoning_tokens": tok.get("cloud_reasoning", 0),
                "local_cpu_ram_joules": tel["local_hardware_energy"].get("codecarbon_reported_total_joules", 0.0),
                "gpu_est_joules": tel["gpu_telemetry"].get("gpu_estimated_joules_tdp_model", 0.0),
                "cloud_est_mid_joules": tel["cloud_api_estimated_energy"].get("mid_joules", 0.0),
                "cloud_visible_only_mid_joules": tel["cloud_api_estimated_energy"].get("visible_only_mid_joules", 0.0),
                "flaml_wall_sec": flaml_res.get("wall_sec"),
                "flaml_cpu_ram_joules": flaml_res.get("cpu_ram_joules"),
                "error_class": err_class,
                "thread_id": rec["thread_id"],
            }
            append_csv_row(row)
            completed.add((ds_name, coder_provider, critic_provider))

    write_markdown_summary()


if __name__ == "__main__":
    main()