"""
1) Repairs multiclass FLAML metric matching in results/phase2d_benchmark_results.csv
   and regenerates results/phase2d_summary.md (no re-running required).
2) Audits saved hybrid JSONs to check whether qwen2.5-coder:3b hit the num_predict=1536 cap.
3) With --probe, runs local codegen + Tier 1 AST critic (no Docker, no cloud) on 3 datasets
   to print the exact AST rejection reasons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.benchmark import CSV_PATH, FLAML_CACHE_PATH, RESULTS_DIR, write_markdown_summary

METRIC_KEY_MAP = {"ROC-AUC": "auc", "F1": "f1", "R2": "r2", "Accuracy": "acc"}


def repair_csv_and_summary() -> None:
    df = pd.read_csv(CSV_PATH)
    flaml = json.loads(FLAML_CACHE_PATH.read_text(encoding="utf-8"))

    fixed_rows = 0
    for idx, row in df.iterrows():
        ds = row["dataset"]
        p_name = row["primary_metric_name"]
        a_score = row["agent_primary_score"]
        if ds not in flaml or pd.isna(a_score):
            continue
        matched_key = METRIC_KEY_MAP.get(p_name)
        new_f = flaml[ds].get(matched_key) if matched_key else flaml[ds].get("primary_score")
        if new_f is not None:
            old_f = row["flaml_primary_score"]
            if pd.isna(old_f) or round(float(old_f), 4) != round(float(new_f), 4):
                fixed_rows += 1
            df.at[idx, "flaml_primary_score"] = round(float(new_f), 4)
            df.at[idx, "score_delta_vs_flaml"] = round(float(a_score) - float(new_f), 4)

    df.to_csv(CSV_PATH, index=False)
    print(f"Repaired {fixed_rows} row(s) in {CSV_PATH.name}.")
    write_markdown_summary()


def audit_local_calls() -> None:
    print("\n=== Saved Hybrid Run Local-Coder Token Audit ===")
    print(f"{'Dataset':<32} | {'In Tok':>6} | {'Out Tok':>7} | {'Lat (s)':>7} | {'Hit 1536 Cap?':<14}")
    print("-" * 78)

    df = pd.read_csv(CSV_PATH)
    for _, row in df[df["coder_provider"] == "hybrid"].iterrows():
        json_path = RESULTS_DIR / f"{row['thread_id']}.json"
        if not json_path.exists():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        local_calls = [
            c for c in data.get("telemetry", {}).get("llm_calls", [])
            if c.get("provider") == "local"
        ]
        for c in local_calls:
            out_tok = int(c.get("output_tokens", 0))
            in_tok = int(c.get("input_tokens", 0))
            lat = float(c.get("latency_sec", 0.0))
            capped = "YES (TRUNCATED)" if out_tok >= 1500 else "No"
            print(f"{row['dataset']:<32} | {in_tok:>6} | {out_tok:>7} | {lat:>7.1f} | {capped:<14}")


def probe_local_ast_reasons() -> None:
    from src.critic import code_critic_node
    from src.nodes import eda_and_split_node, generate_training_code_node

    probe_targets = [
        ("data/raw/Diabetes_Missing_Data.csv", "Class"),
        ("data/raw/openml_credit_g.csv", "target"),
        ("data/raw/openml_cmc.csv", "target"),
    ]

    print("\n=== Live Local-Only AST Diagnostic Probe (No Docker / No Cloud) ===")
    for ds_path, target_col in probe_targets:
        print(f"\n>>> Probing {ds_path} (target={target_col})")
        state = {
            "dataset_path": ds_path,
            "target_column": target_col,
            "coder_provider": "local",
            "critic_provider": "ast_only",
            "sandbox_backend": "docker",
            "retry_count": 0,
            "max_retries": 1,
            "imputation_strategy": "KNN",
            "encoding_strategy": "OneHotEncoding",
            "scaling_strategy": "StandardScaler",
            "model_type": "Gradient Boosting",
            "tuning_strategy": "RandomizedSearchCV",
        }
        state.update(eda_and_split_node(state))
        state.update(generate_training_code_node(state))
        critic_out = code_critic_node(state)

        code_lines = (state.get("generated_code") or "").splitlines()
        print("  AST Passed:     ", critic_out.get("critic_passed"))
        print("  Critic Source:  ", critic_out.get("critic_source"))
        print("  Critic Feedback:", critic_out.get("critic_feedback"))
        print(f"  Code Lines:      {len(code_lines)}")
        if code_lines:
            print("  Last 5 lines:\n    " + "\n    ".join(code_lines[-5:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Run live local AST probe on 3 datasets (~2-3 min)")
    args = parser.parse_args()

    repair_csv_and_summary()
    audit_local_calls()
    if args.probe:
        probe_local_ast_reasons()