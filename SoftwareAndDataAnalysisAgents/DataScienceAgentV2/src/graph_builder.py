"""
Cyclic LangGraph orchestrator for DataScienceAgentV2 with Time/Token/Energy telemetry
and dual-backend execution sandboxing (subprocess vs. hardened Docker).

Flow:
  START -> run_eda_and_split -> ask_imputation -> ask_encoding -> ask_scaling
        -> ask_model -> ask_tuning -> generate_training_code -> code_critic
        -> [approved] execute_training -> [success] END
        -> [rejected / runtime error & retries < max_retries] generate_training_code
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional

# Allow direct execution via `python src/graph_builder.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.critic import code_critic_node
from src.nodes import (
    ask_encoding_node,
    ask_imputation_node,
    ask_model_type_node,
    ask_scaling_node,
    ask_tuning_node,
    eda_and_split_node,
    execute_training_node,
    generate_training_code_node,
)
from src.sandbox import DEFAULT_DOCKER_IMAGE, execute_python_script
from src.state import DataScienceState, SandboxBackend
from src.telemetry import RunTelemetry, active_telemetry


def route_after_critic(
    state: DataScienceState,
) -> Literal["execute_training", "generate_training_code", "__end__"]:
    if state.get("critic_passed"):
        return "execute_training"
    if state.get("retry_count", 0) < state.get("max_retries", 3):
        print(
            f"[ROUTER] Critic rejected -> retrying codegen "
            f"({state.get('retry_count')}/{state.get('max_retries')})"
        )
        return "generate_training_code"
    print("[ROUTER] Max retries exhausted during critic stage -> ending run.")
    return END


def route_after_execution(
    state: DataScienceState,
) -> Literal["generate_training_code", "__end__"]:
    if not state.get("execution_error"):
        return END
    if state.get("retry_count", 0) < state.get("max_retries", 3):
        print(
            f"[ROUTER] Runtime error -> retrying codegen "
            f"({state.get('retry_count')}/{state.get('max_retries')})"
        )
        return "generate_training_code"
    print("[ROUTER] Max retries exhausted during execution -> ending run.")
    return END


def build_graph(checkpointer=None):
    builder = StateGraph(DataScienceState)

    # Phase 2A + HITL nodes
    builder.add_node("run_eda_and_split", eda_and_split_node)
    builder.add_node("ask_imputation", ask_imputation_node)
    builder.add_node("ask_encoding", ask_encoding_node)
    builder.add_node("ask_scaling", ask_scaling_node)
    builder.add_node("ask_model", ask_model_type_node)
    builder.add_node("ask_tuning", ask_tuning_node)

    # Phase 2B/2C cyclic generation -> critic -> execution nodes
    builder.add_node("generate_training_code", generate_training_code_node)
    builder.add_node("code_critic", code_critic_node)
    builder.add_node("execute_training", execute_training_node)

    # Sequential flow up to code generation
    builder.add_edge(START, "run_eda_and_split")
    builder.add_edge("run_eda_and_split", "ask_imputation")
    builder.add_edge("ask_imputation", "ask_encoding")
    builder.add_edge("ask_encoding", "ask_scaling")
    builder.add_edge("ask_scaling", "ask_model")
    builder.add_edge("ask_model", "ask_tuning")
    builder.add_edge("ask_tuning", "generate_training_code")
    builder.add_edge("generate_training_code", "code_critic")

    # Bounded cyclic routing
    builder.add_conditional_edges("code_critic", route_after_critic)
    builder.add_conditional_edges("execute_training", route_after_execution)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


agent_graph = build_graph()


def run_headless_smoke_test(
    dataset_path: str = "data/raw/Diabetes_Missing_Data.csv",
    target_column: str = "Class",
    coder_provider: str = "hybrid",
    critic_provider: str = "ast_only",
    sandbox_backend: SandboxBackend = "docker",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    hybrid_local_attempts: int = 1,
    hitl_policy: Optional[Dict[str, str]] = None,
    save_result: bool = True,
) -> Dict[str, Any]:
    """Runs the full graph end-to-end with auto-HITL + full Time/Token/Energy telemetry."""
    policy = {
        "Imputation": "KNN",
        "Encoding": "OneHotEncoding",
        "Scaling": "StandardScaler",
        "Model Architecture": "Gradient Boosting",
        "Hyperparameter Tuning": "RandomizedSearchCV",
    }
    if hitl_policy:
        policy.update(hitl_policy)

    run_ts = time.strftime("%Y%m%d_%H%M%S")
    stem = Path(dataset_path).stem
    thread_id = f"v2_{stem}_{coder_provider}_{critic_provider}_{sandbox_backend}_{run_ts}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: DataScienceState = {
        "dataset_path": dataset_path,
        "target_column": target_column,
        "coder_provider": coder_provider,
        "critic_provider": critic_provider,
        "sandbox_backend": sandbox_backend,
        "docker_image": docker_image,
        "hybrid_local_attempts": hybrid_local_attempts,
        "max_retries": 3,
    }

    telemetry = RunTelemetry(country_iso_code="IND")
    telemetry.start()
    try:
        with active_telemetry(telemetry):
            payload: Any = initial_state
            while True:
                interrupted = False
                for event in agent_graph.stream(payload, config=config):
                    if "__interrupt__" in event:
                        intr_obj = event["__interrupt__"][0]
                        question = intr_obj.value.get("question", "")
                        options = intr_obj.value.get("options", [])
                        answer = options[0]
                        for key, val in policy.items():
                            if key.lower() in question.lower():
                                answer = val
                                break
                        print(f"[AUTO-HITL] {question} -> {answer}")
                        payload = Command(resume=answer)
                        interrupted = True
                        break
                if not interrupted:
                    break
    finally:
        tel_report = telemetry.stop()

    final_state = dict(agent_graph.get_state(config).values)
    succeeded = bool(final_state.get("saved_model_path") and not final_state.get("execution_error"))

    print("\n================ FINAL V2 RUN SUMMARY ================")
    print("Task Succeeded:      ", succeeded)
    print("Dataset / Task Type: ", f"{Path(dataset_path).name} ({final_state.get('task_type')})")
    print("Coder / Critic Mode: ", f"{coder_provider} / {critic_provider}")
    print("Sandbox Backend:     ", sandbox_backend)
    print("Escalated to Cloud:  ", final_state.get("escalated_to_cloud", False))
    print("Retries Used:        ", final_state.get("retry_count"))
    print("AST / LLM Catches:   ", f"{final_state.get('ast_catches')} / {final_state.get('llm_catches')}")
    print("Critic Parse Status: ", final_state.get("critic_parse_status"))
    print("Execution Error:     ", final_state.get("execution_error"))
    print("Saved Model:         ", final_state.get("saved_model_path"))
    print("Exported Script:     ", final_state.get("exported_script_path"))
    print("Metrics:\n", final_state.get("model_metrics"))

    print("---------------- TELEMETRY & ENERGY ------------------")
    print("Workload Wall Time:  ", f"{tel_report['workload_wall_seconds']}s (tracker overhead: {tel_report['tracker_overhead_seconds']}s)")
    print("Stage Timings (s):   ", tel_report["stage_seconds"])
    print("Tokens:              ", tel_report["tokens"])
    print("Local CPU/RAM (EMI): ", tel_report["local_hardware_energy"])
    print("GPU Telemetry:       ", tel_report["gpu_telemetry"])
    print("Cloud Est. Energy:   ", tel_report["cloud_api_estimated_energy"])
    print("======================================================\n")

    record = {
        "thread_id": thread_id,
        "succeeded": succeeded,
        "dataset": Path(dataset_path).name,
        "target_column": target_column,
        "task_type": final_state.get("task_type"),
        "model_type": final_state.get("model_type"),
        "coder_provider": coder_provider,
        "critic_provider": critic_provider,
        "sandbox_backend": sandbox_backend,
        "escalated_to_cloud": final_state.get("escalated_to_cloud", False),
        "retry_count": final_state.get("retry_count"),
        "ast_catches": final_state.get("ast_catches"),
        "llm_catches": final_state.get("llm_catches"),
        "critic_parse_status": final_state.get("critic_parse_status"),
        "execution_error": final_state.get("execution_error"),
        "train_path": final_state.get("train_path"),
        "test_path": final_state.get("test_path"),
        "imputation_strategy": final_state.get("imputation_strategy"),
        "encoding_strategy": final_state.get("encoding_strategy"),
        "scaling_strategy": final_state.get("scaling_strategy"),
        "tuning_strategy": final_state.get("tuning_strategy"),
        "saved_model_path": final_state.get("saved_model_path"),
        "exported_script_path": final_state.get("exported_script_path"),
        "model_metrics": final_state.get("model_metrics"),
        "telemetry": tel_report,
    }

    if save_result:
        results_dir = _PROJECT_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out_file = results_dir / f"{thread_id}.json"
        out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Saved telemetry JSON -> {out_file}")

    return record


def _strip_injected_header(script_text: str) -> str:
    """Removes the auto-injected variable header so the same code body can run across backends."""
    marker = "# --- End auto-injected configuration ---"
    if marker in script_text:
        return script_text.split(marker, 1)[1].lstrip("\r\n")
    return script_text


def run_sandbox_ab_benchmark(
    dataset_path: str = "data/raw/Diabetes_Missing_Data.csv",
    target_column: str = "Class",
    coder_provider: str = "cloud",
    critic_provider: str = "ast_only",
    hitl_policy: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Runs a two-part Phase 2C A/B comparison (subprocess vs. docker):
      Part 1: Full end-to-end LangGraph run on each backend.
      Part 2: Controlled same-script execution benchmark (eliminates LLM variance).
    """
    print("\n================ PHASE 2C: SUBPROCESS vs DOCKER A/B BENCHMARK ================\n")

    print(">>> [PART 1A] End-to-End Graph Run: backend='subprocess'")
    e2e_sub = run_headless_smoke_test(
        dataset_path=dataset_path,
        target_column=target_column,
        coder_provider=coder_provider,
        critic_provider=critic_provider,
        sandbox_backend="subprocess",
        hitl_policy=hitl_policy,
    )

    print(">>> [PART 1B] End-to-End Graph Run: backend='docker'")
    e2e_doc = run_headless_smoke_test(
        dataset_path=dataset_path,
        target_column=target_column,
        coder_provider=coder_provider,
        critic_provider=critic_provider,
        sandbox_backend="docker",
        hitl_policy=hitl_policy,
    )

    # Part 2: Controlled Same-Script Micro-Benchmark (zero LLM generation variance)
    controlled: Dict[str, Any] = {}
    ref_run = e2e_sub if (e2e_sub.get("succeeded") and e2e_sub.get("exported_script_path")) else e2e_doc
    if ref_run.get("exported_script_path") and Path(ref_run["exported_script_path"]).exists():
        raw_script = Path(ref_run["exported_script_path"]).read_text(encoding="utf-8")
        clean_body = _strip_injected_header(raw_script)

        injected_vars = {
            "train_path": ref_run["train_path"],
            "test_path": ref_run["test_path"],
            "target_column": ref_run["target_column"],
            "task_type": ref_run["task_type"],
            "imputation_strategy": ref_run["imputation_strategy"],
            "encoding_strategy": ref_run["encoding_strategy"],
            "scaling_strategy": ref_run["scaling_strategy"],
            "tuning_strategy": ref_run["tuning_strategy"],
            "output_model_path": ref_run["saved_model_path"],
        }

        for backend_name in ("subprocess", "docker"):
            print(f">>> [PART 2] Controlled Identical-Script Execution: backend='{backend_name}'")
            tel = RunTelemetry(country_iso_code="IND")
            tel.start()
            try:
                with tel.track_stage("execution"):
                    res = execute_python_script(
                        code=clean_body,
                        injected_vars=injected_vars,
                        timeout=360,
                        backend=backend_name,
                    )
            finally:
                rep = tel.stop()

            controlled[backend_name] = {
                "success": res["success"],
                "duration_sec": res["duration_sec"],
                "stdout": res["stdout"],
                "stderr": res["stderr"],
                "telemetry": rep,
            }

    # Print side-by-side summary
    print("\n================ PHASE 2C A/B COMPARISON TABLE ================")
    print(f"{'Metric':<34} | {'Subprocess':<16} | {'Docker':<16}")
    print("-" * 72)
    print(
        f"{'E2E Succeeded':<34} | {str(e2e_sub['succeeded']):<16} | {str(e2e_doc['succeeded']):<16}"
    )
    print(
        f"{'E2E Workload Wall Time (s)':<34} | "
        f"{e2e_sub['telemetry']['workload_wall_seconds']:<16} | "
        f"{e2e_doc['telemetry']['workload_wall_seconds']:<16}"
    )
    print(
        f"{'E2E Execution Stage Only (s)':<34} | "
        f"{e2e_sub['telemetry']['stage_seconds'].get('execution', 0.0):<16} | "
        f"{e2e_doc['telemetry']['stage_seconds'].get('execution', 0.0):<16}"
    )
    print(
        f"{'E2E CPU/RAM Energy (J)':<34} | "
        f"{e2e_sub['telemetry']['local_hardware_energy'].get('codecarbon_reported_total_joules', 0.0):<16} | "
        f"{e2e_doc['telemetry']['local_hardware_energy'].get('codecarbon_reported_total_joules', 0.0):<16}"
    )

    if "subprocess" in controlled and "docker" in controlled:
        c_sub = controlled["subprocess"]
        c_doc = controlled["docker"]
        sub_j = c_sub["telemetry"]["local_hardware_energy"].get("codecarbon_reported_total_joules", 0.0)
        doc_j = c_doc["telemetry"]["local_hardware_energy"].get("codecarbon_reported_total_joules", 0.0)
        delta_s = round(c_doc["duration_sec"] - c_sub["duration_sec"], 3)
        delta_j = round(doc_j - sub_j, 2)
        print("-" * 72)
        print(f"{'Same-Script Succeeded':<34} | {str(c_sub['success']):<16} | {str(c_doc['success']):<16}")
        print(f"{'Same-Script Execution Time (s)':<34} | {c_sub['duration_sec']:<16} | {c_doc['duration_sec']:<16}")
        print(f"{'Same-Script CPU/RAM Energy (J)':<34} | {sub_j:<16} | {doc_j:<16}")
        print(f"{'Docker Security Tax (Delta)':<34} | {f'+{delta_s}s / +{delta_j} J' if delta_s >= 0 else f'{delta_s}s / {delta_j} J'}")
    print("===============================================================\n")

    ab_summary = {
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "dataset": Path(dataset_path).name,
        "end_to_end": {"subprocess": e2e_sub, "docker": e2e_doc},
        "controlled_same_script": controlled,
    }
    results_dir = _PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ab_file = results_dir / f"phase2c_sandbox_ab_{Path(dataset_path).stem}_{ab_summary['timestamp']}.json"
    ab_file.write_text(json.dumps(ab_summary, indent=2), encoding="utf-8")
    print(f"Saved A/B benchmark summary -> {ab_file}")
    return ab_summary


if __name__ == "__main__":
    run_headless_smoke_test(
        dataset_path="data/raw/Diabetes_Missing_Data.csv",
        target_column="Class",
        coder_provider="hybrid",
        critic_provider="ast_only",
        sandbox_backend="docker",
    )