# src/swarm/graph.py
"""
Ticket 3: LangGraph StateGraph wiring and CLI runner for the Project Nexar Swarm.
Routes:
  START -> analyst -> critic --(NEED_MORE_EVIDENCE & loops left)--> active_vision_tool -> critic
                             --(SUPPORT / CHALLENGE / budget hit)--> judge -> END
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Literal

from langgraph.graph import END, START, StateGraph

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.swarm.nodes import (
    active_vision_tool_node,
    analyst_node,
    critic_node,
    judge_node,
)
from src.swarm.state import TriageState

def route_after_analyst(
    state: TriageState,
) -> Literal["active_vision_tool", "critic"]:
    """
    Physics- and uncertainty-gated active-vision router.
    Triggers a free local OpenCV high-res crop before the Critic runs whenever:
      - Analyst flags a hazard with moderate confidence (< 0.75) OR low ego-motion jerk (< 1.0)
      - Analyst predicts normal despite an extreme Edge Scout anomaly (peak_score >= 4.5)
    """
    hyp = state.get("analyst_hypothesis") or {}
    sig = state.get("scout_signal_summary") or {}
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(state.get("max_loops", 2))

    if loop_count >= max_loops:
        return "critic"

    is_hazard = bool(hyp.get("is_hazard_likely", False))
    conf = float(hyp.get("confidence", 0.0))
    ego_jerk_z = float(sig.get("peak_z_jerk_at_peak", 0.0))
    peak_score = float(state.get("scout_peak_score", 0.0))

    if is_hazard and (conf < 0.75 or ego_jerk_z < 1.0):
        return "active_vision_tool"
    if (not is_hazard) and peak_score >= 4.5:
        return "active_vision_tool"
    return "critic"



def route_after_critic(
    state: TriageState,
) -> Literal["active_vision_tool", "judge"]:
    """Conditional edge deciding whether to execute an active-vision tool or go to Judge."""
    review = state.get("critic_review") or {}
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(state.get("max_loops", 2))

    if (
        review.get("stance") == "NEED_MORE_EVIDENCE"
        and review.get("tool_request") is not None
        and loop_count < max_loops
    ):
        return "active_vision_tool"
    return "judge"


def build_swarm_graph():
    """Compiles the LangGraph Multi-Agent Spatio-Temporal Triage Swarm."""
    builder = StateGraph(TriageState)

    builder.add_node("analyst", analyst_node)
    builder.add_node("critic", critic_node)
    builder.add_node("active_vision_tool", active_vision_tool_node)
    builder.add_node("judge", judge_node)

    builder.add_edge(START, "analyst")
    #builder.add_edge("analyst", "critic")
    builder.add_conditional_edges(
        "analyst",
        route_after_analyst,
        {
            "active_vision_tool": "active_vision_tool",
            "critic": "critic",
        },
    )
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "active_vision_tool": "active_vision_tool",
            "judge": "judge",
        },
    )
    builder.add_edge("active_vision_tool", "critic")
    builder.add_edge("judge", END)

    return builder.compile()


def run_swarm_on_scout_report(
    graph: Any,
    scout_rep: Dict[str, Any],
    max_loops: int = 2,
) -> Dict[str, Any]:
    """
    Runs the LangGraph swarm on a single escalated ScoutReport dict.
    Early-exited clips bypass all cloud VLMs at INR 0.00.
    """
    cid = scout_rep["clip_id"]
    if scout_rep.get("decision") != "ESCALATE_TO_SWARM":
        # Map sub-threshold Edge Scout score to a low calibrated probability [0.02, 0.25]
        thr = max(0.1, float(scout_rep.get("escalate_threshold", 2.8)))
        norm_p = min(0.25, max(0.02, 0.25 * (float(scout_rep.get("peak_score", 0.0)) / thr)))
        return {
            "clip_id": cid,
            "path": "FAST_PATH_EARLY_EXIT",
            "final_verdict": {
                "clip_id": cid,
                "prediction": "NORMAL_DRIVING",
                "binary_label": 0,
                "probability": round(norm_p, 3),
                "predicted_alert_time_s": None,
                "predicted_event_time_s": None,
                "primary_suspect_som_ids": [],
                "rationale": (
                    f"Edge Scout early-exit offline (peak={scout_rep['peak_score']} < "
                    f"threshold={thr}); zero VLM tokens spent."
                ),
            },
            "loops_used": 0,
            "total_cost_inr": 0.0,
            "swarm_runtime_s": 0.0,
            "cost_log": [],
        }

    initial_state: TriageState = {
        "clip_id": cid,
        "video_path": scout_rep["video_path"],
        "fps": float(scout_rep["fps"]),
        "duration_s": float(scout_rep["duration_s"]),
        "scout_peak_score": float(scout_rep["peak_score"]),
        "scout_peak_timestamp_s": float(scout_rep["peak_timestamp_s"]),
        "scout_signal_summary": scout_rep.get("signal_summary", {}),
        "suspect_timestamps_s": scout_rep.get("suspect_timestamps_s", []),
        "suspect_frame_indices": scout_rep.get("suspect_frame_indices", []),
        "contact_sheet_path": scout_rep["contact_sheet_path"],
        "som_registry": scout_rep.get("som_registry", {}),
        "top_suspect_tracks": scout_rep.get("top_suspect_tracks", []),
        "critic_history": [],
        "tool_artifacts": [],
        "loop_count": 0,
        "max_loops": max_loops,
        "cost_log": [],
    }

    t0 = time.perf_counter()
    final_state = graph.invoke(initial_state)
    elapsed = round(time.perf_counter() - t0, 2)

    cost_log = final_state.get("cost_log", [])
    total_cost = round(sum(float(c.get("cost_inr", 0.0)) for c in cost_log), 6)

    return {
        "clip_id": cid,
        "path": "SLOW_PATH_SWARM",
        "final_verdict": final_state.get("final_verdict"),
        "analyst_hypothesis": final_state.get("analyst_hypothesis"),
        "critic_history": final_state.get("critic_history", []),
        "tool_artifacts": final_state.get("tool_artifacts", []),
        "loops_used": int(final_state.get("loop_count", 0)),
        "total_cost_inr": total_cost,
        "swarm_runtime_s": elapsed,
        "cost_log": cost_log,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run Ticket 3 LangGraph Multi-Agent Swarm over Edge Scout reports."
    )
    parser.add_argument(
        "--scout-json",
        type=Path,
        default=Path("data/workspace_cache/scout_smoke_summary.json"),
    )
    parser.add_argument("--max-loops", type=int, default=2)
    parser.add_argument(
        "--clip-id",
        type=str,
        default="",
        help="Optional single clip_id to test first (e.g. 00217) before running all escalated clips.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/workspace_cache/swarm_smoke_results.json"),
    )
    args = parser.parse_args()

    with open(args.scout_json, "r", encoding="utf-8") as f:
        scout_reports: Dict[str, dict] = json.load(f)

    if args.clip_id:
        if args.clip_id not in scout_reports:
            raise KeyError(f"Clip ID '{args.clip_id}' not found in {args.scout_json}")
        target_items = [(args.clip_id, scout_reports[args.clip_id])]
    else:
        target_items = list(scout_reports.items())

    graph = build_swarm_graph()
    results: Dict[str, Any] = {}
    grand_total_inr = 0.0

    print(f"Running LangGraph Swarm (max_loops={args.max_loops}) on {len(target_items)} clips...\n")
    for idx, (cid, rep) in enumerate(target_items, start=1):
        res = run_swarm_on_scout_report(graph, rep, max_loops=args.max_loops)
        results[cid] = res
        grand_total_inr += res["total_cost_inr"]
        v = res["final_verdict"]
        print(
            f"  [{idx:02d}/{len(target_items):02d}] {cid} | {res['path']:<20} | "
            f"pred={v['prediction']:<22} (p={v['probability']:.2f}) | "
            f"alert={v['predicted_alert_time_s']} event={v['predicted_event_time_s']} | "
            f"loops={res['loops_used']} | INR {res['total_cost_inr']:.4f} | {res['swarm_runtime_s']}s"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nTotal Swarm Spend: INR {grand_total_inr:.4f}")
    print(f"Saved swarm results -> {args.out}")


if __name__ == "__main__":
    main()