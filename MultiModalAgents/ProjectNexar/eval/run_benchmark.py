# eval/run_benchmark.py
"""
Ticket 4: Controlled 50-Clip Benchmark Runner for Project Nexar.
Runs three checkpointed benchmark modes (zero ground-truth leakage):
  1) --mode swarm   : Full Cross-Family Active-Vision Swarm (also yields Baseline B2 free)
  2) --mode uniform : Roadmap Baseline B — 6 uniformly sampled frames across 40s (Qwen3.8 Flash)
  3) --mode bonsai  : All-Local Baseline — Edge Scout + local Ollama bonsai-2:4b (INR 0.00)

Per-clip checkpointing ensures crash-proof resume with zero duplicate API spend.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.swarm.active_tools import encode_image_base64
from src.swarm.graph import build_swarm_graph, run_swarm_on_scout_report
from src.swarm.nodes import (
    _content_to_str,
    _extract_json_object,
    _format_scout_context,
    _invoke_structured_json,
)
from src.swarm.state import DEFAULT_SWARM_MODELS, AnalystHypothesis
from src.tools.vision_tools import build_som_contact_sheet


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_checkpoint(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _hypothesis_to_verdict(clip_id: str, hyp: Dict[str, Any]) -> Dict[str, Any]:
    """Maps an AnalystHypothesis dict into a calibrated FinalVerdict-compatible dict."""
    is_haz = bool(hyp.get("is_hazard_likely", False))
    conf = float(np.clip(float(hyp.get("confidence", 0.5)), 0.0, 1.0))
    # Convert confidence-in-decision into calibrated P(collision_or_near_miss)
    prob = round(max(0.50, conf) if is_haz else min(0.49, 1.0 - conf), 3)
    if is_haz:
        return {
            "clip_id": clip_id,
            "prediction": "COLLISION_OR_NEAR_MISS",
            "binary_label": 1,
            "probability": prob,
            "predicted_alert_time_s": hyp.get("estimated_alert_time_s"),
            "predicted_event_time_s": hyp.get("estimated_event_time_s"),
            "primary_suspect_som_ids": hyp.get("suspect_som_ids", []),
            "rationale": hyp.get("evidence_summary", ""),
        }
    return {
        "clip_id": clip_id,
        "prediction": "NORMAL_DRIVING",
        "binary_label": 0,
        "probability": prob,
        "predicted_alert_time_s": None,
        "predicted_event_time_s": None,
        "primary_suspect_som_ids": [],
        "rationale": hyp.get("evidence_summary", ""),
    }


def _early_exit_record(scout_rep: Dict[str, Any]) -> Dict[str, Any]:
    cid = scout_rep["clip_id"]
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
                f"threshold={thr}); zero VLM compute spent."
            ),
        },
        "loops_used": 0,
        "total_cost_inr": 0.0,
        "runtime_s": 0.0,
    }


# ---------------------------------------------------------------------------
# Mode 1: Roadmap Baseline B — Uniform-6 Single-Pass Cloud VLM (No Edge Scout)
# ---------------------------------------------------------------------------

def _build_uniform_6_sheet(
    clip_id: str,
    video_path: str | Path,
    fps: float,
    out_dir: Path = Path("data/workspace_cache/uniform_sheets"),
) -> Tuple[str, List[int], List[float]]:
    """Samples 6 evenly spaced frames across the full clip (5% to 95%) without Edge Scout."""
    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {vpath}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    if total < 6:
        raise ValueError(f"Video {vpath} has too few frames ({total}).")

    start_f = int(round(0.05 * (total - 1)))
    end_f = int(round(0.95 * (total - 1)))
    indices = [int(round(x)) for x in np.linspace(start_f, end_f, num=6)]
    timestamps = [round(fi / max(1.0, fps), 2) for fi in indices]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_id}_uniform6.jpg"
    empty_dets = {fi: [] for fi in indices}
    sheet_path, _ = build_som_contact_sheet(
        video_path=vpath,
        frame_indices=indices,
        detections_by_frame=empty_dets,
        output_path=out_path,
    )
    return str(sheet_path), indices, timestamps


def _run_uniform_clip(scout_rep: Dict[str, Any]) -> Dict[str, Any]:
    cid = scout_rep["clip_id"]
    fps = float(scout_rep["fps"])
    duration_s = float(scout_rep["duration_s"])
    model_id = DEFAULT_SWARM_MODELS["analyst"]
    t0 = time.perf_counter()

    sheet_path, indices, timestamps = _build_uniform_6_sheet(
        cid, scout_rep["video_path"], fps
    )
    sheet_uri = encode_image_base64(sheet_path)
    schema_str = json.dumps(AnalystHypothesis.model_json_schema(), indent=2)

    tile_lines = [
        f"  - Tile {i + 1}: frame_idx={fi}, timestamp={ts:.2f}s"
        for i, (fi, ts) in enumerate(zip(indices, timestamps))
    ]

    system_prompt = (
        "You are a Traffic Perception Analyst evaluating a full dashcam clip from 6 uniformly "
        "sampled chronological tiles (left-to-right, top-to-bottom). There is no pre-filtering.\n"
        "Determine whether a collision or near-miss occurs anywhere in the clip:\n"
        "- Mark is_hazard_likely=true if you see a collision, sideswipe, abrupt cut-in across "
        "lane lines, evasive swerve/brake dive, or extreme hood-level crossing.\n"
        "- Mark is_hazard_likely=false if all tiles show routine, safe driving.\n"
        "- Estimate estimated_alert_time_s and estimated_event_time_s (null if normal).\n"
        "- Leave suspect_som_ids as [] since there are no Set-of-Mark boxes.\n"
        "Be concise. Respond with ONLY a valid JSON object matching the provided schema."
    )

    user_content = [
        {
            "type": "text",
            "text": (
                f"Clip ID: {cid} | Duration: {duration_s}s | FPS: {fps}\n"
                f"Uniformly Sampled 2x3 Contact Sheet Tiles:\n"
                + "\n".join(tile_lines)
                + f"\n\nOutput JSON Schema:\n{schema_str}"
            ),
        },
        {"type": "image_url", "image_url": {"url": sheet_uri}},
    ]

    parsed, cost_entry = _invoke_structured_json(
        model_id=model_id,
        node_name="uniform6_single_pass",
        messages=[SystemMessage(content=system_prompt), HumanMessage(content=user_content)],
        schema_cls=AnalystHypothesis,
        max_tokens=2048,
    )

    return {
        "clip_id": cid,
        "path": "UNIFORM_6_CLOUD",
        "uniform_sheet_path": sheet_path,
        "sampled_timestamps_s": timestamps,
        "analyst_hypothesis": parsed,
        "final_verdict": _hypothesis_to_verdict(cid, parsed),
        "loops_used": 0,
        "total_cost_inr": float(cost_entry["cost_inr"]),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "cost_log": [cost_entry],
    }


# ---------------------------------------------------------------------------
# Mode 2: All-Local Baseline — Edge Scout + Ollama bonsai-2:4b (INR 0.00)
# ---------------------------------------------------------------------------

def _make_local_ollama(model_tag: str):
    from langchain_ollama import ChatOllama

    kwargs: Dict[str, Any] = {
        "model": model_tag,
        "temperature": 0.1,
        "num_predict": 768,
        "format": "json",
    }
    # Disable slow internal reasoning chains on small local 4B model if supported
    if "reasoning" in getattr(ChatOllama, "model_fields", {}):
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)


def _coerce_local_hypothesis(raw_json_str: str) -> Dict[str, Any]:
    """Defensive fallback if a small 4B model drops an optional schema field."""
    try:
        return AnalystHypothesis.model_validate_json(raw_json_str).model_dump()
    except (ValidationError, json.JSONDecodeError):
        data = json.loads(raw_json_str)
        is_haz = bool(data.get("is_hazard_likely", False))
        htype = str(data.get("hazard_type", "near_miss" if is_haz else "normal_driving"))
        if htype not in ("collision", "near_miss", "normal_driving"):
            htype = "near_miss" if is_haz else "normal_driving"
        try:
            conf = float(data.get("confidence", 0.6))
        except (TypeError, ValueError):
            conf = 0.6
        conf = float(np.clip(conf, 0.0, 1.0))
        return {
            "is_hazard_likely": is_haz,
            "hazard_type": htype,
            "suspect_som_ids": [
                int(x) for x in (data.get("suspect_som_ids") or []) if str(x).isdigit()
            ],
            "estimated_alert_time_s": data.get("estimated_alert_time_s"),
            "estimated_event_time_s": data.get("estimated_event_time_s"),
            "confidence": conf,
            "evidence_summary": str(data.get("evidence_summary", "Local VLM response coerced.")),
        }


def _run_bonsai_clip(scout_rep: Dict[str, Any], llm: Any, model_tag: str) -> Dict[str, Any]:
    cid = scout_rep["clip_id"]
    if scout_rep.get("decision") != "ESCALATE_TO_SWARM":
        return _early_exit_record(scout_rep)

    t0 = time.perf_counter()
    sheet_uri = encode_image_base64(scout_rep["contact_sheet_path"])

    # Minimal state dict for reusing _format_scout_context
    pseudo_state = {
        "clip_id": cid,
        "duration_s": float(scout_rep["duration_s"]),
        "fps": float(scout_rep["fps"]),
        "scout_peak_score": float(scout_rep["peak_score"]),
        "scout_peak_timestamp_s": float(scout_rep["peak_timestamp_s"]),
        "scout_signal_summary": scout_rep.get("signal_summary", {}),
        "suspect_timestamps_s": scout_rep.get("suspect_timestamps_s", []),
        "suspect_frame_indices": scout_rep.get("suspect_frame_indices", []),
        "top_suspect_tracks": scout_rep.get("top_suspect_tracks", []),
    }

    system_prompt = (
        "You are a Dashcam Traffic Safety Analyst viewing a 2x3 chronological contact sheet "
        "with numbered Set-of-Mark [ID] boxes. Decide if there is a real collision/near-miss "
        "(lane-line cut-in, ego swerve/brake dive, or extreme hood-level crossing) vs normal driving.\n"
        "Return ONLY a JSON object with keys: is_hazard_likely (bool), hazard_type "
        "('collision'|'near_miss'|'normal_driving'), suspect_som_ids (list of int), "
        "estimated_alert_time_s (float or null), estimated_event_time_s (float or null), "
        "confidence (float 0.0 to 1.0), evidence_summary (concise string)."
    )

    # ChatOllama accepts direct data URI string in image_url
    user_content = [
        {"type": "text", "text": _format_scout_context(pseudo_state)},
        {"type": "image_url", "image_url": sheet_uri},
    ]

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
    parsed: Dict[str, Any] = {}
    last_err = ""
    for attempt in range(2):
        resp = llm.invoke(messages)
        raw_text = _content_to_str(resp.content)
        candidate = _extract_json_object(raw_text)
        try:
            parsed = _coerce_local_hypothesis(candidate)
            break
        except Exception as exc:
            last_err = str(exc)
            if attempt == 0:
                messages.append(
                    HumanMessage(
                        content="Return ONLY valid JSON with keys: is_hazard_likely, hazard_type, "
                        "suspect_som_ids, estimated_alert_time_s, estimated_event_time_s, confidence, evidence_summary."
                    )
                )
    else:
        parsed = {
            "is_hazard_likely": False,
            "hazard_type": "normal_driving",
            "suspect_som_ids": [],
            "estimated_alert_time_s": None,
            "estimated_event_time_s": None,
            "confidence": 0.5,
            "evidence_summary": f"Parse fallback after error: {last_err[:120]}",
        }

    return {
        "clip_id": cid,
        "path": f"LOCAL_OLLAMA_{model_tag}",
        "analyst_hypothesis": parsed,
        "final_verdict": _hypothesis_to_verdict(cid, parsed),
        "loops_used": 0,
        "total_cost_inr": 0.0,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Main Orchestrator with Checkpointing
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ticket 4: 50-Clip Checkpointed Benchmark Runner.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["swarm", "uniform", "bonsai"],
        help="Benchmark system to run.",
    )
    parser.add_argument(
        "--scout-json",
        type=Path,
        default=Path("data/workspace_cache/scout_50_summary.json"),
    )
    parser.add_argument("--workers", type=int, default=2, help="Concurrency for cloud modes (forced to 1 for bonsai).")
    parser.add_argument("--max-loops", type=int, default=2, help="Max active-vision loops for swarm mode.")
    parser.add_argument("--ollama-model", type=str, default="bonsai-2:4b")
    parser.add_argument("--limit", type=int, default=0, help="Optional clip limit for testing (0 = all 50).")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    default_outs = {
        "swarm": Path("data/workspace_cache/swarm_50_results.json"),
        "uniform": Path("data/workspace_cache/uniform_50_results.json"),
        "bonsai": Path("data/workspace_cache/bonsai_50_results.json"),
    }
    out_path = args.out or default_outs[args.mode]

    with open(args.scout_json, "r", encoding="utf-8") as f:
        scout_reports: Dict[str, dict] = json.load(f)

    items = list(scout_reports.items())
    if args.limit > 0:
        items = items[: args.limit]

    results = _load_checkpoint(out_path)
    pending = [(cid, rep) for cid, rep in items if cid not in results]
    total_clips = len(items)

    print(
        f"Benchmark Mode: {args.mode.upper()} | Total: {total_clips} | "
        f"Cached: {len(items) - len(pending)} | Pending: {len(pending)}"
    )
    if not pending:
        print(f"All {total_clips} clips already cached in {out_path}.")
        return

    lock = threading.Lock()
    completed_count = len(items) - len(pending)
    t_start = time.perf_counter()

    if args.mode == "bonsai":
        llm = _make_local_ollama(args.ollama_model)
        for cid, rep in pending:
            res = _run_bonsai_clip(rep, llm, args.ollama_model)
            results[cid] = res
            _save_checkpoint(out_path, results)
            completed_count += 1
            v = res["final_verdict"]
            print(
                f"  [{completed_count:02d}/{total_clips:02d}] {cid} | {res['path']:<24} | "
                f"pred={v['prediction']:<22} (p={v['probability']:.2f}) | {res['runtime_s']}s"
            )
    else:
        workers = max(1, args.workers)
        graph = build_swarm_graph() if args.mode == "swarm" else None

        def _worker(cid_rep: Tuple[str, dict]) -> Tuple[str, Dict[str, Any]]:
            cid, rep = cid_rep
            if args.mode == "swarm":
                return cid, run_swarm_on_scout_report(graph, rep, max_loops=args.max_loops)
            return cid, _run_uniform_clip(rep)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {ex.submit(_worker, item): item[0] for item in pending}
            for fut in as_completed(future_map):
                cid = future_map[fut]
                try:
                    cid_done, res = fut.result()
                except Exception as exc:
                    print(f"  [ERROR] {cid}: {type(exc).__name__}: {exc}")
                    continue

                with lock:
                    results[cid_done] = res
                    _save_checkpoint(out_path, results)
                    completed_count += 1
                    v = res["final_verdict"]
                    rt = res.get("swarm_runtime_s", res.get("runtime_s", 0.0))
                    print(
                        f"  [{completed_count:02d}/{total_clips:02d}] {cid_done} | {res['path']:<20} | "
                        f"pred={v['prediction']:<22} (p={v['probability']:.2f}) | "
                        f"loops={res.get('loops_used', 0)} | INR {res['total_cost_inr']:.4f} | {rt}s"
                    )

    total_inr = sum(float(r.get("total_cost_inr", 0.0)) for r in results.values())
    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"\nFinished {args.mode.upper()} | Total Spend: INR {total_inr:.4f} | Wall Time: {elapsed_min:.1f} min")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()