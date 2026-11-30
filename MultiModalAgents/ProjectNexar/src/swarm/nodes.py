# src/swarm/nodes.py
"""
Ticket 3: LangGraph node implementations for the Cross-Family Multi-Agent Swarm.
  - Analyst (qwen/qwen3.8-flash): geometry-grounded spatiotemporal hypothesis on 2x3 SoM sheet
  - Adversarial Critic (google/gemini-3.5-flash-lite): bidirectional verification + active-vision tools
  - Active-Vision Tool Node (deterministic OpenCV, INR 0.00): crop_and_zoom / temporal scrub
  - Visual Judge (openai/gpt-5-mini): calibrated FinalVerdict synthesis with direct image grounding
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Tuple, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from src.swarm.active_tools import (
    crop_and_zoom_actor,
    encode_image_base64,
    expand_temporal_window,
)
from src.swarm.state import (
    DEFAULT_SWARM_MODELS,
    AnalystHypothesis,
    CriticReview,
    FinalVerdict,
    TriageState,
    compute_call_cost_inr,
)

T = TypeVar("T", bound=BaseModel)


def _make_llm(model_id: str, max_tokens: int = 2048) -> ChatOpenAI:
    """Builds a ChatOpenAI client pointing at AICredits using env vars."""
    api_key = os.environ.get("AICREDITS_API_KEY", "").strip()
    base_url = os.environ.get("AICREDITS_BASE_URL", "").strip()
    if not api_key or not base_url:
        raise EnvironmentError(
            "Missing AICREDITS_API_KEY or AICREDITS_BASE_URL in environment variables."
        )

    # Normalize bare domain to the official AICredits API gateway
    if base_url.rstrip("/") == "https://aicredits.in/v1":
        base_url = "https://api.aicredits.in/v1"

    kwargs: Dict[str, Any] = {
        "model": model_id,
        "api_key": api_key,
        "base_url": base_url,
        "max_tokens": max_tokens,
        "timeout": 120,
        "max_retries": 3,
    }
    if "use_responses_api" in getattr(ChatOpenAI, "model_fields", {}):
        kwargs["use_responses_api"] = False

    # OpenAI GPT-5 reasoning family expects default temperature; keep 0.1 for Qwen/Gemini
    if "gpt-5" not in model_id.lower():
        kwargs["temperature"] = 0.1

    return ChatOpenAI(**kwargs)


def _content_to_str(content: Any) -> str:
    """Normalizes AIMessage.content whether returned as str or list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _extract_json_object(raw_text: str) -> str:
    """Strips <think> tags / markdown fences and extracts the outermost JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _extract_usage(resp: Any) -> Tuple[int, int]:
    """
    Reads prompt and billed output tokens (including hidden reasoning/thinking tokens
    when reported inside total_tokens) across LangChain/OpenAI metadata formats.
    """
    p_tok, c_tok, total_tok = 0, 0, 0

    um = getattr(resp, "usage_metadata", None) or {}
    if isinstance(um, dict):
        p_tok = int(um.get("input_tokens", 0) or 0)
        c_tok = int(um.get("output_tokens", 0) or 0)
        total_tok = int(um.get("total_tokens", 0) or 0)

    rm = getattr(resp, "response_metadata", None) or {}
    tu = rm.get("token_usage") or rm.get("usage") or {}
    if isinstance(tu, dict):
        p_tok = p_tok or int(tu.get("prompt_tokens", tu.get("input_tokens", 0)) or 0)
        c_tok = c_tok or int(tu.get("completion_tokens", tu.get("output_tokens", 0)) or 0)
        total_tok = total_tok or int(tu.get("total_tokens", 0) or 0)

    # Thinking tokens are billed at output rate even when omitted from visible completion_tokens
    billed_out = max(c_tok, total_tok - p_tok) if total_tok > p_tok else c_tok
    return p_tok, billed_out


def _invoke_structured_json(
    model_id: str,
    node_name: str,
    messages: List[Any],
    schema_cls: Type[T],
    max_tokens: int = 2048,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Calls the model, validates the JSON response against `schema_cls` (with 1 auto-repair
    retry if needed), and returns (parsed_dict, exact_cost_log_entry).
    """
    llm = _make_llm(model_id, max_tokens=max_tokens)
    t0 = time.perf_counter()

    total_in = 0
    total_out = 0
    last_err = ""
    current_messages = list(messages)

    for attempt in range(2):
        resp = llm.invoke(current_messages)
        p_tok, c_tok = _extract_usage(resp)
        total_in += p_tok
        total_out += c_tok
        raw_text = _content_to_str(resp.content)
        json_candidate = _extract_json_object(raw_text)

        try:
            parsed = schema_cls.model_validate_json(json_candidate)
            cost_entry = {
                "node": node_name,
                "model": model_id,
                "prompt_tokens": total_in,
                "completion_tokens": total_out,
                "cost_inr": compute_call_cost_inr(model_id, total_in, total_out),
                "latency_s": round(time.perf_counter() - t0, 2),
                "attempts": attempt + 1,
            }
            return parsed.model_dump(), cost_entry
        except (ValidationError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            if attempt == 0:
                current_messages.append(
                    HumanMessage(
                        content=(
                            f"Your previous reply failed JSON validation:\n{last_err}\n\n"
                            f"Return ONLY a single valid JSON object matching this exact schema:\n"
                            f"{json.dumps(schema_cls.model_json_schema(), indent=2)}"
                        )
                    )
                )

    raise RuntimeError(
        f"[{node_name} | {model_id}] Failed Pydantic JSON validation after 2 attempts: {last_err}"
    )


def _format_scout_context(state: TriageState) -> str:
    """Formats Edge Scout telemetry & tile metadata cleanly (zero ground truth)."""
    tile_lines = [
        f"  - Tile {i + 1}: frame_idx={fi}, timestamp={ts:.2f}s"
        for i, (fi, ts) in enumerate(
            zip(state.get("suspect_frame_indices", []), state.get("suspect_timestamps_s", []))
        )
    ]
    tracks = state.get("top_suspect_tracks", [])[:6]
    track_lines = [
        f"  - [{t['som_id']}] {t['label']} (peak_risk={t['peak_risk']}, seen_in={t['appearances']}/6 tiles)"
        for t in tracks
    ] or ["  - (No persistent ByteTrack IDs; check raw boxes or unboxed hazards directly)"]

    sig = state.get("scout_signal_summary", {})
    return (
        f"Clip ID: {state['clip_id']} | Duration: {state['duration_s']}s | FPS: {state['fps']}\n"
        f"Edge Scout Peak: score={state['scout_peak_score']} @ t={state['scout_peak_timestamp_s']}s "
        f"(looming_z={sig.get('peak_z_looming_at_peak')}, "
        f"residual_flow_z={sig.get('peak_z_residual_at_peak')}, "
        f"ego_jerk_z={sig.get('peak_z_jerk_at_peak')})\n"
        f"2x3 Contact Sheet Tiles (read left-to-right, top-to-bottom):\n"
        + "\n".join(tile_lines)
        + "\nTracked Set-of-Mark Actors:\n"
        + "\n".join(track_lines)
    )


# ---------------------------------------------------------------------------
# Node 1: Analyst (Qwen 3.8 Flash)
# ---------------------------------------------------------------------------

def analyst_node(state: TriageState) -> Dict[str, Any]:
    """Produces neutral, geometry-grounded spatiotemporal hypothesis on the 2x3 SoM sheet."""
    model_id = DEFAULT_SWARM_MODELS["analyst"]
    sheet_uri = encode_image_base64(state["contact_sheet_path"])
    schema_str = json.dumps(AnalystHypothesis.model_json_schema(), indent=2)

    system_prompt = (
        "You are the Lead Traffic Perception Analyst in a dashcam collision & near-miss anticipation swarm.\n"
        "You receive a 2x3 chronological contact sheet (6 tiles, left-to-right then top-to-bottom) "
        "from a forward-facing dashcam, annotated with Set-of-Mark [ID] boxes.\n"
        "Evaluate the scene objectively without bias toward either positive or negative. Carefully inspect:\n"
        "1. LANE-LINE STRADDLING & VEHICLE YAW: Does any vehicle angle diagonally across a dashed/solid "
        "lane line into the ego lane, cutting off or threatening to sideswipe the ego car?\n"
        "2. EGO EVASIVE SWERVE / BRAKE DIVE: Between consecutive tiles, do the lane markings, guardrails, "
        "or horizon suddenly shift laterally or tilt, showing the ego driver swerved or braked hard?\n"
        "3. HOOD-LEVEL PROXIMITY & CROSS-TRAFFIC CONFLICT: Does a vehicle, cyclist, or pedestrian pass "
        "dangerously close across the ego hood or block the ego path (even if ego is moving slowly or stopped)?\n"
        "4. BENIGN TRAFFIC VS REAL HAZARD: Only classify as normal_driving when ALL actors maintain clear "
        "lane separation, parallel heading, and safe headway (or when a box is clearly hood reflection/glare).\n"
        "Estimate estimated_alert_time_s (earliest tile where the maneuver/conflict becomes foreseeable) "
        "and estimated_event_time_s (tile of impact, swerve apex, or closest dangerous graze).\n"
        "Be concise. Respond with ONLY a valid JSON object matching the provided schema."
    )

    user_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"{_format_scout_context(state)}\n\n"
                f"Output JSON Schema:\n{schema_str}"
            ),
        },
        {"type": "image_url", "image_url": {"url": sheet_uri}},
    ]

    parsed, cost_entry = _invoke_structured_json(
        model_id=model_id,
        node_name="analyst",
        messages=[SystemMessage(content=system_prompt), HumanMessage(content=user_content)],
        schema_cls=AnalystHypothesis,
        max_tokens=2048,
    )
    return {"analyst_hypothesis": parsed, "cost_log": [cost_entry]}


# ---------------------------------------------------------------------------
# Node 2: Bidirectional Adversarial Critic (Gemini 3.5 Flash Lite)
# ---------------------------------------------------------------------------

def critic_node(state: TriageState) -> Dict[str, Any]:
    """
    Cross-family independent verifier. De-anchored from Analyst prose on Round 1 so it
    evaluates the contact sheet and any auto-zoomed crops directly from pixels.
    """
    model_id = DEFAULT_SWARM_MODELS["critic"]
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(state.get("max_loops", 2))
    loops_left = max(0, max_loops - loop_count)
    critic_round = len(state.get("critic_history", [])) + 1
    schema_str = json.dumps(CriticReview.model_json_schema(), indent=2)

    # De-anchor on Round 1: pass structured claim only (hide Analyst's narrative prose)
    raw_hyp = state.get("analyst_hypothesis") or {}
    if critic_round == 1:
        analyst_view = {k: v for k, v in raw_hyp.items() if k != "evidence_summary"}
    else:
        analyst_view = raw_hyp

    system_prompt = (
        "You are an independent Cross-Family Traffic Safety Critic.\n"
        "You are intentionally NOT shown the Analyst's narrative on Round 1—judge strictly from the "
        "attached images and physics telemetry to prevent confirmation bias.\n"
        "Apply strict geometric criteria:\n"
        "1. REAL HAZARD (SUPPORT hazard / CHALLENGE normal): A vehicle angled diagonally with tires "
        "crossing the dashed/solid lane line into the ego lane, an ego evasive swerve/brake dive, "
        "or an actor crossing directly across the front of the ego hood at close range.\n"
        "2. FALSE ALARM / NORMAL DRIVING (CHALLENGE hazard / SUPPORT normal): A vehicle overtaking or "
        "passing PARALLEL in an adjacent lane while staying on its own side of the lane divider "
        "(even if it looks large near the frame edge or under sun glare), a controlled stop behind "
        "a lead car with clear headway, or dark/night headlight glare & hood reflection artifacts.\n"
        "   - Pay special attention to any zoomed Active-Vision crop and `ego_jerk_z`: if the zoomed "
        "crop shows clear lane-line separation or glare noise with low ego jerk, CHALLENGE the hazard.\n"
        "Active-Vision Tools (ONLY when loops_left > 0):\n"
        "  - `crop_and_zoom_actor`: exact `frame_idx` + `som_ids` (e.g., [1]) -> high-res zoom on tires, "
        "lane-line crossing, brake lights, or hood clearance.\n"
        "  - `expand_temporal_window`: `anchor_t`, `shift_s` (negative=earlier onset; positive=aftermath), "
        "`window_span_s` (3.0-5.0).\n"
        "If loops_left == 0, you MUST output SUPPORT or CHALLENGE with tool_request=null.\n"
        "Be concise. Respond with ONLY a valid JSON object matching the provided schema."
    )

    user_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"{_format_scout_context(state)}\n\n"
                f"Active-Vision Tool Budget Remaining: {loops_left} of {max_loops}\n\n"
                f"Analyst Structured Claim (narrative withheld on Round 1):\n"
                f"{json.dumps(analyst_view, indent=2)}\n\n"
                f"Original 2x3 Contact Sheet is attached first."
            ),
        },
        {"type": "image_url", "image_url": {"url": encode_image_base64(state["contact_sheet_path"])}},
    ]

    artifacts = state.get("tool_artifacts", [])
    for idx, art in enumerate(artifacts, start=1):
        meta_copy = {k: v for k, v in art.items() if k != "image_path"}
        user_content.append(
            {
                "type": "text",
                "text": f"Active-Vision Evidence #{idx}:\n{json.dumps(meta_copy, indent=2)}",
            }
        )
        user_content.append(
            {"type": "image_url", "image_url": {"url": encode_image_base64(art["image_path"])}}
        )

    user_content.append(
        {"type": "text", "text": f"Output JSON Schema:\n{schema_str}"}
    )

    parsed, cost_entry = _invoke_structured_json(
        model_id=model_id,
        node_name=f"critic_round_{critic_round}",
        messages=[SystemMessage(content=system_prompt), HumanMessage(content=user_content)],
        schema_cls=CriticReview,
        max_tokens=4096,
    )

    if loops_left <= 0 and parsed.get("stance") == "NEED_MORE_EVIDENCE":
        parsed["stance"] = "CHALLENGE" if parsed.get("false_alarm_risk") == "high" else "SUPPORT"
        parsed["tool_request"] = None

    return {
        "critic_review": parsed,
        "critic_history": [parsed],
        "cost_log": [cost_entry],
    }


# ---------------------------------------------------------------------------
# Node 3: Deterministic Active-Vision Tool Node (Local OpenCV, INR 0.00)
# ---------------------------------------------------------------------------

def _pick_best_zoom_frame(
    state: TriageState, som_ids: List[int], target_t: float
) -> int:
    """
    Picks the contact-sheet frame closest to `target_t` that actually contains at least
    one of `som_ids` in `som_registry`, avoiding fallback corridor crops when possible.
    """
    frame_indices = state.get("suspect_frame_indices", [])
    timestamps = state.get("suspect_timestamps_s", [])
    registry = state.get("som_registry", {})
    wanted = set(int(x) for x in som_ids)

    if not frame_indices:
        return int(round(target_t * max(1.0, float(state.get("fps", 30.0)))))

    pairs = list(zip(frame_indices, timestamps)) if len(timestamps) == len(frame_indices) else [
        (fi, fi / max(1.0, float(state.get("fps", 30.0)))) for fi in frame_indices
    ]

    matched_pairs = []
    for fi, ts in pairs:
        entries = registry.get(str(fi)) or registry.get(fi) or []
        present = {int(d.get("som_id", -1)) for d in entries}
        if wanted & present:
            matched_pairs.append((fi, ts))

    pool = matched_pairs or pairs
    best_fi, _ = min(pool, key=lambda pair: abs(pair[1] - target_t))
    return int(best_fi)


def active_vision_tool_node(state: TriageState) -> Dict[str, Any]:
    """
    Executes either:
      1) A Critic-requested OpenCV inspection (`crop_and_zoom_actor` / `expand_temporal_window`), OR
      2) A physics/uncertainty-gated auto-zoom directly after the Analyst (INR 0.00).
    """
    review = state.get("critic_review") or {}
    req = review.get("tool_request")
    next_loop = int(state.get("loop_count", 0)) + 1

    if req is None:
        # Branch 1: Physics/uncertainty-gated auto-zoom before Critic Round 1
        hyp = state.get("analyst_hypothesis") or {}
        som_ids = [int(x) for x in (hyp.get("suspect_som_ids") or [])] or [
            int(t["som_id"]) for t in state.get("top_suspect_tracks", [])[:1]
        ]
        target_t = float(
            hyp.get("estimated_event_time_s")
            if hyp.get("estimated_event_time_s") is not None
            else state["scout_peak_timestamp_s"]
        )
        frame_idx = _pick_best_zoom_frame(state, som_ids, target_t)
        artifact = crop_and_zoom_actor(
            video_path=state["video_path"],
            clip_id=state["clip_id"],
            frame_idx=frame_idx,
            som_ids=som_ids,
            som_registry=state.get("som_registry", {}),
            fps=state["fps"],
        )
        artifact["triggered_by"] = "physics_uncertainty_gate"
        artifact["reason"] = (
            "Auto-zoom triggered by moderate Analyst confidence (<0.75) or low ego_jerk_z (<1.0): "
            "verify lane-line crossing, vehicle yaw, and lateral clearance at high resolution."
        )
    else:
        # Branch 2: Explicit Critic-requested active-vision tool call
        tool_name = req.get("tool_name", "expand_temporal_window")
        if tool_name == "crop_and_zoom_actor":
            som_ids = [int(x) for x in (req.get("som_ids") or [])] or [
                int(t["som_id"]) for t in state.get("top_suspect_tracks", [])[:1]
            ]
            if req.get("frame_idx") is not None:
                frame_idx = int(req["frame_idx"])
            else:
                frame_idx = _pick_best_zoom_frame(
                    state, som_ids, float(state["scout_peak_timestamp_s"])
                )
            artifact = crop_and_zoom_actor(
                video_path=state["video_path"],
                clip_id=state["clip_id"],
                frame_idx=frame_idx,
                som_ids=som_ids,
                som_registry=state.get("som_registry", {}),
                fps=state["fps"],
            )
        else:
            anchor_t = float(
                req.get("anchor_t")
                if req.get("anchor_t") is not None
                else state["scout_peak_timestamp_s"]
            )
            shift_s = float(req.get("shift_s", -2.5))
            window_span_s = float(req.get("window_span_s", 4.5))
            artifact = expand_temporal_window(
                video_path=state["video_path"],
                clip_id=state["clip_id"],
                anchor_t=anchor_t,
                shift_s=shift_s,
                window_span_s=window_span_s,
                fps=state["fps"],
                duration_s=state["duration_s"],
                loop_idx=next_loop,
            )
        artifact["triggered_by"] = "critic_request"
        artifact["reason"] = req.get("reason", "")

    artifact["loop_idx"] = next_loop
    return {"tool_artifacts": [artifact], "loop_count": next_loop}
# ---------------------------------------------------------------------------
# Node 4: Visual Judge (GPT-5 Mini — Grounded in Images + Debate Trace)
# ---------------------------------------------------------------------------

def judge_node(state: TriageState) -> Dict[str, Any]:
    """Synthesizes Analyst + Critic debate AND direct visual evidence into FinalVerdict JSON."""
    model_id = DEFAULT_SWARM_MODELS["judge"]
    schema_str = json.dumps(FinalVerdict.model_json_schema(), indent=2)

    system_prompt = (
        "You are the Chief Safety Judge synthesizing a multi-agent dashcam collision anticipation debate.\n"
        "You have DIRECT VISUAL ACCESS to the 2x3 contact sheet and any active-vision crops/windows, "
        "plus the Edge Scout telemetry, Analyst hypothesis, and Critic review(s).\n"
        "Decision rules:\n"
        "- Trust your own direct visual inspection of the images when Analyst and Critic disagree.\n"
        "- A Nexar positive (COLLISION_OR_NEAR_MISS) includes: physical collisions, sideswipes, abrupt "
        "lane-line cut-ins forcing an ego swerve or hard brake, or extreme close-proximity crossings "
        "across the ego hood.\n"
        "- Output a well-calibrated probability in [0.0, 1.0]:\n"
        "  * >= 0.80: clear collision, cut-in forcing swerve/braking, or extreme hood-level near-miss\n"
        "  * 0.50 - 0.79: probable near-miss or tight lane encroachment with plausible risk\n"
        "  * 0.20 - 0.49: likely normal driving with mild ambiguity\n"
        "  * <= 0.19: clearly normal driving / confirmed false alarm\n"
        "- Enforce strict consistency: probability >= 0.50 -> prediction='COLLISION_OR_NEAR_MISS' & binary_label=1; "
        "probability < 0.50 -> prediction='NORMAL_DRIVING', binary_label=0, timestamps=null, primary_suspect_som_ids=[].\n"
        "Respond with ONLY a valid JSON object matching the provided schema."
    )

    artifacts = state.get("tool_artifacts", [])
    artifact_summaries = [
        {k: v for k, v in art.items() if k != "image_path"} for art in artifacts
    ]

    user_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Clip ID: {state['clip_id']}\n\n"
                f"Edge Scout Telemetry:\n{_format_scout_context(state)}\n\n"
                f"Analyst Hypothesis ({DEFAULT_SWARM_MODELS['analyst']}):\n"
                f"{json.dumps(state.get('analyst_hypothesis'), indent=2)}\n\n"
                f"Active-Vision Tools Executed ({len(artifact_summaries)}):\n"
                f"{json.dumps(artifact_summaries, indent=2)}\n\n"
                f"Adversarial Critic History ({DEFAULT_SWARM_MODELS['critic']}):\n"
                f"{json.dumps(state.get('critic_history', []), indent=2)}\n\n"
                f"Original 2x3 Contact Sheet is attached first, followed by any active-vision images."
            ),
        },
        {"type": "image_url", "image_url": {"url": encode_image_base64(state["contact_sheet_path"])}},
    ]

    for idx, art in enumerate(artifacts[-2:], start=1):
        user_content.append(
            {"type": "text", "text": f"Active-Vision Artifact #{idx} ({art.get('tool_name')}):"}
        )
        user_content.append(
            {"type": "image_url", "image_url": {"url": encode_image_base64(art["image_path"])}}
        )

    user_content.append(
        {"type": "text", "text": f"Output JSON Schema:\n{schema_str}"}
    )

    parsed, cost_entry = _invoke_structured_json(
        model_id=model_id,
        node_name="judge",
        messages=[SystemMessage(content=system_prompt), HumanMessage(content=user_content)],
        schema_cls=FinalVerdict,
        max_tokens=4096,
    )

    # Enforce strict schema & probability/label consistency
    parsed["clip_id"] = state["clip_id"]
    prob = float(parsed.get("probability", 0.0))
    if prob >= 0.5:
        parsed["prediction"] = "COLLISION_OR_NEAR_MISS"
        parsed["binary_label"] = 1
    else:
        parsed["prediction"] = "NORMAL_DRIVING"
        parsed["binary_label"] = 0
        parsed["predicted_alert_time_s"] = None
        parsed["predicted_event_time_s"] = None
        parsed["primary_suspect_som_ids"] = []

    return {"final_verdict": parsed, "cost_log": [cost_entry]}