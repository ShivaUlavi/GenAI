# src/swarm/state.py
"""
Ticket 3: Typed LangGraph state, Pydantic structured output schemas, and INR cost ledger
for the Project Nexar Multi-Agent VLM Swarm.

Strict Zero-Leakage Rule:
  TriageState carries ONLY Edge Scout telemetry and active-vision artifacts.
  It NEVER includes ground-truth labels, alert times, or event times.
"""

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


# Live AICredits INR pricing per 1M tokens (input_inr, output_inr)
# Live AICredits INR pricing per 1M tokens (input_inr, output_inr)
MODEL_PRICING_INR: Dict[str, tuple[float, float]] = {
    "qwen/qwen3.8-flash": (14.85, 46.52),
    "qwen/qwen3.7-flash": (3.92, 13.73),
    "google/gemini-3.5-flash-lite": (29.29, 244.11),
    "google/gemini-3.8-flash": (73.23, 366.17),
    "openai/gpt-5-mini": (24.41, 195.00),
}

DEFAULT_SWARM_MODELS: Dict[str, str] = {
    "analyst": "qwen/qwen3.8-flash",
    "critic": "google/gemini-3.5-flash-lite",
    "judge": "openai/gpt-5-mini",
}

def compute_call_cost_inr(
    model_id: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Computes exact INR spend for a single LLM/VLM API call."""
    in_rate, out_rate = MODEL_PRICING_INR.get(model_id, (0.0, 0.0))
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


# ---------------------------------------------------------------------------
# Structured Output Schemas (enforced via .with_structured_output / JSON parse)
# ---------------------------------------------------------------------------

class AnalystHypothesis(BaseModel):
    """Initial spatiotemporal assessment produced by the Analyst on the 2x3 SoM sheet."""
    is_hazard_likely: bool = Field(
        description="True if a collision or near-miss is visible or imminent; False for normal driving."
    )
    hazard_type: Literal["collision", "near_miss", "normal_driving"] = Field(
        description="Coarse event category based strictly on visual evidence in the 6 tiles."
    )
    suspect_som_ids: List[int] = Field(
        default_factory=list,
        description="Set-of-Mark integer IDs (e.g., [1, 3]) of road actors directly involved. Empty if normal.",
    )
    estimated_alert_time_s: Optional[float] = Field(
        default=None,
        description="Timestamp (seconds) when the hazard precursor first becomes predictable. Null if normal.",
    )
    estimated_event_time_s: Optional[float] = Field(
        default=None,
        description="Timestamp (seconds) of physical impact or closest near-miss approach. Null if normal.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated confidence in this initial hypothesis (0.0 to 1.0).",
    )
    evidence_summary: str = Field(
        description="Concise frame-by-frame spatiotemporal trace referencing tile timestamps and [ID]s."
    )


class ToolRequest(BaseModel):
    """Active-vision inspection request emitted by the Adversarial Critic."""
    tool_name: Literal["crop_and_zoom_actor", "expand_temporal_window"] = Field(
        description="Which deterministic OpenCV tool to execute on the local .mp4 clip."
    )
    frame_idx: Optional[int] = Field(
        default=None,
        description="Exact frame index from the contact sheet (required for crop_and_zoom_actor).",
    )
    som_ids: List[int] = Field(
        default_factory=list,
        description="One or more SoM [ID]s to union-crop and upscale (required for crop_and_zoom_actor).",
    )
    anchor_t: Optional[float] = Field(
        default=None,
        description="Center timestamp in seconds for temporal scrubbing (required for expand_temporal_window).",
    )
    shift_s: float = Field(
        default=-2.5,
        description="Seconds to shift the new 6-tile window relative to anchor_t (negative = earlier onset, positive = aftermath).",
    )
    window_span_s: float = Field(
        default=4.5,
        ge=1.5,
        le=10.0,
        description="Total time span in seconds covered by the new 2x3 contact sheet.",
    )
    reason: str = Field(
        description="Specific falsification question this tool call is meant to answer."
    )


class CriticReview(BaseModel):
    """Adversarial review produced by the Cross-Family Critic."""
    stance: Literal["SUPPORT", "CHALLENGE", "NEED_MORE_EVIDENCE"] = Field(
        description=(
            "SUPPORT if visual evidence confirms the Analyst; CHALLENGE if you spot a false alarm "
            "(glare, normal lane pass, night noise) or missed hazard; NEED_MORE_EVIDENCE to invoke an active-vision tool."
        )
    )
    false_alarm_risk: Literal["low", "medium", "high"] = Field(
        description="Likelihood that the Edge Scout escalation was triggered by benign driving or sensor noise."
    )
    critique: str = Field(
        description="Specific adversarial reasoning citing timestamps, spatial clearance, lane boundaries, and [ID]s."
    )
    revised_alert_time_s: Optional[float] = Field(
        default=None,
        description="Refined hazard onset timestamp (seconds) if different from Analyst, else null.",
    )
    revised_event_time_s: Optional[float] = Field(
        default=None,
        description="Refined impact/closest-approach timestamp (seconds) if different from Analyst, else null.",
    )
    tool_request: Optional[ToolRequest] = Field(
        default=None,
        description="Populate ONLY when stance == 'NEED_MORE_EVIDENCE' and tool loops remain.",
    )


class FinalVerdict(BaseModel):
    """Structured final output synthesized by the Judge for Ticket 4 evaluation."""
    clip_id: str
    prediction: Literal["COLLISION_OR_NEAR_MISS", "NORMAL_DRIVING"]
    binary_label: Literal[0, 1] = Field(
        description="1 for COLLISION_OR_NEAR_MISS, 0 for NORMAL_DRIVING."
    )
    probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated probability that this clip contains a real collision or near-miss.",
    )
    predicted_alert_time_s: Optional[float] = Field(
        default=None,
        description="Predicted onset timestamp (seconds) when alert should fire; null if NORMAL_DRIVING.",
    )
    predicted_event_time_s: Optional[float] = Field(
        default=None,
        description="Predicted collision/near-miss peak timestamp (seconds); null if NORMAL_DRIVING.",
    )
    primary_suspect_som_ids: List[int] = Field(
        default_factory=list,
        description="Primary Set-of-Mark actor ID(s) responsible for the hazard; empty if NORMAL_DRIVING.",
    )
    rationale: str = Field(
        description="Concise final synthesis explaining how Analyst, Critic, and active-vision evidence resolved the clip."
    )


# ---------------------------------------------------------------------------
# LangGraph Shared State
# ---------------------------------------------------------------------------

class TriageState(TypedDict, total=False):
    # Immutable inputs from Ticket 2 ScoutReport (ZERO ground truth)
    clip_id: str
    video_path: str
    fps: float
    duration_s: float
    scout_peak_score: float
    scout_peak_timestamp_s: float
    scout_signal_summary: Dict[str, float]
    suspect_timestamps_s: List[float]
    suspect_frame_indices: List[int]
    contact_sheet_path: str
    som_registry: Dict[str, List[dict]]
    top_suspect_tracks: List[Dict[str, Any]]

    # Swarm working memory
    analyst_hypothesis: Optional[Dict[str, Any]]
    critic_review: Optional[Dict[str, Any]]
    critic_history: Annotated[List[Dict[str, Any]], operator.add]
    tool_artifacts: Annotated[List[Dict[str, Any]], operator.add]
    loop_count: int
    max_loops: int

    # Final output + exact accounting
    final_verdict: Optional[Dict[str, Any]]
    cost_log: Annotated[List[Dict[str, Any]], operator.add]