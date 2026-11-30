# app_live.py
"""
Project Nexar — Real-Time Hybrid Edge-Cloud Dashcam Triage Console (Live Inference Demo)

Streams a dashcam .mp4 frame-by-frame with live YOLO11n + ByteTrack bounding boxes,
RANSAC ego-motion-compensated optical flow, and a live rolling telemetry chart.
Once the local Edge Scout finishes scanning the clip, escalated windows trigger live
triage using either:
  1) Edge Scout + Full Cross-Family LangGraph Swarm (streamed node-by-node live)
  2) Edge Scout + Local Ollama bonsai-2:4b (100% offline, INR 0.00)
  3) Head-to-Head Live Race (Local bonsai-2:4b vs. Full Cloud Swarm)

Run:
    streamlit run app_live.py
"""

import gc
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.swarm.graph import build_swarm_graph, run_swarm_on_scout_report
from src.swarm.active_tools import encode_image_base64
from src.swarm.graph import build_swarm_graph
from src.swarm.nodes import (
    _content_to_str,
    _extract_json_object,
    _format_scout_context,
)
from src.swarm.state import DEFAULT_SWARM_MODELS, AnalystHypothesis
from src.tools.vision_tools import build_som_contact_sheet

import dataclasses
import inspect
from types import SimpleNamespace
import src.tools.vision_tools as vt


def _to_vision_detection(entry: Dict[str, Any]) -> Any:
    """Wraps a detection dict into the Detection dataclass expected by vision_tools.py."""
    det_cls = getattr(vt, "Detection", None)
    if det_cls is None:
        for obj in vars(vt).values():
            if dataclasses.is_dataclass(obj) and any(f.name == "bbox" for f in dataclasses.fields(obj)):
                det_cls = obj
                break
    if det_cls is None:
        return SimpleNamespace(**entry)

    aliases = {
        "bbox": tuple(int(v) for v in entry["bbox"]),
        "box": tuple(int(v) for v in entry["bbox"]),
        "xyxy": tuple(int(v) for v in entry["bbox"]),
        "label": str(entry["label"]),
        "class_name": str(entry["label"]),
        "cls_name": str(entry["label"]),
        "name": str(entry["label"]),
        "conf": float(entry["conf"]),
        "confidence": float(entry["conf"]),
        "score": float(entry["conf"]),
        "som_id": int(entry["som_id"]),
        "mark_id": int(entry["som_id"]),
        "id": int(entry["som_id"]),
        "track_id": entry.get("track_id"),
        "cls_id": 0,
        "class_id": 0,
    }
    sig = inspect.signature(det_cls.__init__)
    kwargs = {}
    for pname, param in sig.parameters.items():
        if pname == "self":
            continue
        if pname in aliases:
            kwargs[pname] = aliases[pname]
        elif param.default is inspect.Parameter.empty:
            kwargs[pname] = None
    return det_cls(**kwargs)

# ---------------------------------------------------------------------------
# Constants & Paths (Strictly Mirroring Frozen Ticket 2 Edge Scout Physics)
# ---------------------------------------------------------------------------

RAW_VIDEOS_DIR = PROJECT_ROOT / "data" / "raw_videos"
GT_PATH = PROJECT_ROOT / "eval" / "ground_truth" / "nexar_50_gt.json"
LIVE_CACHE_DIR = PROJECT_ROOT / "data" / "workspace_cache" / "live_demo"

TRAFFIC_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VRU_CLASSES = {"person", "bicycle", "motorcycle"}

# Curated showcase clips for LinkedIn demonstrations
SHOWCASE_PRESETS: Dict[str, str] = {
    "01024": "01024 — Bridge Blind-Spot Cut-In (Day, POS)",
    "00217": "00217 — White Van Across Hood (Sun Glare, POS)",
    "01182": "01182 — Night Hood-Reflection Trap (Dark, NEG · Active-Vision Save)",
    "00584": "00584 — NYPD Van Aggressive Cut-In (Day, POS)",
    "00929": "00929 — Night Broadside Pickup Cross (Dark, POS)",
    "01711": "01711 — Controlled Urban Night Stop (Dark, NEG)",
    "01210": "01210 — Calm Rural Highway (Day, NEG · ₹0.00 Early-Exit)",
}


# ---------------------------------------------------------------------------
# Page Setup & Sleek Dark ADAS Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Project Nexar — Live Real-Time Triage",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .nexar-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-right: 6px;
    }
    .pill-live { background: #1d3557; color: #72efdd; border: 1px solid #48bfe3; }
    .pill-hazard { background: #590d22; color: #ff8fa3; border: 1px solid #ff4d6d; }
    .pill-safe { background: #081c15; color: #74c69d; border: 1px solid #40916c; }
    .pill-warn { background: #4a2c00; color: #ffd166; border: 1px solid #f4a261; }
    .stage-card {
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        background: rgba(20, 24, 34, 0.65);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_gt() -> Dict[str, Any]:
    if not GT_PATH.exists():
        return {}
    with open(GT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def release_gpu_vram() -> None:
    """Frees PyTorch GPU memory cleanly before invoking local Ollama bonsai-2:4b on 4GB VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ---------------------------------------------------------------------------
# Ticket 2 Edge Scout Core Helpers (Streaming-Compatible)
# ---------------------------------------------------------------------------

def enhance_if_dark(frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, float]:
    """Applies LAB-luminance CLAHE when the road region mean brightness drops below 65."""
    h = frame_bgr.shape[0]
    road_roi = frame_bgr[int(0.25 * h) : int(0.85 * h), :]
    mean_luma = float(cv2.cvtColor(road_roi, cv2.COLOR_BGR2GRAY).mean())
    if mean_luma >= 65.0:
        return frame_bgr, False, mean_luma

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    enh_bgr = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return enh_bgr, True, mean_luma


def is_hood_hallucination(bbox: List[float], w: int, h: int) -> bool:
    """Rejects bottom-anchored full-width windshield/dashboard reflection boxes."""
    x1, y1, x2, y2 = bbox
    bw = (x2 - x1) / max(1.0, float(w))
    bh = (y2 - y1) / max(1.0, float(h))
    if bw > 0.68 and y2 > 0.88 * h:
        return True
    if bw > 0.80 and bh > 0.55 and y2 > 0.85 * h:
        return True
    return False


def compute_actor_kinematics(
    dets: List[Dict[str, Any]],
    prev_tracks: Dict[int, Tuple[float, float, float]],
    track_counts: Dict[int, int],
    dt: float,
    w: int,
    h: int,
) -> Tuple[float, Dict[int, float]]:
    """
    Computes Ticket 2 actor risk R_i (looming, lateral intrusion, corridor invasion)
    and returns (frame_loom_score, {track_id: risk}).
    """
    diag = float(np.sqrt(w * h))
    max_risk = 0.0
    frame_risks: Dict[int, float] = {}
    corridor_left, corridor_right = 0.25 * w, 0.75 * w

    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        conf = float(d["conf"])
        label = d["label"]
        tid = d.get("track_id")

        area = max(1.0, (x2 - x1) * (y2 - y1))
        s = float(np.sqrt(area) / max(1.0, diag))
        cx = 0.5 * (x1 + x2) / max(1.0, float(w))
        cy = 0.5 * (y1 + y2) / max(1.0, float(h))

        # Horizontal overlap with ego driving corridor [25%, 75%]
        ov_px = max(0.0, min(x2, corridor_right) - max(x1, corridor_left))
        overlap_x = ov_px / max(1.0, float(w))

        r_inv = 0.0
        if overlap_x >= 0.12 and cy >= 0.25 and conf >= 0.30:
            r_inv = max(0.0, (s - 0.20) * (overlap_x / 0.25) * 8.0)

        r_loom, r_lat = 0.0, 0.0
        w_stab = 0.4
        if tid is not None:
            track_counts[tid] += 1
            if track_counts[tid] >= 2:
                w_stab = 1.0
            if tid in prev_tracks:
                prev_s, prev_cx, prev_t = prev_tracks[tid]
                eff_dt = max(0.05, dt)
                r_loom = float(np.clip(max(0.0, (s - prev_s) / (max(0.04, prev_s) * eff_dt)), 0.0, 5.0))
                r_lat = float(np.clip(max(0.0, (abs(prev_cx - 0.5) - abs(cx - 0.5)) / eff_dt), 0.0, 2.5))
            prev_tracks[tid] = (s, cx, dt)

        w_vru = 1.35 if label in VRU_CLASSES else 1.0
        w_corr = 1.0 if overlap_x > 0.02 else 0.45
        w_prox = float(np.clip(s / 0.14, 0.35, 2.2))

        risk = w_vru * (r_inv + w_stab * w_corr * w_prox * (r_loom + 1.6 * r_lat))
        d["risk"] = round(float(risk), 3)
        if tid is not None:
            frame_risks[tid] = max(frame_risks.get(tid, 0.0), float(risk))
        if risk > max_risk:
            max_risk = float(risk)

    return max_risk, frame_risks


def compute_ego_compensated_flow(
    prev_gray_small: Optional[np.ndarray],
    curr_gray_small: np.ndarray,
    dets: List[Dict[str, Any]],
    prev_ego_vec: Optional[np.ndarray],
    orig_w: int,
    orig_h: int,
    dt: float,
) -> Tuple[float, float, Optional[np.ndarray]]:
    """
    Estimates 4-DOF RANSAC background ego-motion, subtracts it from dense Farneback flow,
    and returns (res_score, jerk_score, ego_vec).
    """
    if prev_gray_small is None:
        return 0.0, 0.0, None

    sh, sw = curr_gray_small.shape[:2]
    sx = sw / max(1.0, float(orig_w))
    sy = sh / max(1.0, float(orig_h))

    # Build background mask excluding detected vehicles and ego hood
    bg_mask = np.full((sh, sw), 255, dtype=np.uint8)
    bg_mask[int(0.84 * sh) :, :] = 0
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        bx1 = max(0, int(x1 * sx) - 4)
        by1 = max(0, int(y1 * sy) - 4)
        bx2 = min(sw, int(x2 * sx) + 4)
        by2 = min(sh, int(y2 * sy) + 4)
        bg_mask[by1:by2, bx1:bx2] = 0

    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray_small, maxCorners=120, qualityLevel=0.02, minDistance=8, mask=bg_mask
    )

    M = None
    inliers_cnt = 0
    if pts_prev is not None and len(pts_prev) >= 12:
        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray_small, curr_gray_small, pts_prev, None)
        if pts_curr is not None and status is not None:
            valid = status.ravel() == 1
            p0 = pts_prev[valid]
            p1 = pts_curr[valid]
            if len(p0) >= 10:
                M, inliers = cv2.estimateAffinePartial2D(
                    p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if inliers is not None:
                    inliers_cnt = int(inliers.sum())

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray_small,
        curr_gray_small,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=13,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )

    ego_vec = None
    jerk_score = 0.0
    if M is not None and inliers_cnt >= 10:
        grid_y, grid_x = np.mgrid[0:sh, 0:sw].astype(np.float32)
        pred_x = (M[0, 0] - 1.0) * grid_x + M[0, 1] * grid_y + M[0, 2]
        pred_y = M[1, 0] * grid_x + (M[1, 1] - 1.0) * grid_y + M[1, 2]
        res_mag = np.hypot(flow[..., 0] - pred_x, flow[..., 1] - pred_y)

        scale = float(np.hypot(M[0, 0], M[1, 0]))
        rot = float(np.arctan2(M[1, 0], M[0, 0]))
        eff_dt = max(0.05, dt)
        ego_vec = np.array(
            [M[0, 2] / eff_dt, M[1, 2] / eff_dt, 100.0 * (scale - 1.0) / eff_dt, 100.0 * rot / eff_dt],
            dtype=np.float32,
        )
        if prev_ego_vec is not None:
            jerk_score = float(np.linalg.norm(ego_vec - prev_ego_vec))
    else:
        res_mag = np.hypot(flow[..., 0], flow[..., 1])

    roi_mag = res_mag[int(0.18 * sh) : int(0.84 * sh), int(0.08 * sw) : int(0.92 * sw)]
    p97_roi = float(np.percentile(roi_mag, 97)) if roi_mag.size else 0.0

    max_actor_res = 0.0
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        bx1, by1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
        bx2, by2 = min(sw, int(x2 * sx)), min(sh, int(y2 * sy))
        if bx2 > bx1 + 2 and by2 > by1 + 2:
            patch = res_mag[by1:by2, bx1:bx2]
            max_actor_res = max(max_actor_res, float(np.percentile(patch, 85)))

    res_score = 0.55 * max_actor_res + 0.45 * p97_roi
    return float(res_score), float(jerk_score), ego_vec


def robust_z_score(values: np.ndarray, floor: float) -> np.ndarray:
    """Ticket 2 per-clip Median/MAD z-scoring + 3-tap [0.25, 0.50, 0.25] smoothing."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    denom = max(1.4826 * mad, floor)
    z = np.clip((arr - med) / denom, 0.0, 12.0)
    if z.size >= 3:
        z = np.convolve(np.pad(z, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
    return z


# ---------------------------------------------------------------------------
# Slick Real-Time HUD Rendering & Dark-Mode Telemetry Plots
# ---------------------------------------------------------------------------

def draw_live_hud(
    frame_bgr: np.ndarray,
    dets: List[Dict[str, Any]],
    t_s: float,
    frame_idx: int,
    duration_s: float,
    loom_raw: float,
    res_raw: float,
    jerk_raw: float,
    clahe_on: bool,
    live_fps: float,
) -> np.ndarray:
    """Renders crisp ADAS-style bounding boxes and live telemetry onto the streamed frame."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Subtle ego-corridor guide rails
    c_left, c_right = int(0.25 * w), int(0.75 * w)
    cv2.line(vis, (c_left, int(0.86 * h)), (int(0.40 * w), int(0.48 * h)), (90, 130, 140), 1, cv2.LINE_AA)
    cv2.line(vis, (c_right, int(0.86 * h)), (int(0.60 * w), int(0.48 * h)), (90, 130, 140), 1, cv2.LINE_AA)

    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        risk = float(d.get("risk", 0.0))
        tid = d.get("track_id")
        lbl = d["label"]
        conf = float(d["conf"])

        if risk >= 2.2:
            color = (60, 60, 255)   # High risk: bright red
            thick = 3
        elif risk >= 1.0:
            color = (0, 195, 255)   # Elevated risk: amber
            thick = 2
        else:
            color = (110, 235, 160) # Routine tracked actor: mint green
            thick = 2

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        tag = f"#{tid if tid is not None else '?'} {lbl} {conf:.2f}"
        if risk >= 1.0:
            tag += f" | R:{risk:.1f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 4, ty - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Top translucent HUD header bar
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (12, 16, 24), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

    clahe_tag = "CLAHE:ON" if clahe_on else "CLAHE:OFF"
    hud_left = f"LIVE EDGE SCOUT  |  t={t_s:05.2f}s / {duration_s:04.1f}s  |  F:{frame_idx:04d}  |  {live_fps:.1f} FPS"
    hud_right = f"LOOM:{loom_raw:.2f}  RES:{res_raw:.1f}  JERK:{jerk_raw:.1f}  [{clahe_tag}]"

    cv2.putText(vis, hud_left, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (114, 239, 221), 1, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    cv2.putText(
        vis,
        hud_right,
        (max(14, w - rw - 14), 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 209, 102) if loom_raw >= 1.8 else (210, 220, 230),
        1,
        cv2.LINE_AA,
    )

    # Bottom progress bar
    prog = float(np.clip(t_s / max(0.1, duration_s), 0.0, 1.0))
    cv2.rectangle(vis, (0, h - 6), (w, h), (30, 36, 48), -1)
    cv2.rectangle(vis, (0, h - 6), (int(w * prog), h), (72, 191, 227), -1)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def render_live_signal_figure(
    ts: List[float],
    loom_vals: List[float],
    res_vals: List[float],
    jerk_vals: List[float],
    duration_s: float,
    fused: Optional[np.ndarray] = None,
    threshold: float = 2.8,
    peak_t: Optional[float] = None,
    peak_score: Optional[float] = None,
) -> plt.Figure:
    """Renders a sleek dark-mode telemetry figure (live streaming or finalized z-scores)."""
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=130)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#141923")

    if fused is not None:
        ax.plot(ts, loom_vals, color="#ff6b6b", linewidth=1.3, alpha=0.85, label="Looming (z)")
        ax.plot(ts, res_vals, color="#48bfe3", linewidth=1.1, alpha=0.75, label="Residual Flow (z)")
        ax.plot(ts, jerk_vals, color="#ffd166", linewidth=1.1, alpha=0.75, label="Ego Jerk (z)")
        ax.plot(ts, fused, color="#ffffff", linewidth=2.3, label="Fused Anomaly Score")
        ax.axhline(threshold, color="#ff4d6d", linestyle="--", linewidth=1.4, label=f"Threshold (τ={threshold:.1f})")
        if peak_t is not None and peak_score is not None:
            ax.axvline(peak_t, color="#72efdd", linestyle=":", linewidth=1.6)
            ax.scatter([peak_t], [peak_score], color="#72efdd", s=55, zorder=5)
            ax.annotate(
                f"Peak {peak_score:.2f} @ {peak_t:.2f}s",
                (peak_t, peak_score),
                xytext=(8, 6),
                textcoords="offset points",
                color="#72efdd",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_title("Finalized Edge Scout Robust Z-Score & Fused Anomaly Curve", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Robust z / Fused Score", fontsize=8.5)
    else:
        # Scale raw signals gently so all three are readable live on one axis
        ax.plot(ts, loom_vals, color="#ff6b6b", linewidth=2.0, label="Actor Looming Risk (raw)")
        ax.plot(ts, np.array(res_vals) / 3.0, color="#48bfe3", linewidth=1.4, alpha=0.85, label="Residual Flow / 3")
        ax.plot(ts, np.array(jerk_vals) / 20.0, color="#ffd166", linewidth=1.3, alpha=0.85, label="Ego Jerk / 20")
        ax.set_title("Live Streaming Kinematics (Pre-Normalization)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Live Signal Magnitude", fontsize=8.5)

    ax.set_xlim(0.0, max(5.0, duration_s))
    ax.set_xlabel("Clip Time (seconds)", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.2)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.6)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Live Edge Scout Runner (Streams Frames + Builds Exact ScoutReport Dict)
# ---------------------------------------------------------------------------

def run_live_edge_scout(
    video_path: Path,
    clip_id: str,
    threshold: float,
    sample_fps: float,
    ui_render_every: int,
    video_slot: Any,
    chart_slot: Any,
    status_slot: Any,
) -> Tuple[Dict[str, Any], plt.Figure]:
    """
    Streams the .mp4 live through YOLO11n + ByteTrack + RANSAC optical flow,
    updating the Streamlit video HUD and rolling telemetry chart in real time.
    """
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    duration_s = round(total_frames / max(1.0, fps), 2)
    stride = max(1, int(round(fps / max(1.0, sample_fps))))

    ts_list: List[float] = []
    fidx_list: List[int] = []
    loom_raw_list: List[float] = []
    res_raw_list: List[float] = []
    jerk_raw_list: List[float] = []

    dets_by_sampled_frame: Dict[int, List[Dict[str, Any]]] = {}
    track_peak_risk: Dict[int, float] = defaultdict(float)
    track_label_map: Dict[int, str] = {}

    prev_tracks: Dict[int, Tuple[float, float, float]] = {}
    track_counts: Dict[int, int] = defaultdict(int)
    prev_gray_small: Optional[np.ndarray] = None
    prev_ego_vec: Optional[np.ndarray] = None

    sampled_count = 0
    f_idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if f_idx % stride == 0:
                ret, frame_bgr = cap.retrieve()
                if not ret:
                    break

                t_s = f_idx / max(1.0, fps)
                dt = stride / max(1.0, fps)

                enh_bgr, clahe_on, _ = enhance_if_dark(frame_bgr)
                conf_thr = 0.15 if clahe_on else 0.25

                res = model.track(
                    enh_bgr,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=list(TRAFFIC_CLASSES.keys()),
                    conf=conf_thr,
                    verbose=False,
                    device=device,
                    half=False,
                )

                dets: List[Dict[str, Any]] = []
                if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                    boxes = res[0].boxes
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy()
                    id_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy_arr)

                    for xyxy, cls_id, cf, tid in zip(xyxy_arr, cls_arr, conf_arr, id_arr):
                        bbox = [int(round(v)) for v in xyxy.tolist()]
                        if is_hood_hallucination(bbox, orig_w, orig_h):
                            continue
                        lbl = TRAFFIC_CLASSES.get(int(cls_id), "car")
                        dets.append(
                            {
                                "bbox": bbox,
                                "label": lbl,
                                "conf": round(float(cf), 3),
                                "track_id": int(tid) if tid is not None else None,
                            }
                        )

                loom_raw, frame_risks = compute_actor_kinematics(
                    dets, prev_tracks, track_counts, dt, orig_w, orig_h
                )
                for tid, rk in frame_risks.items():
                    if rk > track_peak_risk[tid]:
                        track_peak_risk[tid] = rk
                for d in dets:
                    if d["track_id"] is not None:
                        track_label_map[d["track_id"]] = d["label"]

                # Downscaled gray for fast RANSAC + Farneback flow
                small_gray = cv2.resize(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA
                )
                res_raw, jerk_raw, prev_ego_vec = compute_ego_compensated_flow(
                    prev_gray_small, small_gray, dets, prev_ego_vec, orig_w, orig_h, dt
                )
                prev_gray_small = small_gray

                ts_list.append(round(t_s, 2))
                fidx_list.append(f_idx)
                loom_raw_list.append(loom_raw)
                res_raw_list.append(res_raw)
                jerk_raw_list.append(jerk_raw)
                dets_by_sampled_frame[f_idx] = dets

                sampled_count += 1
                if sampled_count % max(1, ui_render_every) == 0 or sampled_count == 1:
                    elapsed = max(0.05, time.perf_counter() - t0)
                    live_fps = sampled_count / elapsed
                    hud_rgb = draw_live_hud(
                        frame_bgr, dets, t_s, f_idx, duration_s, loom_raw, res_raw, jerk_raw, clahe_on, live_fps
                    )
                    video_slot.image(hud_rgb, use_container_width=True)

                    if sampled_count % max(2, ui_render_every * 2) == 0 or sampled_count == 1:
                        fig_live = render_live_signal_figure(
                            ts_list, loom_raw_list, res_raw_list, jerk_raw_list, duration_s
                        )
                        chart_slot.pyplot(fig_live, use_container_width=True)
                        plt.close(fig_live)

                    status_slot.markdown(
                        f'<span class="nexar-pill pill-live">⚡ STREAMING EDGE SCOUT</span> '
                        f'Frame **{f_idx}/{total_frames}** (`t={t_s:.1f}s`) · '
                        f'Tracked Actors: **{len(dets)}** · Device: `{device}`',
                        unsafe_allow_html=True,
                    )

            f_idx += 1
    finally:
        cap.release()
        del model
        release_gpu_vram()

    # Finalize Ticket 2 Robust Z-Scoring & Peak-Preserving Fusion
    z_loom = robust_z_score(np.array(loom_raw_list), floor=0.30)
    z_res = robust_z_score(np.array(res_raw_list), floor=1.60)
    z_jerk = robust_z_score(np.array(jerk_raw_list), floor=14.0)
    fused = np.maximum(0.45 * z_loom + 0.35 * z_res + 0.20 * z_jerk, 0.70 * z_loom)

    peak_idx = int(np.argmax(fused)) if fused.size else 0
    peak_score = round(float(fused[peak_idx]), 3) if fused.size else 0.0
    peak_t = float(ts_list[peak_idx]) if ts_list else 0.0
    peak_frame_idx = int(fidx_list[peak_idx]) if fidx_list else 0
    decision = "ESCALATE_TO_SWARM" if peak_score >= threshold else "EARLY_EXIT_NORMAL"

    # Build 6-frame suspect window & Track-Consistent SoM Contact Sheet
    LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    offsets = [-3.0, -2.0, -1.2, -0.6, 0.0, 0.8]
    raw_targets = [float(np.clip(peak_t + off, 0.0, max(0.1, duration_s - 0.05))) for off in offsets]

    # Snap targets to nearest sampled frame indices so we have exact tracked detections
    fidx_arr = np.array(fidx_list, dtype=np.int32)
    ts_arr = np.array(ts_list, dtype=np.float64)
    chosen_indices: List[int] = []
    for target_t in raw_targets:
        nearest_pos = int(np.argmin(np.abs(ts_arr - target_t)))
        fi = int(fidx_arr[nearest_pos])
        if chosen_indices and fi <= chosen_indices[-1]:
            # Ensure strictly increasing frame indices when peak is near clip start
            next_pos = min(len(fidx_arr) - 1, nearest_pos + 1)
            while next_pos < len(fidx_arr) - 1 and int(fidx_arr[next_pos]) <= chosen_indices[-1]:
                next_pos += 1
            fi = int(fidx_arr[next_pos])
        chosen_indices.append(fi)

    chosen_timestamps = [round(fi / max(1.0, fps), 2) for fi in chosen_indices]

    # Assign track-consistent Set-of-Mark IDs ranked by peak_risk
    window_tids = set()
    for fi in chosen_indices:
        for d in dets_by_sampled_frame.get(fi, []):
            if d.get("track_id") is not None:
                window_tids.add(int(d["track_id"]))

    ranked_tids = sorted(window_tids, key=lambda t: track_peak_risk.get(t, 0.0), reverse=True)
    tid_to_som = {tid: idx + 1 for idx, tid in enumerate(ranked_tids)}
    next_som_id = len(ranked_tids) + 1

    detections_for_sheet: Dict[int, List[Dict[str, Any]]] = {}
    som_registry: Dict[str, List[Dict[str, Any]]] = {}
    tid_appearances: Dict[int, int] = defaultdict(int)

    for fi in chosen_indices:
        frame_entries: List[Dict[str, Any]] = []
        for d in dets_by_sampled_frame.get(fi, []):
            tid = d.get("track_id")
            if tid is not None:
                sid = tid_to_som[int(tid)]
                tid_appearances[int(tid)] += 1
            else:
                sid = next_som_id
                next_som_id += 1
            entry = {
                "som_id": int(sid),
                "label": d["label"],
                "bbox": list(d["bbox"]),
                "conf": float(d["conf"]),
                "track_id": int(tid) if tid is not None else None,
            }
            frame_entries.append(entry)
        #detections_for_sheet[fi] = frame_entries
        #som_registry[str(fi)] = frame_entries
        detections_for_sheet[fi] = [_to_vision_detection(e) for e in frame_entries]
        som_registry[str(fi)] = frame_entries

    top_suspect_tracks = [
        {
            "som_id": tid_to_som[tid],
            "track_id": tid,
            "label": track_label_map.get(tid, "car"),
            "peak_risk": round(float(track_peak_risk.get(tid, 0.0)), 3),
            "appearances": int(tid_appearances.get(tid, 0)),
        }
        for tid in ranked_tids[:8]
    ]

    sheet_out = LIVE_CACHE_DIR / f"{clip_id}_live_sheet.jpg"
    sheet_path, _ = build_som_contact_sheet(
        video_path=video_path,
        frame_indices=chosen_indices,
        detections_by_frame=detections_for_sheet,
        output_path=sheet_out,
    )

    fig_final = render_live_signal_figure(
        ts_list,
        z_loom.tolist(),
        z_res.tolist(),
        z_jerk.tolist(),
        duration_s,
        fused=fused,
        threshold=threshold,
        peak_t=peak_t,
        peak_score=peak_score,
    )
    chart_slot.pyplot(fig_final, use_container_width=True)

    scout_report = {
        "clip_id": clip_id,
        "video_path": str(video_path),
        "decision": decision,
        "peak_score": peak_score,
        "escalate_threshold": threshold,
        "peak_timestamp_s": peak_t,
        "peak_frame_idx": peak_frame_idx,
        "fps": round(fps, 2),
        "duration_s": duration_s,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "signal_summary": {
            "max_z_looming": round(float(np.max(z_loom)), 3) if z_loom.size else 0.0,
            "max_z_residual_flow": round(float(np.max(z_res)), 3) if z_res.size else 0.0,
            "max_z_ego_jerk": round(float(np.max(z_jerk)), 3) if z_jerk.size else 0.0,
            "peak_z_looming_at_peak": round(float(z_loom[peak_idx]), 3) if z_loom.size else 0.0,
            "peak_z_residual_at_peak": round(float(z_res[peak_idx]), 3) if z_res.size else 0.0,
            "peak_z_jerk_at_peak": round(float(z_jerk[peak_idx]), 3) if z_jerk.size else 0.0,
        },
        "suspect_timestamps_s": chosen_timestamps,
        "suspect_frame_indices": chosen_indices,
        "contact_sheet_path": str(sheet_path),
        "som_registry": som_registry,
        "top_suspect_tracks": top_suspect_tracks,
    }
    return scout_report, fig_final


# ---------------------------------------------------------------------------
# Live Local VLM Helper (Ollama bonsai-2:4b, INR 0.00)
# ---------------------------------------------------------------------------

def run_live_bonsai(scout_report: Dict[str, Any], model_tag: str = "bonsai-2:4b") -> Dict[str, Any]:
    """Runs local ternary-weight Ollama bonsai-2:4b on the live-generated 2x3 SoM sheet."""
    from langchain_ollama import ChatOllama

    release_gpu_vram()
    t0 = time.perf_counter()

    kwargs: Dict[str, Any] = {
        "model": model_tag,
        "temperature": 0.1,
        "num_predict": 768,
        "format": "json",
    }
    if "reasoning" in getattr(ChatOllama, "model_fields", {}):
        kwargs["reasoning"] = False
    llm = ChatOllama(**kwargs)

    sheet_uri = encode_image_base64(scout_report["contact_sheet_path"])
    pseudo_state = {
        "clip_id": scout_report["clip_id"],
        "duration_s": float(scout_report["duration_s"]),
        "fps": float(scout_report["fps"]),
        "scout_peak_score": float(scout_report["peak_score"]),
        "scout_peak_timestamp_s": float(scout_report["peak_timestamp_s"]),
        "scout_signal_summary": scout_report.get("signal_summary", {}),
        "suspect_timestamps_s": scout_report.get("suspect_timestamps_s", []),
        "suspect_frame_indices": scout_report.get("suspect_frame_indices", []),
        "top_suspect_tracks": scout_report.get("top_suspect_tracks", []),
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
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                {"type": "text", "text": _format_scout_context(pseudo_state)},
                {"type": "image_url", "image_url": sheet_uri},
            ]
        ),
    ]

    resp = llm.invoke(messages)
    raw_text = _content_to_str(resp.content)
    candidate = _extract_json_object(raw_text)
    try:
        parsed = AnalystHypothesis.model_validate_json(candidate).model_dump()
    except (ValidationError, json.JSONDecodeError):
        data = json.loads(candidate)
        is_haz = bool(data.get("is_hazard_likely", False))
        parsed = {
            "is_hazard_likely": is_haz,
            "hazard_type": data.get("hazard_type", "near_miss" if is_haz else "normal_driving"),
            "suspect_som_ids": [int(x) for x in (data.get("suspect_som_ids") or []) if str(x).isdigit()],
            "estimated_alert_time_s": data.get("estimated_alert_time_s"),
            "estimated_event_time_s": data.get("estimated_event_time_s"),
            "confidence": float(np.clip(float(data.get("confidence", 0.6)), 0.0, 1.0)),
            "evidence_summary": str(data.get("evidence_summary", "")),
        }

    is_haz = bool(parsed["is_hazard_likely"])
    conf = float(parsed["confidence"])
    prob = round(max(0.50, conf) if is_haz else min(0.49, 1.0 - conf), 3)
    return {
        "model": model_tag,
        "prediction": "COLLISION_OR_NEAR_MISS" if is_haz else "NORMAL_DRIVING",
        "binary_label": 1 if is_haz else 0,
        "probability": prob,
        "predicted_alert_time_s": parsed.get("estimated_alert_time_s") if is_haz else None,
        "predicted_event_time_s": parsed.get("estimated_event_time_s") if is_haz else None,
        "rationale": parsed.get("evidence_summary", ""),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "cost_inr": 0.0,
    }


# ---------------------------------------------------------------------------
# Live LangGraph Swarm Streaming Runner (Real-Time Node-by-Node Updates)
# ---------------------------------------------------------------------------

def _render_analyst_card(hyp: Dict[str, Any], c_entry: Dict[str, Any]) -> None:
    icon = "🔴" if hyp.get("is_hazard_likely") else "🟢"
    with st.container(border=True):
        st.markdown(
            f"**🧠 Node 1 — Lead Analyst (`{DEFAULT_SWARM_MODELS['analyst']}`)** · "
            f"`{c_entry.get('latency_s', 0)}s` · `₹{c_entry.get('cost_inr', 0):.4f}`\n\n"
            f"{icon} Claim: **`{str(hyp.get('hazard_type', '')).upper()}`** · "
            f"Confidence: **`{hyp.get('confidence', 0.0):.2f}`** · "
            f"Suspects: `{hyp.get('suspect_som_ids', [])}` · "
            f"Alert: `{hyp.get('estimated_alert_time_s')}` / Event: `{hyp.get('estimated_event_time_s')}`"
        )
        st.write(hyp.get("evidence_summary", ""))


def _render_tool_card(art: Dict[str, Any], crop_container: Any) -> None:
    boost = " · CLAHE Night Boost" if art.get("night_boosted") else ""
    with st.container(border=True):
        st.markdown(
            f"**🔬 Node 2 — Active-Vision Tool (`OpenCV`, ₹0.00)** · "
            f"Loop **#{art.get('loop_idx', 1)}** (`{art.get('triggered_by', '')}`){boost}\n\n"
            f"Action: **`{art.get('tool_name')}`** @ Frame `{art.get('frame_idx')}` "
            f"(`t={art.get('timestamp_s')}s`, `{art.get('mode', '')}`)"
        )
    art_path_raw = art.get("image_path")
    if art_path_raw:
        art_p = Path(str(art_path_raw).replace("\\", "/"))
        if not art_p.exists():
            art_p = PROJECT_ROOT / art_p
        if art_p.exists():
            with crop_container:
                st.image(
                    str(art_p),
                    caption=(
                        f"Live Pop-Out Active-Vision Crop · Loop #{art.get('loop_idx', 1)} "
                        f"@ {art.get('timestamp_s')}s ({art.get('mode', '')})"
                        + (" [CLAHE]" if art.get("night_boosted") else "")
                    ),
                    use_container_width=True,
                )


def _render_critic_card(cr: Dict[str, Any], c_entry: Dict[str, Any], critic_round: int) -> None:
    stance = cr.get("stance", "")
    icon = "🛡️" if stance == "CHALLENGE" else ("✅" if stance == "SUPPORT" else "🔍")
    with st.container(border=True):
        st.markdown(
            f"**{icon} Node 3 — De-Anchored Critic Round {critic_round} "
            f"(`{DEFAULT_SWARM_MODELS['critic']}`)** · "
            f"`{c_entry.get('latency_s', 0)}s` · `₹{c_entry.get('cost_inr', 0):.4f}`\n\n"
            f"Stance: **`{stance}`** · False-Alarm Risk: **`{str(cr.get('false_alarm_risk', '')).upper()}`**"
        )
        st.write(cr.get("critique", ""))


def _render_judge_card(final_verdict: Dict[str, Any], c_entry: Dict[str, Any]) -> None:
    icon = "🚨" if final_verdict.get("binary_label") == 1 else "✅"
    with st.container(border=True):
        st.markdown(
            f"**{icon} Node 4 — Visual Judge Verdict (`{DEFAULT_SWARM_MODELS['judge']}`)** · "
            f"`{c_entry.get('latency_s', 0)}s` · `₹{c_entry.get('cost_inr', 0):.4f}`\n\n"
            f"Prediction: **`{final_verdict['prediction']}`** · "
            f"Calibrated Probability: **`{final_verdict['probability']:.2f}`** · "
            f"Alert: `{final_verdict.get('predicted_alert_time_s')}` / "
            f"Event: `{final_verdict.get('predicted_event_time_s')}`"
        )
        st.write(final_verdict.get("rationale", ""))


def stream_live_swarm(
    scout_report: Dict[str, Any],
    max_loops: int,
    debate_container: Any,
    crop_container: Any,
) -> Dict[str, Any]:
    """
    Executes the LangGraph Swarm with live status feedback and payload-key matching,
    falling back cleanly to `run_swarm_on_scout_report` if stream updates yield no verdict.
    """
    graph = build_swarm_graph()
    initial_state: Dict[str, Any] = {
        "clip_id": scout_report["clip_id"],
        "video_path": scout_report["video_path"],
        "duration_s": float(scout_report["duration_s"]),
        "fps": float(scout_report["fps"]),
        "contact_sheet_path": scout_report["contact_sheet_path"],
        "scout_peak_score": float(scout_report["peak_score"]),
        "scout_peak_timestamp_s": float(scout_report["peak_timestamp_s"]),
        "scout_signal_summary": scout_report.get("signal_summary", {}),
        "suspect_frame_indices": scout_report.get("suspect_frame_indices", []),
        "suspect_timestamps_s": scout_report.get("suspect_timestamps_s", []),
        "top_suspect_tracks": scout_report.get("top_suspect_tracks", []),
        "som_registry": scout_report.get("som_registry", {}),
        "loop_count": 0,
        "max_loops": max_loops,
        "analyst_hypothesis": None,
        "critic_review": None,
        "critic_history": [],
        "tool_artifacts": [],
        "final_verdict": None,
        "cost_log": [],
    }

    t0 = time.perf_counter()
    cost_log: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []
    final_verdict: Dict[str, Any] = {}
    loops_used = 0
    critic_round = 0
    rendered_any = False

    with debate_container:
        status_box = st.status(
            f"⏳ Cloud Swarm running: Lead Analyst (`{DEFAULT_SWARM_MODELS['analyst']}`) inspecting 2×3 sheet (~20–60s)...",
            expanded=True,
        )

    for step_update in graph.stream(initial_state, stream_mode="updates"):
        if not isinstance(step_update, dict):
            continue
        for _, delta in step_update.items():
            if not isinstance(delta, dict):
                continue

            if delta.get("cost_log"):
                cost_log.extend(delta["cost_log"])
            c_entry = (delta.get("cost_log") or [{}])[-1]

            if delta.get("analyst_hypothesis"):
                rendered_any = True
                status_box.update(label="🔬 Analyst done — checking Physics Auto-Zoom & Critic...")
                with debate_container:
                    _render_analyst_card(delta["analyst_hypothesis"], c_entry)

            if delta.get("tool_artifacts"):
                rendered_any = True
                loops_used = int(delta.get("loop_count", loops_used + 1))
                status_box.update(
                    label=f"🛡️ Active-Vision crop ready — De-Anchored Critic (`{DEFAULT_SWARM_MODELS['critic']}`) verifying..."
                )
                for art in delta["tool_artifacts"]:
                    artifacts.append(art)
                    with debate_container:
                        _render_tool_card(art, crop_container)

            if delta.get("critic_review") or delta.get("critic_history"):
                rendered_any = True
                cr = delta.get("critic_review") or delta["critic_history"][-1]
                critic_round += 1
                status_box.update(
                    label=f"⚖️ Critic done — Visual Judge (`{DEFAULT_SWARM_MODELS['judge']}`) synthesizing verdict..."
                )
                with debate_container:
                    _render_critic_card(cr, c_entry, critic_round)

            if delta.get("final_verdict"):
                rendered_any = True
                final_verdict = delta["final_verdict"]
                with debate_container:
                    _render_judge_card(final_verdict, c_entry)

    # Fallback if graph.stream yielded no verdict
    if not final_verdict:
        status_box.update(label="🔄 Running direct `run_swarm_on_scout_report` fallback...")
        res = run_swarm_on_scout_report(graph, scout_report, max_loops=max_loops)
        final_verdict = res.get("final_verdict") or {}
        cost_log = res.get("cost_log") or []
        artifacts = res.get("tool_artifacts") or []
        loops_used = int(res.get("loops_used", 0))

        if not rendered_any:
            with debate_container:
                if res.get("analyst_hypothesis"):
                    a_cost = next((c for c in cost_log if c.get("node") == "analyst"), {})
                    _render_analyst_card(res["analyst_hypothesis"], a_cost)
                for art in artifacts:
                    _render_tool_card(art, crop_container)
                for idx, cr in enumerate(res.get("critic_history") or [], start=1):
                    c_cost = next((c for c in cost_log if str(c.get("node", "")).startswith("critic")), {})
                    _render_critic_card(cr, c_cost, idx)
                if final_verdict:
                    j_cost = next((c for c in cost_log if c.get("node") == "judge"), {})
                    _render_judge_card(final_verdict, j_cost)

    total_inr = round(sum(float(c.get("cost_inr", 0.0)) for c in cost_log), 6)
    status_box.update(
        label=f"✅ Cloud Swarm Complete · {loops_used} active-vision loop(s) · ₹{total_inr:.4f}",
        state="complete",
        expanded=False,
    )
    return {
        "final_verdict": final_verdict,
        "cost_log": cost_log,
        "total_cost_inr": total_inr,
        "loops_used": loops_used,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "artifacts": artifacts,
    }
# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

gt_data = load_gt()

st.sidebar.title("🚘 Project Nexar · LIVE")
st.sidebar.caption("Real-Time Hybrid Edge-Cloud Multi-Agent Inference")

source_mode = st.sidebar.radio(
    "Video Source",
    ["Showcase Nexar Clips", "All Local Raw Clips", "Upload Custom .mp4"],
)

selected_video_path: Optional[Path] = None
selected_clip_id: str = "custom"

if source_mode == "Showcase Nexar Clips":
    avail_presets = [cid for cid in SHOWCASE_PRESETS if (RAW_VIDEOS_DIR / f"{cid}.mp4").exists()]
    if avail_presets:
        selected_clip_id = st.sidebar.selectbox(
            "Select Showcase Clip",
            avail_presets,
            format_func=lambda cid: SHOWCASE_PRESETS[cid],
        )
        selected_video_path = RAW_VIDEOS_DIR / f"{selected_clip_id}.mp4"
    else:
        st.sidebar.warning("No local `.mp4` files found in `data/raw_videos/`.")
elif source_mode == "All Local Raw Clips":
    all_mp4s = sorted(RAW_VIDEOS_DIR.glob("*.mp4")) if RAW_VIDEOS_DIR.exists() else []
    if all_mp4s:
        chosen = st.sidebar.selectbox("Select Local Clip", all_mp4s, format_func=lambda p: p.name)
        selected_video_path = chosen
        selected_clip_id = chosen.stem
    else:
        st.sidebar.warning("No `.mp4` files found in `data/raw_videos/`.")
else:
    uploaded = st.sidebar.file_uploader("Upload Dashcam Clip (.mp4)", type=["mp4", "mov", "avi"])
    if uploaded is not None:
        LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = LIVE_CACHE_DIR / f"uploaded_{Path(uploaded.name).stem}.mp4"
        tmp_path.write_bytes(uploaded.read())
        selected_video_path = tmp_path
        selected_clip_id = Path(uploaded.name).stem

st.sidebar.markdown("---")
pipeline_mode = st.sidebar.selectbox(
    "Slow-Path Verification Backend",
    [
        "Edge Scout + Full Cloud Swarm (Live LangGraph)",
        "Edge Scout + Local Bonsai-2:4b (100% Offline, ₹0.00)",
        "Head-to-Head Live Race (Local Bonsai-2 vs. Full Swarm)",
    ],
)

threshold = st.sidebar.slider("Edge Scout Escalation Threshold (τ)", 1.8, 4.0, 2.8, 0.1)
sample_fps = st.sidebar.select_slider("Edge Stream Sample Rate (FPS)", options=[3.0, 5.0, 6.0], value=5.0)
ui_render_every = st.sidebar.select_slider(
    "HUD Refresh Cadence (every N sampled frames)",
    options=[1, 2, 3],
    value=1,
    help="1 = smoothest visual HUD for LinkedIn screen recordings; 2-3 = faster scan.",
)
force_escalate = st.sidebar.toggle("Force VLM Verification (Ignore Early-Exit)", value=False)
show_gt_check = st.sidebar.toggle("Show Post-Run Ground-Truth Audit", value=True)
ollama_tag = st.sidebar.text_input("Local Ollama Model Tag", value="bonsai-2:4b")

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Run Live Triage Stream", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Main Theater Layout
# ---------------------------------------------------------------------------

st.title("🚘 Project Nexar: Real-Time Edge-Cloud Dashcam Triage")
st.caption(
    "Local Edge Scout (`YOLO11n + ByteTrack + RANSAC Residual Flow`) → "
    "Track-Consistent `2×3` SoM Compression → Live Multi-Agent Verification"
)

kpi_row = st.empty()
status_banner = st.empty()

col_video, col_chart = st.columns([1.35, 1.0], gap="medium")
with col_video:
    st.subheader("1. Live Edge Scout Vision Stream")
    video_slot = st.empty()
with col_chart:
    st.subheader("2. Real-Time Kinematics Telemetry")
    chart_slot = st.empty()

if not run_btn:
    if selected_video_path and selected_video_path.exists():
        video_slot.video(str(selected_video_path))
        chart_slot.info(
            "Click **🚀 Run Live Triage Stream** in the sidebar to launch live YOLO11n + ByteTrack "
            "tracking, RANSAC ego-motion compensation, and real-time multi-agent verification."
        )
    else:
        st.info("Select or upload a dashcam `.mp4` clip in the sidebar to begin.")
    st.stop()

if not selected_video_path or not selected_video_path.exists():
    st.error("Selected video file does not exist.")
    st.stop()


# ---------------------------------------------------------------------------
# STAGE 1: Real-Time Local Edge Scout Execution
# ---------------------------------------------------------------------------

scout_report, fig_final = run_live_edge_scout(
    video_path=selected_video_path,
    clip_id=selected_clip_id,
    threshold=threshold,
    sample_fps=float(sample_fps),
    ui_render_every=int(ui_render_every),
    video_slot=video_slot,
    chart_slot=chart_slot,
    status_slot=status_banner,
)
plt.close(fig_final)

escalated = scout_report["decision"] == "ESCALATE_TO_SWARM"
will_run_vlm = escalated or force_escalate

if escalated:
    status_banner.markdown(
        f'<span class="nexar-pill pill-warn">🚨 ESCALATED TO SLOW PATH</span> '
        f'Peak **{scout_report["peak_score"]:.2f}** ≥ τ={threshold:.1f} @ **{scout_report["peak_timestamp_s"]:.2f}s** · '
        f'Edge Scan: **{scout_report["runtime_s"]:.1f}s** (₹0.00)',
        unsafe_allow_html=True,
    )
elif force_escalate:
    status_banner.markdown(
        f'<span class="nexar-pill pill-warn">⚡ EARLY-EXIT OVERRIDDEN (DEMO MODE)</span> '
        f'Peak **{scout_report["peak_score"]:.2f}** < τ={threshold:.1f} · Proceeding to VLM verification.',
        unsafe_allow_html=True,
    )
else:
    status_banner.markdown(
        f'<span class="nexar-pill pill-safe">✅ OFFLINE EARLY-EXIT (₹0.00)</span> '
        f'Peak **{scout_report["peak_score"]:.2f}** < τ={threshold:.1f} · '
        f'Cleared locally in **{scout_report["runtime_s"]:.1f}s** with zero cloud tokens.',
        unsafe_allow_html=True,
    )

st.markdown("---")


# ---------------------------------------------------------------------------
# STAGE 2: Grounded Visual Evidence + Live VLM Triage Feed
# ---------------------------------------------------------------------------

col_vis, col_trace = st.columns([1.0, 1.25], gap="medium")

with col_vis:
    st.subheader("3. Track-Consistent SoM & Active Vision")
    sheet_p = Path(scout_report["contact_sheet_path"])
    if sheet_p.exists():
        ts_str = ", ".join(f"{t:.2f}s" for t in scout_report["suspect_timestamps_s"])
        st.image(
            str(sheet_p),
            caption=f"Generated 2×3 Set-of-Mark Contact Sheet ({ts_str})",
            use_container_width=True,
        )
    crop_container = st.container()

bonsai_result: Optional[Dict[str, Any]] = None
swarm_result: Optional[Dict[str, Any]] = None

with col_trace:
    st.subheader("4. Live Multi-Agent Verification Trace")

    if not will_run_vlm:
        st.success(
            f"**Fast-Path Complete:** Clip `{selected_clip_id}` scored `peak={scout_report['peak_score']:.2f}` "
            f"(below `τ={threshold:.1f}`). Routine driving filtered 100% locally at **₹0.00**."
        )
    else:
        #run_bonsai = "Bonsai" in pipeline_mode
        #run_swarm = "Swarm" in pipeline_mode
        run_bonsai = "bonsai" in pipeline_mode.lower()
        run_swarm = "swarm" in pipeline_mode.lower()

        if run_bonsai:
            with st.spinner(f"Running local ternary-weight `{ollama_tag}` on GPU (₹0.00)..."):
                try:
                    bonsai_result = run_live_bonsai(scout_report, model_tag=ollama_tag)
                    b_icon = "🚨" if bonsai_result["binary_label"] == 1 else "✅"
                    with st.container(border=True):
                        st.markdown(
                            f"**🌿 Local Edge VLM (`{ollama_tag}`, 100% Offline)** · "
                            f"`{bonsai_result['runtime_s']}s` · `₹0.0000`\n\n"
                            f"{b_icon} Verdict: **`{bonsai_result['prediction']}`** · "
                            f"Probability: **`{bonsai_result['probability']:.2f}`** · "
                            f"Alert: `{bonsai_result['predicted_alert_time_s']}` / "
                            f"Event: `{bonsai_result['predicted_event_time_s']}`"
                        )
                        st.write(bonsai_result["rationale"])
                except Exception as exc:
                    st.error(f"Local Ollama `{ollama_tag}` failed: {exc}")

        if run_swarm:
            debate_container = st.container()
            try:
                swarm_result = stream_live_swarm(
                    scout_report=scout_report,
                    max_loops=2,
                    debate_container=debate_container,
                    crop_container=crop_container,
                )
            #except Exception as exc:
            #    st.error(f"Cloud Swarm execution failed: {exc}")
            except Exception as exc:
                st.error(f"Cloud Swarm execution failed: {exc}")
                st.exception(exc)


# ---------------------------------------------------------------------------
# Final KPI Strip & Optional Ground-Truth Verification
# ---------------------------------------------------------------------------

final_pred_label = "SAFE"
final_prob_str = "Early-Exit"
total_spend = 0.0
loops_display = 0

if swarm_result and swarm_result.get("final_verdict"):
    fv = swarm_result["final_verdict"]
    final_pred_label = "HAZARD" if fv["binary_label"] == 1 else "NORMAL"
    final_prob_str = f"p = {fv['probability']:.2f}"
    total_spend = float(swarm_result["total_cost_inr"])
    loops_display = int(swarm_result["loops_used"])
elif bonsai_result:
    final_pred_label = "HAZARD" if bonsai_result["binary_label"] == 1 else "NORMAL"
    final_prob_str = f"p = {bonsai_result['probability']:.2f}"
    total_spend = 0.0
    loops_display = 0

with kpi_row.container():
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Clip ID", selected_clip_id, f"{scout_report['duration_s']}s @ {scout_report['fps']} FPS")
    m2.metric("Edge Gate", "SWARM" if escalated else "OFFLINE", f"peak {scout_report['peak_score']:.2f}")
    m3.metric("Final Verdict", final_pred_label, final_prob_str)
    m4.metric("Active Loops", f"{loops_display}", "OpenCV ₹0.00")
    m5.metric("Total Spend", f"₹{total_spend:.4f}", f"Edge {scout_report['runtime_s']}s")

if show_gt_check and selected_clip_id in gt_data:
    gt = gt_data[selected_clip_id]
    st.markdown("---")
    gt_str = "COLLISION / NEAR-MISS (POS)" if gt["label"] == 1 else "NORMAL DRIVING (NEG)"
    st.info(
        f"**Locked Ground-Truth Verification (`{selected_clip_id}`):** `{gt_str}` · "
        f"GT Alert: `{gt.get('time_of_alert')}` · GT Event: `{gt.get('time_of_event')}` · "
        f"Condition: `{gt.get('light_conditions', gt.get('light', ''))} / {gt.get('scene', '')}`"
    )

if swarm_result and swarm_result.get("cost_log"):
    with st.expander("Exact Live Token & INR Cost Ledger"):
        st.dataframe(pd.DataFrame(swarm_result["cost_log"]), use_container_width=True, hide_index=True)
