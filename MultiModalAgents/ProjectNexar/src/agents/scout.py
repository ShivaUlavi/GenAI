# src/agents/scout.py
"""
Ticket 2: Local Edge Scout (Fast Path) for Project Nexar.
Combines YOLO11n + ByteTrack with ego-motion-compensated residual optical flow
and ego-jerk detection to triage 40s dashcam clips locally on 4GB VRAM / 8GB RAM.

Strict Zero-Leakage Rule:
  This module reads ONLY data/manifest/nexar_50_inference.json and raw .mp4 clips.
  It NEVER imports or reads eval/ground_truth/.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Support both `python -m src.agents.scout` and `python src/agents/scout.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.vision_tools import Detection, build_som_contact_sheet


# COCO road-participant class IDs only (ignores benches, clocks, signs, etc.)
ROAD_CLASS_IDS = [0, 1, 2, 3, 5, 7]
ROAD_CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class ScoutReport:
    """Compact, JSON-serializable handoff payload for Ticket 3 LangGraph TriageState."""
    clip_id: str
    video_path: str
    decision: str  # "ESCALATE_TO_SWARM" | "EARLY_EXIT_NORMAL"
    peak_score: float
    escalate_threshold: float
    peak_timestamp_s: float
    peak_frame_idx: int
    fps: float
    duration_s: float
    runtime_s: float
    signal_summary: Dict[str, float] = field(default_factory=dict)
    suspect_timestamps_s: List[float] = field(default_factory=list)
    suspect_frame_indices: List[int] = field(default_factory=list)
    contact_sheet_path: Optional[str] = None
    som_registry: Dict[int, List[dict]] = field(default_factory=dict)
    top_suspect_tracks: List[Dict[str, Any]] = field(default_factory=list)
    telemetry_plot_path: Optional[str] = None


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _robust_z(series: np.ndarray, floor: float, clip_max: float = 12.0) -> np.ndarray:
    """Median/MAD z-score with a physical noise floor so calm clips don't over-trigger."""
    if len(series) < 4:
        return np.zeros_like(series, dtype=np.float32)
    med = float(np.median(series))
    mad = float(np.median(np.abs(series - med)))
    scale = max(1.4826 * mad, floor)
    z = (series - med) / scale
    return np.clip(z, 0.0, clip_max).astype(np.float32)


def _smooth_3(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 3:
        return arr.copy()
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    return np.convolve(arr, kernel, mode="same").astype(np.float32)


class EdgeScout:
    """
    Local Fast-Path anomaly detector combining:
      1) YOLO11n + ByteTrack kinematics (looming / inverse-TTC + cut-in + corridor invasion)
      2) RANSAC ego-motion-compensated dense residual optical flow
      3) Ego-camera motion jerk (hard braking / swerve / collision impact)
    """

    def __init__(
        self,
        model_weights: str = "yolo11n.pt",
        sample_fps: float = 5.0,
        escalate_threshold: float = 2.8,
        imgsz: int = 640,
        conf: float = 0.25,
        flow_size: Tuple[int, int] = (320, 180),
        workspace_dir: Path = Path("data/workspace_cache"),
    ):
        self.model_weights = model_weights
        self.sample_fps = sample_fps
        self.escalate_threshold = escalate_threshold
        self.imgsz = imgsz
        self.conf = conf
        self.flow_w, self.flow_h = flow_size
        self.workspace_dir = Path(workspace_dir)

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        # Use FP16 only on Tensor-Core GPUs (compute capability >= 7.0); keep FP32 on GTX 1050 Ti
        self.use_half = False
        if self.device.startswith("cuda"):
            major, _ = torch.cuda.get_device_capability(0)
            self.use_half = major >= 7

        self.model = YOLO(self.model_weights)

        # Precompute pixel coordinate grids & road ROI mask (excludes top watermark + bottom hood)
        self._grid_x, self._grid_y = np.meshgrid(
            np.arange(self.flow_w, dtype=np.float32),
            np.arange(self.flow_h, dtype=np.float32),
        )
        self._roi_y0 = int(0.12 * self.flow_h)
        self._roi_y1 = int(0.82 * self.flow_h)
        self._roi_mask = np.zeros((self.flow_h, self.flow_w), dtype=np.uint8)
        self._roi_mask[self._roi_y0 : self._roi_y1, :] = 255

    def _reset_tracker(self) -> None:
        """Clears ByteTrack internal IDs between clips so tracks never bleed across videos."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                tracker.reset()

    def _enhance_if_dark(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Applies CLAHE on luminance channel only when road ROI brightness is dark."""
        roi = frame[int(0.15 * frame.shape[0]) : int(0.82 * frame.shape[0]), :]
        if float(np.mean(roi)) >= 65.0:
            return frame, False
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True

    def _compute_ego_compensated_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        dets_orig: Sequence[Detection],
        orig_size: Tuple[int, int],
        dt: float,
        prev_ego_vec: Optional[np.ndarray],
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Estimates global camera ego-motion via sparse LK + RANSAC affine (with inlier guard),
        analytically subtracts ego flow from dense Farneback flow, and returns:
          (residual_flow_score, ego_jerk_score, current_ego_vec_or_None)
        """
        # 1. Sparse LK + RANSAC affine for global camera ego-motion
        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=120,
            qualityLevel=0.01,
            minDistance=12,
            mask=self._roi_mask,
        )
        M = None
        valid_ego = False
        if pts is not None and len(pts) >= 8:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, pts, None, winSize=(15, 15), maxLevel=2
            )
            if next_pts is not None and status is not None:
                valid = status.reshape(-1) == 1
                good_prev = pts[valid]
                good_new = next_pts[valid]
                if len(good_prev) >= 6:
                    M_cand, inliers = cv2.estimateAffinePartial2D(
                        good_prev,
                        good_new,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=3.0,
                    )
                    if M_cand is not None and inliers is not None and int(inliers.sum()) >= 10:
                        M = M_cand
                        valid_ego = True

        if M is None:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        scale = float(np.hypot(M[0, 0], M[1, 0]))
        rot = float(np.arctan2(M[1, 0], M[0, 0]))
        tx = float(M[0, 2])
        ty = float(M[1, 2])

        inv_dt = 1.0 / max(0.05, dt)
        ego_vec = np.array(
            [tx * inv_dt, ty * inv_dt, (scale - 1.0) * 100.0 * inv_dt, rot * 100.0 * inv_dt],
            dtype=np.float32,
        )
        ego_jerk = (
            float(np.linalg.norm(ego_vec - prev_ego_vec))
            if (valid_ego and prev_ego_vec is not None)
            else 0.0
        )

        # 2. Dense Farneback flow minus analytically predicted ego-motion field
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        pred_dx = (M[0, 0] - 1.0) * self._grid_x + M[0, 1] * self._grid_y + M[0, 2]
        pred_dy = M[1, 0] * self._grid_x + (M[1, 1] - 1.0) * self._grid_y + M[1, 2]

        res_mag = np.hypot(flow[:, :, 0] - pred_dx, flow[:, :, 1] - pred_dy)
        roi_res = res_mag[self._roi_y0 : self._roi_y1, :]
        global_p97 = float(np.percentile(roi_res, 97))

        # Emphasize residual motion inside tracked road-participant bounding boxes
        orig_w, orig_h = orig_size
        sx = self.flow_w / max(1, orig_w)
        sy = self.flow_h / max(1, orig_h)
        max_actor_res = 0.0
        for det in dets_orig:
            x1 = max(0, min(self.flow_w - 1, int(det.bbox[0] * sx)))
            y1 = max(self._roi_y0, min(self._roi_y1 - 1, int(det.bbox[1] * sy)))
            x2 = max(x1 + 1, min(self.flow_w, int(det.bbox[2] * sx)))
            y2 = max(y1 + 1, min(self._roi_y1, int(det.bbox[3] * sy)))
            patch = res_mag[y1:y2, x1:x2]
            if patch.size >= 16:
                val = float(np.percentile(patch, 85))
                if val > max_actor_res:
                    max_actor_res = val

        residual_score = 0.55 * max_actor_res + 0.45 * global_p97 if max_actor_res > 0 else global_p97
        return residual_score, ego_jerk, (ego_vec if valid_ego else None)

    def _compute_track_kinematics(
        self,
        dets: Sequence[Detection],
        frame_idx: int,
        fps: float,
        stride: int,
        orig_size: Tuple[int, int],
        track_history: Dict[int, Dict[str, float]],
    ) -> Tuple[float, Dict[int, float]]:
        """
        Computes per-actor corridor occupancy (broadside/cut-in obstructions),
        looming (inverse-TTC proxy), lateral intrusion, and pairwise box convergence.
        """
        orig_w, orig_h = orig_size
        diag_norm = float(np.sqrt(max(1.0, orig_w * orig_h)))
        max_gap = max(2, int(2.5 * stride))

        per_track_risk: Dict[int, float] = {}
        frame_max_risk = 0.0

        for det in dets:
            x1, y1, x2, y2 = det.bbox
            cx = ((x1 + x2) * 0.5) / max(1, orig_w)
            cy = ((y1 + y2) * 0.5) / max(1, orig_h)
            s = float(np.sqrt(max(1.0, (x2 - x1) * (y2 - y1)))) / diag_norm

            # Horizontal overlap with the central ego lane [25%, 75%]
            overlap_x = max(
                0.0,
                min(x2 / max(1, orig_w), 0.75) - max(x1 / max(1, orig_w), 0.25),
            )
            in_corridor = (overlap_x >= 0.12) and (cy >= 0.25)
            corridor_w = 1.0 if in_corridor else 0.30
            prox_w = min(1.8, max(0.15, s / 0.12))
            vru_boost = 1.35 if det.label in ("person", "bicycle", "motorcycle") else 1.0

            # Large actor physically intruding into the immediate ego path (broadside / cut-in)
            #corridor_invasion = (
            #    max(0.0, (s - 0.20) * (overlap_x / 0.25) * 8.0) if in_corridor else 0.0
            #)
            corridor_invasion = (
                max(0.0, (s - 0.20) * (overlap_x / 0.25) * 8.0)
                if (in_corridor and det.conf >= 0.30)
                else 0.0
            )
            risk = corridor_invasion * vru_boost
            if risk > frame_max_risk:
                frame_max_risk = risk

            tid = det.track_id
            if tid is None:
                continue

            prev = track_history.get(tid)
            hits = int(prev["hits"]) + 1 if prev is not None else 1
            if prev is not None and 0 < (frame_idx - int(prev["frame_idx"])) <= max_gap:
                dt_track = (frame_idx - prev["frame_idx"]) / max(1.0, fps)

                # 1. Looming / closing rate (fractional scale expansion per second)
                scale_rate = max(0.0, (s - prev["s"]) / max(0.04, prev["s"]) / dt_track)
                scale_rate = min(scale_rate, 5.0)

                # 2. Lateral intrusion toward ego centerline (cx = 0.5)
                dist_prev = abs(prev["cx"] - 0.5)
                dist_curr = abs(cx - 0.5)
                intrusion_rate = max(0.0, (dist_prev - dist_curr) / dt_track)
                intrusion_rate = min(intrusion_rate, 2.5)

                # Require >=2 observations before full derivative weight to ignore 1-frame glare
                stab_w = 1.0 if hits >= 2 else 0.4
                risk += stab_w * corridor_w * prox_w * vru_boost * (
                    scale_rate + 1.6 * intrusion_rate
                )

            track_history[tid] = {
                "cx": cx,
                "cy": cy,
                "s": s,
                "frame_idx": float(frame_idx),
                "hits": float(hits),
            }
            per_track_risk[tid] = risk
            if risk > frame_max_risk:
                frame_max_risk = risk

        # 3. Pairwise overlap convergence between nearby road actors (non-ego crashes)
        tracked = [d for d in dets if d.track_id is not None]
        for i in range(len(tracked)):
            for j in range(i + 1, len(tracked)):
                iou = _box_iou(tracked[i].bbox, tracked[j].bbox)
                if iou >= 0.22:
                    pair_bonus = min(1.5, iou * 2.5)
                    for d in (tracked[i], tracked[j]):
                        tid = d.track_id
                        assert tid is not None
                        per_track_risk[tid] = per_track_risk.get(tid, 0.0) + pair_bonus
                        frame_max_risk = max(frame_max_risk, per_track_risk[tid])

        return frame_max_risk, per_track_risk

    def _select_suspect_keyframes(
        self,
        peak_sample_pos: int,
        sampled_indices: List[int],
        sampled_times: List[float],
    ) -> List[int]:
        """
        Selects 6 sequential sampled frame indices anchored around `peak_timestamp_s`:
        offsets [-3.0s, -2.0s, -1.2s, -0.5s, 0.0s, +0.8s] to capture precursor onset + event.
        """
        t_peak = sampled_times[peak_sample_pos]
        t_min, t_max = sampled_times[0], sampled_times[-1]
        offsets = [-3.0, -2.0, -1.2, -0.5, 0.0, 0.8]

        chosen_positions: List[int] = []
        used = set()
        times_arr = np.array(sampled_times, dtype=np.float32)

        for off in offsets:
            target_t = float(np.clip(t_peak + off, t_min, t_max))
            pos = int(np.argmin(np.abs(times_arr - target_t)))
            while pos in used and pos + 1 < len(sampled_indices):
                pos += 1
            while pos in used and pos - 1 >= 0:
                pos -= 1
            used.add(pos)
            chosen_positions.append(pos)

        chosen_positions = sorted(set(chosen_positions))
        return [sampled_indices[p] for p in chosen_positions[:6]]

    def _assign_consistent_som_ids(
        self,
        keyframe_indices: Sequence[int],
        dets_by_frame: Dict[int, List[Detection]],
        track_peak_risk: Dict[int, float],
        max_actors: int = 8,
    ) -> Tuple[Dict[int, List[Detection]], List[Dict[str, Any]]]:
        """
        Assigns track-consistent SoM IDs [1..max_actors] across all 6 contact-sheet tiles,
        ranking the highest-risk tracked road participants first so [1] stays locked on the hazard.
        Falls back to top-3 raw detections on dark frames if ByteTrack dropped tracks.
        """
        track_stats: Dict[int, Dict[str, Any]] = {}
        for fi in keyframe_indices:
            for d in dets_by_frame.get(fi, []):
                if d.track_id is None:
                    continue
                area = max(0, d.bbox[2] - d.bbox[0]) * max(0, d.bbox[3] - d.bbox[1])
                entry = track_stats.setdefault(
                    d.track_id,
                    {
                        "track_id": d.track_id,
                        "label": d.label,
                        "peak_risk": round(track_peak_risk.get(d.track_id, 0.0), 3),
                        "max_area": area,
                        "appearances": 0,
                    },
                )
                entry["max_area"] = max(entry["max_area"], area)
                entry["appearances"] += 1

        ranked_tracks = sorted(
            track_stats.values(),
            key=lambda r: (r["peak_risk"], r["max_area"]),
            reverse=True,
        )[:max_actors]

        tid_to_som = {item["track_id"]: idx + 1 for idx, item in enumerate(ranked_tracks)}
        top_suspects = [
            {
                "som_id": tid_to_som[item["track_id"]],
                "track_id": item["track_id"],
                "label": item["label"],
                "peak_risk": item["peak_risk"],
                "appearances": item["appearances"],
            }
            for item in ranked_tracks
        ]

        next_fallback_id = len(tid_to_som) + 1
        sheet_dets: Dict[int, List[Detection]] = {}
        for fi in keyframe_indices:
            kept: List[Detection] = []
            for d in dets_by_frame.get(fi, []):
                if d.track_id in tid_to_som:
                    kept.append(
                        Detection(
                            som_id=tid_to_som[d.track_id],
                            label=d.label,
                            bbox=d.bbox,
                            conf=d.conf,
                            track_id=d.track_id,
                        )
                    )
            # Night-frame fallback: keep top-3 raw detections if ByteTrack dropped tracks
            if not kept:
                raw_sorted = sorted(
                    dets_by_frame.get(fi, []), key=lambda x: x.conf, reverse=True
                )[:3]
                for idx_r, d in enumerate(raw_sorted):
                    kept.append(
                        Detection(
                            som_id=next_fallback_id + idx_r,
                            label=d.label,
                            bbox=d.bbox,
                            conf=d.conf,
                            track_id=None,
                        )
                    )
            sheet_dets[fi] = kept

        return sheet_dets, top_suspects

    def _save_telemetry_plot(
        self,
        clip_id: str,
        times: np.ndarray,
        z_loom: np.ndarray,
        z_res: np.ndarray,
        z_jerk: np.ndarray,
        fused: np.ndarray,
        peak_t: float,
        decision: str,
    ) -> Optional[str]:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        plot_dir = self.workspace_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        out_path = plot_dir / f"{clip_id}_signals.png"

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
        ax1.plot(times, z_loom, label="Looming / Corridor (z)", color="#e63946", alpha=0.85)
        ax1.plot(times, z_res, label="Ego-Comp Residual Flow (z)", color="#457b9d", alpha=0.85)
        ax1.plot(times, z_jerk, label="Ego Jerk (z)", color="#f4a261", alpha=0.85)
        ax1.set_ylabel("Component z-score")
        ax1.set_title(
            f"Edge Scout Telemetry: {clip_id} | {decision} "
            f"(peak={float(np.max(fused)):.2f} @ {peak_t:.2f}s)"
        )
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2.plot(times, fused, label="Fused Anomaly Score", color="#1d3557", linewidth=2.0)
        ax2.axhline(
            self.escalate_threshold,
            color="#d62828",
            linestyle="--",
            label=f"Escalate Thr ({self.escalate_threshold})",
        )
        ax2.axvline(peak_t, color="#2a9d8f", linestyle=":", linewidth=1.8, label=f"Peak @ {peak_t:.2f}s")
        ax2.set_xlabel("Time (seconds)")
        ax2.set_ylabel("Fused Score")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_path, dpi=130)
        plt.close(fig)
        return str(out_path)

    def analyze_clip(
        self,
        clip_id: str,
        video_path: str | Path,
        save_plot: bool = False,
        force_sheet: bool = False,
    ) -> ScoutReport:
        """Runs the local Fast Path over a single Nexar .mp4 clip."""
        t0 = time.perf_counter()
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise IOError(f"OpenCV could not open video: {vpath}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        stride = max(1, int(round(fps / self.sample_fps)))
        dt = stride / max(1.0, fps)

        self._reset_tracker()

        sampled_indices: List[int] = []
        sampled_times: List[float] = []
        looming_series: List[float] = []
        residual_series: List[float] = []
        jerk_series: List[float] = []

        dets_by_frame: Dict[int, List[Detection]] = {}
        track_history: Dict[int, Dict[str, float]] = {}
        track_peak_risk: Dict[int, float] = {}

        prev_gray: Optional[np.ndarray] = None
        prev_ego_vec: Optional[np.ndarray] = None
        frame_idx = 0

        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break

                if frame_idx % stride == 0:
                    ok_ret, frame = cap.retrieve()
                    if not ok_ret or frame is None:
                        break

                    # 1. Local YOLO11n + ByteTrack on road classes (with low-light CLAHE)
                    det_frame, is_dark = self._enhance_if_dark(frame)
                    results = self.model.track(
                        det_frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        classes=ROAD_CLASS_IDS,
                        imgsz=self.imgsz,
                        conf=0.15 if is_dark else self.conf,
                        device=self.device,
                        quantize=16 if self.use_half else None,
                        verbose=False,
                    )

                    frame_dets: List[Detection] = []
                    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                        boxes = results[0].boxes
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy().astype(int)
                        tids = (
                            boxes.id.cpu().numpy().astype(int)
                            if boxes.id is not None
                            else [None] * len(xyxy)
                        )
                        for idx_d, (bb, cf, cl, tid) in enumerate(zip(xyxy, confs, clss, tids), start=1):
                            x1, y1, x2, y2 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
                            bw_frac = (x2 - x1) / max(1, orig_w)
                            cy_frac = ((y1 + y2) * 0.5) / max(1, orig_h)
                            # Drop static ego-hood reflections detected at night
                            if cy_frac > 0.84 or (bw_frac > 0.70 and y2 > 0.92 * orig_h):
                                continue
                            frame_dets.append(
                                Detection(
                                    som_id=idx_d,
                                    label=ROAD_CLASS_NAMES.get(int(cl), "vehicle"),
                                    bbox=(x1, y1, x2, y2),
                                    conf=float(cf),
                                    track_id=int(tid) if tid is not None else None,
                                )
                            )

                    dets_by_frame[frame_idx] = frame_dets

                    # 2. Track kinematics (corridor invasion + looming + cut-in + convergence)
                    loom_score, per_track_risk = self._compute_track_kinematics(
                        frame_dets, frame_idx, fps, stride, (orig_w, orig_h), track_history
                    )
                    for tid, rval in per_track_risk.items():
                        if rval > track_peak_risk.get(tid, 0.0):
                            track_peak_risk[tid] = rval

                    # 3. Ego-motion-compensated residual optical flow + ego jerk
                    gray_small = cv2.cvtColor(
                        cv2.resize(frame, (self.flow_w, self.flow_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY,
                    )
                    if prev_gray is not None:
                        res_score, jerk_score, prev_ego_vec = self._compute_ego_compensated_flow(
                            prev_gray, gray_small, frame_dets, (orig_w, orig_h), dt, prev_ego_vec
                        )
                    else:
                        res_score, jerk_score = 0.0, 0.0
                    prev_gray = gray_small

                    sampled_indices.append(frame_idx)
                    sampled_times.append(frame_idx / max(1.0, fps))
                    looming_series.append(loom_score)
                    residual_series.append(res_score)
                    jerk_series.append(jerk_score)

                frame_idx += 1
        finally:
            cap.release()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

        if len(sampled_indices) < 4:
            raise ValueError(f"Video {vpath} yielded too few sampled frames ({len(sampled_indices)}).")

        times_arr = np.array(sampled_times, dtype=np.float32)
        loom_arr = np.array(looming_series, dtype=np.float32)
        res_arr = np.array(residual_series, dtype=np.float32)
        jerk_arr = np.array(jerk_series, dtype=np.float32)

        # Robust per-clip normalization with physical floors
        z_loom = _smooth_3(_robust_z(loom_arr, floor=0.30))
        z_res = _smooth_3(_robust_z(res_arr, floor=1.60))
        z_jerk = _smooth_3(_robust_z(jerk_arr, floor=14.0))

        # Actor-grounded dominant cue (prevents empty-road night turns from escalating on raw flow)
        linear_fused = 0.45 * z_loom + 0.35 * z_res + 0.20 * z_jerk
        dominant_actor = 0.70 * z_loom
        fused = np.maximum(linear_fused, dominant_actor)

        # Suppress first 2 warm-up samples where tracker & flow initialize
        fused[:2] = 0.0

        peak_pos = int(np.argmax(fused))
        peak_score = float(fused[peak_pos])
        peak_frame_idx = sampled_indices[peak_pos]
        peak_timestamp_s = round(float(sampled_times[peak_pos]), 2)

        decision = (
            "ESCALATE_TO_SWARM" if peak_score >= self.escalate_threshold else "EARLY_EXIT_NORMAL"
        )

        # Build 2x3 track-consistent SoM contact sheet if escalated (or forced for inspection)
        contact_sheet_path: Optional[str] = None
        som_registry: Dict[int, List[dict]] = {}
        suspect_indices: List[int] = []
        suspect_timestamps: List[float] = []
        top_suspects: List[Dict[str, Any]] = []

        if decision == "ESCALATE_TO_SWARM" or force_sheet:
            suspect_indices = self._select_suspect_keyframes(
                peak_pos, sampled_indices, sampled_times
            )
            suspect_timestamps = [round(fi / max(1.0, fps), 2) for fi in suspect_indices]
            sheet_dets, top_suspects = self._assign_consistent_som_ids(
                suspect_indices, dets_by_frame, track_peak_risk
            )
            sheet_out = self.workspace_dir / "sheets" / f"{clip_id}_sheet.jpg"
            contact_sheet_path, som_registry = build_som_contact_sheet(
                video_path=vpath,
                frame_indices=suspect_indices,
                detections_by_frame=sheet_dets,
                output_path=sheet_out,
            )

        plot_path = None
        if save_plot:
            plot_path = self._save_telemetry_plot(
                clip_id, times_arr, z_loom, z_res, z_jerk, fused, peak_timestamp_s, decision
            )

        runtime_s = round(time.perf_counter() - t0, 2)
        duration_s = round(num_frames / max(1.0, fps), 2)

        return ScoutReport(
            clip_id=clip_id,
            video_path=str(vpath),
            decision=decision,
            peak_score=round(peak_score, 3),
            escalate_threshold=self.escalate_threshold,
            peak_timestamp_s=peak_timestamp_s,
            peak_frame_idx=peak_frame_idx,
            fps=round(fps, 3),
            duration_s=duration_s,
            runtime_s=runtime_s,
            signal_summary={
                "max_z_looming": round(float(np.max(z_loom)), 3),
                "max_z_residual_flow": round(float(np.max(z_res)), 3),
                "max_z_ego_jerk": round(float(np.max(z_jerk)), 3),
                "peak_z_looming_at_peak": round(float(z_loom[peak_pos]), 3),
                "peak_z_residual_at_peak": round(float(z_res[peak_pos]), 3),
                "peak_z_jerk_at_peak": round(float(z_jerk[peak_pos]), 3),
            },
            suspect_timestamps_s=suspect_timestamps,
            suspect_frame_indices=suspect_indices,
            contact_sheet_path=contact_sheet_path,
            som_registry=som_registry,
            top_suspect_tracks=top_suspects,
            telemetry_plot_path=plot_path,
        )


def main():
    parser = argparse.ArgumentParser(description="Run Ticket 2 Local Edge Scout over downloaded Nexar clips.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/manifest/nexar_50_inference.json")
    )
    parser.add_argument("--threshold", type=float, default=2.8)
    parser.add_argument("--sample_fps", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0, help="Max downloaded clips to process (0 = all downloaded)")
    parser.add_argument("--save-plots", action="store_true", help="Save per-clip signal telemetry PNGs")
    parser.add_argument(
        "--out", type=Path, default=Path("data/workspace_cache/scout_smoke_summary.json")
    )
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest: Dict[str, dict] = json.load(f)

    ready_clips = [
        (cid, meta)
        for cid, meta in manifest.items()
        if Path(meta["video_path"]).exists()
    ]
    if args.limit > 0:
        ready_clips = ready_clips[: args.limit]

    if not ready_clips:
        print("No downloaded clips found in manifest. Run nexar_sampler.py first.")
        return

    scout = EdgeScout(sample_fps=args.sample_fps, escalate_threshold=args.threshold)
    print(f"Edge Scout initialized on device={scout.device} (fp16={scout.use_half}) | clips={len(ready_clips)}\n")

    reports: Dict[str, dict] = {}
    escalated = 0
    for idx, (cid, meta) in enumerate(ready_clips, start=1):
        rep = scout.analyze_clip(cid, meta["video_path"], save_plot=args.save_plots)
        reports[cid] = asdict(rep)
        if rep.decision == "ESCALATE_TO_SWARM":
            escalated += 1
        print(
            f"  [{idx:02d}/{len(ready_clips):02d}] {cid} | {rep.decision:<17} | "
            f"peak={rep.peak_score:5.2f} @ t={rep.peak_timestamp_s:5.2f}s | "
            f"loom={rep.signal_summary['peak_z_looming_at_peak']:4.2f}, "
            f"res={rep.signal_summary['peak_z_residual_at_peak']:4.2f}, "
            f"jerk={rep.signal_summary['peak_z_jerk_at_peak']:4.2f} | "
            f"{rep.runtime_s:.2f}s"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    print(
        f"\nDone. Escalated: {escalated}/{len(ready_clips)} "
        f"(Offline Early-Exit: {len(ready_clips) - escalated}/{len(ready_clips)})"
    )
    print(f"Saved scout reports -> {args.out}")


if __name__ == "__main__":
    main()