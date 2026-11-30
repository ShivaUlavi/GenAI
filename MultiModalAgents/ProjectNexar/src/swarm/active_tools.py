# src/swarm/active_tools.py
"""
Ticket 3: Deterministic OpenCV active-vision tools invoked by the Adversarial Critic.
Operates lazily on local .mp4 clips without buffering full videos in RAM.
"""

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.tools.vision_tools import build_som_contact_sheet


def encode_image_base64(image_path: str | Path) -> str:
    """Reads a local JPEG/PNG and returns a base64 data-URI string for ChatOpenAI vision messages."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found for base64 encoding: {path}")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("utf-8")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _read_single_frame(video_path: str | Path, frame_idx: int) -> np.ndarray:
    """Lazy-seeks a single frame from an .mp4 file and releases immediately."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        clamped = max(0, min(frame_idx, max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {clamped} from {video_path}")
        return frame
    finally:
        cap.release()


def _mild_night_boost(img: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Boosts luminance contrast on dark crops so VLMs can inspect taillights & lane lines."""
    if float(np.mean(img)) >= 65.0:
        return img, False
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR), True


def crop_and_zoom_actor(
    video_path: str | Path,
    clip_id: str,
    frame_idx: int,
    som_ids: Sequence[int],
    som_registry: Dict[Any, List[dict]],
    fps: float,
    output_dir: Path = Path("data/workspace_cache/active_crops"),
    pad_frac: float = 0.35,
    min_output_width: int = 640,
) -> Dict[str, Any]:
    """
    Lazy-seeks `frame_idx`, takes the union bounding box of requested `som_ids` (with spatial
    context padding), upscales cleanly, and saves a high-detail inspection crop.
    Falls back to the central road corridor if requested SoM IDs aren't present on that frame.
    """
    frame = _read_single_frame(video_path, frame_idx)
    h, w = frame.shape[:2]

    # Normalize JSON string keys vs int keys
    frame_entries = (
        som_registry.get(str(frame_idx))
        or som_registry.get(frame_idx)
        or []
    )
    requested = set(int(x) for x in som_ids)
    matched = [d for d in frame_entries if int(d.get("som_id", -1)) in requested]

    if matched:
        xs1 = [d["bbox"][0] for d in matched]
        ys1 = [d["bbox"][1] for d in matched]
        xs2 = [d["bbox"][2] for d in matched]
        ys2 = [d["bbox"][3] for d in matched]
        ux1, uy1, ux2, uy2 = min(xs1), min(ys1), max(xs2), max(ys2)
        bw, bh = max(20, ux2 - ux1), max(20, uy2 - uy1)
        px, py = int(bw * pad_frac), int(bh * pad_frac)
        cx1, cy1 = max(0, ux1 - px), max(0, uy1 - py)
        cx2, cy2 = min(w, ux2 + px), min(h, uy2 + py)
        mode = f"union_som_{sorted(requested)}"
    else:
        # Fallback: zoom into central driving corridor (middle 60% width, road vertical band)
        cx1, cy1 = int(0.20 * w), int(0.18 * h)
        cx2, cy2 = int(0.80 * w), int(0.80 * h)
        mode = "fallback_central_corridor"

    crop = frame[cy1:cy2, cx1:cx2].copy()
    crop, boosted = _mild_night_boost(crop)

    # Re-draw crisp SoM outlines inside the crop coordinate frame
    for d in matched:
        bx1, by1, bx2, by2 = d["bbox"]
        rx1, ry1 = max(0, bx1 - cx1), max(0, by1 - cy1)
        rx2, ry2 = min(crop.shape[1] - 1, bx2 - cx1), min(crop.shape[0] - 1, by2 - cy1)
        cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
        cv2.putText(
            crop,
            f"[{d['som_id']}] {d.get('label', '')}",
            (rx1 + 4, max(18, ry1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Upscale small crops so fine details (brake lights, lane lines, contact gap) are readable
    ch, cw = crop.shape[:2]
    if cw < min_output_width:
        scale = min_output_width / max(1, cw)
        crop = cv2.resize(
            crop,
            (int(round(cw * scale)), int(round(ch * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

    t_sec = round(frame_idx / max(1.0, fps), 2)
    header = f"ZOOM F:{frame_idx:04d} | t={t_sec:.2f}s | {mode}" + (" | CLAHE" if boosted else "")
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 28), (15, 15, 15), -1)
    cv2.putText(
        crop,
        header,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    id_tag = "_".join(str(x) for x in sorted(requested)) or "corridor"
    out_path = output_dir / f"{clip_id}_f{frame_idx}_som{id_tag}.jpg"
    cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return {
        "tool_name": "crop_and_zoom_actor",
        "image_path": str(out_path),
        "frame_idx": frame_idx,
        "timestamp_s": t_sec,
        "matched_som_ids": [int(d["som_id"]) for d in matched],
        "mode": mode,
        "night_boosted": boosted,
    }


def expand_temporal_window(
    video_path: str | Path,
    clip_id: str,
    anchor_t: float,
    shift_s: float,
    window_span_s: float,
    fps: float,
    duration_s: float,
    loop_idx: int = 1,
    output_dir: Path = Path("data/workspace_cache/active_sheets"),
) -> Dict[str, Any]:
    """
    Samples 6 evenly spaced frames across a shifted temporal window to verify earlier
    hazard onset (time_of_alert) or post-event aftermath (did a real crash happen?).
    """
    center_t = anchor_t + shift_s
    half = window_span_s * 0.5
    t_start = max(0.0, center_t - half)
    t_end = min(max(0.5, duration_s - 0.1), center_t + half)

    # Keep a meaningful span even near video start/end boundaries
    if (t_end - t_start) < 1.5:
        t_start = max(0.0, t_end - min(window_span_s, duration_s))

    times = np.linspace(t_start, t_end, num=6)
    frame_indices = sorted(set(int(round(t * max(1.0, fps))) for t in times))
    while len(frame_indices) < 6:
        frame_indices.append(frame_indices[-1] + max(1, int(round(fps * 0.2))))
    frame_indices = frame_indices[:6]

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{clip_id}_loop{loop_idx}_t{t_start:.1f}_{t_end:.1f}.jpg"

    # Build a clean 2x3 temporal contact sheet (empty detections -> pure visual scrubbing)
    empty_dets = {fi: [] for fi in frame_indices}
    sheet_path, _ = build_som_contact_sheet(
        video_path=Path(video_path),
        frame_indices=frame_indices,
        detections_by_frame=empty_dets,
        output_path=out_path,
    )

    sampled_ts = [round(fi / max(1.0, fps), 2) for fi in frame_indices]
    return {
        "tool_name": "expand_temporal_window",
        "image_path": str(sheet_path),
        "window_start_s": round(float(t_start), 2),
        "window_end_s": round(float(t_end), 2),
        "sampled_frame_indices": frame_indices,
        "sampled_timestamps_s": sampled_ts,
    }