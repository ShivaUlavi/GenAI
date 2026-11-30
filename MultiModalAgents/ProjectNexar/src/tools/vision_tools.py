# src/tools/vision_tools.py
"""
Memory-safe .mp4 vision utilities for Project Nexar:
  - Lazy OpenCV VideoCapture seeking (zero RAM bloat on 8GB systems)
  - Area-sorted Set-of-Mark (SoM) bounding-box overlays
  - 2x3 timestamped contact-sheet generator (draws SoM badges AFTER tile resize)
  - Padded single/union OpenCV crop-and-zoom tool for the Adversarial Critic
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# Distinct BGR palette for high visibility over day/night dashcam roads
SOM_PALETTE: List[Tuple[int, int, int]] = [
    (0, 255, 255),   # Yellow
    (0, 165, 255),   # Orange
    (50, 255, 50),   # Lime
    (255, 255, 0),   # Cyan
    (255, 0, 255),   # Magenta
    (0, 100, 255),   # Red-Orange
    (255, 180, 50),  # Sky Blue
]


@dataclass
class Detection:
    """Normalized detection payload passed across LangGraph TriageState."""
    som_id: int
    label: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original video pixels
    conf: float
    track_id: Optional[int] = None


def get_video_info(video_path: str | Path) -> Dict[str, float]:
    """Reads fps, frame count, duration, and resolution without decoding frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"OpenCV failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "fps": fps,
        "num_frames": num_frames,
        "duration_s": num_frames / max(1.0, fps),
        "width": width,
        "height": height,
    }


def read_frame_at_index(
    video_path: str | Path,
    frame_idx: int,
    cap: Optional[cv2.VideoCapture] = None,
) -> np.ndarray:
    """Lazily seeks to a single frame index in an .mp4 without buffering the video."""
    owns_cap = cap is None
    if owns_cap:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"OpenCV failed to open video: {video_path}")

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        clamped = max(0, min(frame_idx, max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise IOError(f"Failed to read frame {clamped} from {video_path}")
        return frame
    finally:
        if owns_cap:
            cap.release()


def timestamps_to_frame_indices(
    timestamps_s: Sequence[float], fps: float, num_frames: int
) -> List[int]:
    """Converts floating-point timestamps (seconds) into valid clamped frame indices."""
    return [
        max(0, min(num_frames - 1, int(round(t * fps))))
        for t in timestamps_s
    ]


def scale_detections(
    detections: Sequence[Detection],
    orig_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> List[Detection]:
    """Projects detection boxes from (orig_w, orig_h) onto (target_w, target_h)."""
    orig_w, orig_h = orig_size
    target_w, target_h = target_size
    sx = target_w / max(1, orig_w)
    sy = target_h / max(1, orig_h)

    scaled: List[Detection] = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        scaled.append(
            Detection(
                som_id=d.som_id,
                label=d.label,
                bbox=(
                    max(0, min(target_w - 1, int(round(x1 * sx)))),
                    max(0, min(target_h - 1, int(round(y1 * sy)))),
                    max(0, min(target_w - 1, int(round(x2 * sx)))),
                    max(0, min(target_h - 1, int(round(y2 * sy)))),
                ),
                conf=d.conf,
                track_id=d.track_id,
            )
        )
    return scaled


def draw_som_boxes(
    image: np.ndarray,
    detections: Sequence[Detection],
    box_thickness: int = 2,
    font_scale: float = 0.65,
    text_thickness: int = 2,
) -> np.ndarray:
    """
    Draws area-sorted Set-of-Mark boxes: largest objects first, smallest objects last,
    so distant cyclists/pedestrians keep readable numbered badges.
    """
    canvas = image.copy()
    h, w = canvas.shape[:2]

    def _area(det: Detection) -> int:
        x1, y1, x2, y2 = det.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    for det in sorted(detections, key=_area, reverse=True):
        x1, y1, x2, y2 = det.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        color = SOM_PALETTE[(det.som_id - 1) % len(SOM_PALETTE)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

        tag = f"[{det.som_id}]"
        (tw, th), baseline = cv2.getTextSize(
            tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        badge_h = th + baseline + 6
        badge_w = tw + 8

        if y1 - badge_h >= 0:
            tag_y1, tag_y2 = y1 - badge_h, y1
        else:
            tag_y1, tag_y2 = y1, min(h - 1, y1 + badge_h)

        tag_x1 = min(x1, max(0, w - 1 - badge_w))
        tag_x2 = min(w - 1, tag_x1 + badge_w)

        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (tag_x1 + 4, tag_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            text_thickness,
            cv2.LINE_AA,
        )

    return canvas


def build_som_contact_sheet(
    video_path: str | Path,
    frame_indices: Sequence[int],
    detections_by_frame: Dict[int, List[Detection]],
    output_path: str | Path,
    grid: Tuple[int, int] = (2, 3),
    tile_size: Tuple[int, int] = (480, 270),
    tile_font_scale: float = 0.55,
) -> Tuple[str, Dict[int, List[dict]]]:
    """
    Opens the .mp4 once, seeks lazily to up to 6 frame indices, resizes each tile FIRST,
    then overlays crisp tile-resolution SoM badges and frame/timestamp banners.
    Stores original full-res coordinates in som_registry for crop_and_zoom().
    """
    rows, cols = grid
    max_tiles = rows * cols
    selected_indices = list(frame_indices)[:max_tiles]
    tile_w, tile_h = tile_size

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"OpenCV failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    som_registry: Dict[int, List[dict]] = {}

    try:
        for slot, f_idx in enumerate(selected_indices):
            img = read_frame_at_index(video_path, f_idx, cap=cap)
            orig_h, orig_w = img.shape[:2]
            dets = detections_by_frame.get(f_idx, [])

            resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            scaled_dets = scale_detections(dets, (orig_w, orig_h), (tile_w, tile_h))
            annotated_tile = draw_som_boxes(
                resized,
                scaled_dets,
                box_thickness=2,
                font_scale=tile_font_scale,
                text_thickness=2,
            )

            timestamp_s = f_idx / max(1.0, fps)
            banner_text = f"F:{f_idx:04d} | t={timestamp_s:05.2f}s"
            cv2.rectangle(annotated_tile, (0, 0), (215, 28), (15, 15, 15), -1)
            cv2.putText(
                annotated_tile,
                banner_text,
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            r, c = divmod(slot, cols)
            sheet[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = annotated_tile

            som_registry[f_idx] = [
                {
                    "som_id": d.som_id,
                    "label": d.label,
                    "bbox": list(d.bbox),
                    "conf": round(d.conf, 3),
                    "track_id": d.track_id,
                }
                for d in dets
            ]
    finally:
        cap.release()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return str(out), som_registry


def crop_and_zoom(
    video_path: str | Path,
    frame_idx: int,
    detections: Sequence[Detection],
    target_som_ids: Sequence[int],
    output_path: str | Path,
    padding: float = 0.35,
    min_output_dim: int = 384,
    draw_target_boxes: bool = True,
) -> str:
    """
    Active Vision Tool invoked by the Adversarial Critic.
    Lazily reads `frame_idx` from the .mp4, computes the union bounding box around
    `target_som_ids`, adds context padding, and upscales small distant road actors.
    """
    img = read_frame_at_index(video_path, frame_idx)
    h, w = img.shape[:2]

    targets = [d for d in detections if d.som_id in set(target_som_ids)]
    if not targets:
        raise ValueError(f"None of target_som_ids={target_som_ids} found in frame {frame_idx}.")

    ux1 = min(d.bbox[0] for d in targets)
    uy1 = min(d.bbox[1] for d in targets)
    ux2 = max(d.bbox[2] for d in targets)
    uy2 = max(d.bbox[3] for d in targets)

    bw = max(1, ux2 - ux1)
    bh = max(1, uy2 - uy1)

    cx1 = max(0, ux1 - int(bw * padding))
    cy1 = max(0, uy1 - int(bh * padding))
    cx2 = min(w, ux2 + int(bw * padding))
    cy2 = min(h, uy2 + int(bh * padding))

    source_img = draw_som_boxes(img, targets, box_thickness=2) if draw_target_boxes else img
    crop = source_img[cy1:cy2, cx1:cx2]

    ch, cw = crop.shape[:2]
    if min(ch, cw) < min_output_dim:
        scale = min_output_dim / max(1, min(ch, cw))
        crop = cv2.resize(
            crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(out)


if __name__ == "__main__":
    # Smoke test on the first downloaded Nexar .mp4 clip in data/raw_videos/
    videos = sorted(Path("data/raw_videos").glob("*.mp4"))
    if not videos:
        print("No .mp4 clips found in data/raw_videos/ yet. Run nexar_sampler.py first.")
    else:
        sample_vid = videos[0]
        info = get_video_info(sample_vid)
        print(f"Testing vision_tools.py on {sample_vid.name}: {info}")
        # Sample 6 evenly spaced frames across the middle 6 seconds
        mid_t = info["duration_s"] / 2.0
        ts = [max(0.0, mid_t - 2.5 + i * 1.0) for i in range(6)]
        f_indices = timestamps_to_frame_indices(ts, info["fps"], int(info["num_frames"]))

        # Overlay two placeholder boxes just to verify live dashcam rendering
        dummy_dets = {
            fi: [
                Detection(som_id=1, label="car", bbox=(420, 320, 760, 560), conf=0.92),
                Detection(som_id=2, label="car", bbox=(820, 360, 940, 460), conf=0.81),
            ]
            for fi in f_indices
        }
        sheet_p, _ = build_som_contact_sheet(
            sample_vid, f_indices, dummy_dets, "data/workspace_cache/nexar_test_sheet.jpg"
        )
        crop_p = crop_and_zoom(
            sample_vid, f_indices[3], dummy_dets[f_indices[3]], [1, 2], "data/workspace_cache/nexar_test_crop.jpg"
        )
        print(f"Success!\n  Contact sheet -> {sheet_p}\n  Union crop    -> {crop_p}")