# src/data/nexar_sampler.py
"""
Stratified 50-clip sampler & selective .mp4 fetcher for Project Nexar.
Loads both train/positive/metadata.csv and train/negative/metadata.csv, downloads
ONLY the selected 40-second clips via huggingface_hub, and enforces strict separation
between agent-visible manifests and locked ground truth.
"""

import os

# Silence noisy Windows symlink cache warning before importing huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError


def discover_repo_structure(
    repo_id: str,
) -> Tuple[List[Tuple[str, int]], Dict[str, str]]:
    """
    Lists files in the Hugging Face dataset repo once to locate:
      1) Train metadata CSVs paired with their forced label (1=pos, 0=neg, -1=mixed)
      2) A lookup map from repo-relative path / filename -> exact repo path
    """
    api = HfApi()
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        raise RuntimeError(
            f"Cannot access '{repo_id}'. Accept the dataset license on Hugging Face "
            f"(https://huggingface.co/datasets/{repo_id}) or pass --repo_id akhil0790/nexar_collision_prediction"
        ) from exc

    file_set = set(files)
    csv_sources: List[Tuple[str, int]] = []

    if "train/positive/metadata.csv" in file_set:
        csv_sources.append(("train/positive/metadata.csv", 1))
    if "train/negative/metadata.csv" in file_set:
        csv_sources.append(("train/negative/metadata.csv", 0))

    # Fallback if a mirror uses a single combined train metadata file
    if not csv_sources:
        for candidate in ("train/metadata.csv", "train.csv", "metadata.csv"):
            if candidate in file_set:
                csv_sources.append((candidate, -1))
                break

    if not csv_sources:
        raise FileNotFoundError(f"No train metadata CSV found in {repo_id}")

    video_lookup: Dict[str, str] = {}
    for f in files:
        if f.startswith("train/") and f.lower().endswith(".mp4"):
            rel_under_train = f[len("train/"):]
            video_lookup[f] = f
            video_lookup[rel_under_train] = f
            video_lookup[Path(f).name] = f
            video_lookup[Path(f).stem] = f

    return csv_sources, video_lookup


def safe_float(val: Any) -> Optional[float]:
    if pd.isna(val) or val in ("", "None", "null"):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def safe_str(val: Any, default: str = "Unknown") -> str:
    if pd.isna(val) or str(val).strip() == "":
        return default
    return str(val).strip()


def first_present(row: pd.Series, candidates: Sequence[str]) -> Any:
    for col in candidates:
        if col in row and not pd.isna(row[col]):
            return row[col]
    return None


def resolve_video_repo_path(
    row: pd.Series, video_lookup: Dict[str, str], csv_dir: str
) -> Optional[str]:
    """Matches a metadata row to an exact .mp4 path inside the Hugging Face repo."""
    for col in ("file_name", "video", "id", "video_id", "filename"):
        if col not in row or pd.isna(row[col]):
            continue
        raw = str(row[col]).strip().replace("\\", "/")
        stem = Path(raw).stem
        candidates = [
            f"{csv_dir}/{raw}" if csv_dir else raw,
            f"{csv_dir}/{raw}.mp4" if csv_dir else f"{raw}.mp4",
            f"{csv_dir}/{stem.zfill(5)}.mp4" if csv_dir else f"{stem.zfill(5)}.mp4",
            raw,
            f"train/{raw}",
            Path(raw).name,
            stem,
            f"{stem.zfill(5)}.mp4",
        ]
        for cand in candidates:
            if cand in video_lookup:
                return video_lookup[cand]
    return None


def parse_label(row: pd.Series, repo_path: str, forced_label: int) -> int:
    if forced_label in (0, 1):
        return forced_label
    val = first_present(row, ("label", "target", "is_positive"))
    if val is not None:
        s = str(val).strip().lower()
        if s in ("1", "1.0", "true", "positive", "yes"):
            return 1
        if s in ("0", "0.0", "false", "negative", "no"):
            return 0
    if "/positive/" in repo_path.lower():
        return 1
    if "/negative/" in repo_path.lower():
        return 0
    return 1 if safe_float(first_present(row, ("time_of_event", "event_time"))) is not None else 0


def build_candidate_records(
    repo_id: str,
    csv_sources: List[Tuple[str, int]],
    video_lookup: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Downloads train CSV(s) and builds clean positive and negative candidate pools."""
    pos_records: List[Dict[str, Any]] = []
    neg_records: List[Dict[str, Any]] = []

    for csv_path, forced_label in csv_sources:
        local_csv = Path(
            hf_hub_download(repo_id=repo_id, filename=csv_path, repo_type="dataset")
        )
        df = pd.read_csv(local_csv)
        csv_dir = str(Path(csv_path).parent).replace("\\", "/")
        if csv_dir == ".":
            csv_dir = ""
        print(f"  Loaded {csv_path} ({len(df)} rows) | cols={list(df.columns)}")

        for _, row in df.iterrows():
            repo_path = resolve_video_repo_path(row, video_lookup, csv_dir)
            if not repo_path:
                continue

            label = parse_label(row, repo_path, forced_label)
            t_event = safe_float(
                first_present(row, ("time_of_event", "event_time", "time_of_accident", "accident_time"))
            )
            t_alert = safe_float(
                first_present(row, ("time_of_alert", "alert_time", "onset_time"))
            )
            light = safe_str(first_present(row, ("light_conditions", "light", "lighting")), "Normal")
            weather = safe_str(first_present(row, ("weather", "weather_conditions")), "Unknown")
            scene = safe_str(first_present(row, ("scene", "scene_type", "road_type")), "Unknown")

            record = {
                "clip_id": Path(repo_path).stem,
                "repo_path": repo_path,
                "label": label,
                "time_of_alert": t_alert,
                "time_of_event": t_event,
                "light_conditions": light,
                "weather": weather,
                "scene": scene,
            }
            if label == 1:
                pos_records.append(record)
            else:
                neg_records.append(record)

    return pos_records, neg_records


def stratified_round_robin(
    records: List[Dict[str, Any]], target_n: int, seed: int
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        stratum = f"{rec['light_conditions']}|{rec['scene']}"
        buckets[stratum].append(rec)

    for k in buckets:
        rng.shuffle(buckets[k])

    chosen: List[Dict[str, Any]] = []
    keys = sorted(buckets.keys())
    while len(chosen) < target_n:
        progressed = False
        for k in keys:
            if buckets[k] and len(chosen) < target_n:
                chosen.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def select_balanced_50(
    pos_pool: List[Dict[str, Any]],
    neg_pool: List[Dict[str, Any]],
    target_pos: int = 25,
    target_neg: int = 25,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Selects `target_pos` positives (preferring clips with valid time_of_alert >= 3s and
    time_of_event) and `target_neg` negatives using independent RNGs so negative picks stay stable.
    """
    # Filter positives with clean onset + event timestamps and >=3s precursor
    strict_pos = [
        r for r in pos_pool
        if r["time_of_event"] is not None
        and r["time_of_alert"] is not None
        and r["time_of_alert"] >= 3.0
    ]
    if len(strict_pos) >= target_pos:
        pos_candidates = strict_pos
    else:
        print(
            f"  [WARN] Only {len(strict_pos)} positive clips met strict alert>=3.0s filter; "
            f"using all {len(pos_pool)} positive clips with valid timestamps."
        )
        pos_candidates = [
            r for r in pos_pool if r["time_of_event"] is not None
        ] or pos_pool

    selected_pos = stratified_round_robin(pos_candidates, target_pos, seed=seed)
    selected_neg = stratified_round_robin(neg_pool, target_neg, seed=seed)

    # Interleave POS and NEG so `--download_limit 6` grabs 3 collisions + 3 normal clips
    interleaved: List[Dict[str, Any]] = []
    for i in range(max(len(selected_pos), len(selected_neg))):
        if i < len(selected_pos):
            interleaved.append(selected_pos[i])
        if i < len(selected_neg):
            interleaved.append(selected_neg[i])
    return interleaved


def inspect_video_meta(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"OpenCV could not open downloaded video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "fps": round(fps, 3),
        "num_frames": num_frames,
        "duration_s": round(num_frames / max(1.0, fps), 2),
        "width": width,
        "height": height,
    }


def download_selected_clip(repo_id: str, repo_path: str, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000:
        return dest_path

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=repo_path,
        repo_type="dataset",
    )
    shutil.copy2(cached, dest_path)
    return dest_path


def main():
    parser = argparse.ArgumentParser(description="Curate and selectively fetch 50 Nexar clips.")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="empiricearth/nexar_collision_prediction",
    )
    parser.add_argument("--target_pos", type=int, default=25)
    parser.add_argument("--target_neg", type=int, default=25)
    parser.add_argument(
        "--download_limit",
        type=int,
        default=6,
        help="How many selected .mp4 clips to download now (0 = download all 50)",
    )
    parser.add_argument("--videos_dir", type=Path, default=Path("data/raw_videos"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Inspecting Hugging Face dataset: {args.repo_id} ...")
    csv_sources, video_lookup = discover_repo_structure(args.repo_id)
    print(f"  Indexed train .mp4 : {len(set(video_lookup.values()))} videos")

    pos_pool, neg_pool = build_candidate_records(args.repo_id, csv_sources, video_lookup)
    print(f"  Matched candidate pool: {len(pos_pool)} positive, {len(neg_pool)} negative")

    selected = select_balanced_50(
        pos_pool, neg_pool, target_pos=args.target_pos, target_neg=args.target_neg, seed=args.seed
    )

    to_download = selected if args.download_limit <= 0 else selected[: args.download_limit]
    print(f"\nDownloading {len(to_download)} of {len(selected)} selected clips into {args.videos_dir} ...")

    video_meta_cache: Dict[str, Dict[str, Any]] = {}
    for idx, rec in enumerate(to_download, start=1):
        cid = rec["clip_id"]
        local_mp4 = args.videos_dir / f"{cid}.mp4"
        already_cached = local_mp4.exists() and local_mp4.stat().st_size > 10_000
        download_selected_clip(args.repo_id, rec["repo_path"], local_mp4)
        vmeta = inspect_video_meta(local_mp4)
        video_meta_cache[cid] = vmeta

        tag = (
            f"POS (alert={rec['time_of_alert']}s, event={rec['time_of_event']}s)"
            if rec["label"] == 1
            else "NEG (normal)"
        )
        status = "CACHED" if already_cached else "FETCHED"
        print(
            f"  [{idx:02d}/{len(to_download):02d}] [{status}] {cid}.mp4 | {tag} | "
            f"{vmeta['width']}x{vmeta['height']} @ {vmeta['fps']}fps ({vmeta['duration_s']}s)"
        )

    # 1. Locked Ground Truth (Evaluation ONLY — never passed to LangGraph TriageState)
    gt_payload = {rec["clip_id"]: rec for rec in selected}
    gt_path = Path("eval/ground_truth/nexar_50_gt.json")
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_payload, f, indent=2)

    # 2. Agent-Visible Inference Manifest (ZERO labels, ZERO alert/event timestamps)
    manifest_payload = {}
    light_counts: Dict[str, int] = defaultdict(int)
    scene_counts: Dict[str, int] = defaultdict(int)
    pos_total = sum(1 for r in selected if r["label"] == 1)

    for rec in selected:
        cid = rec["clip_id"]
        light_counts[rec["light_conditions"]] += 1
        scene_counts[rec["scene"]] += 1
        local_mp4 = args.videos_dir / f"{cid}.mp4"
        vmeta = video_meta_cache.get(cid)
        if vmeta is None and local_mp4.exists():
            vmeta = inspect_video_meta(local_mp4)
        vmeta = vmeta or {"fps": 30.0, "num_frames": 0, "duration_s": 0.0}

        manifest_payload[cid] = {
            "clip_id": cid,
            "video_path": str(local_mp4),
            "downloaded": local_mp4.exists(),
            "fps": vmeta["fps"],
            "num_frames": vmeta["num_frames"],
            "duration_s": vmeta["duration_s"],
        }

    manifest_path = Path("data/manifest/nexar_50_inference.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    print(
        f"\nCurated {len(selected)} clips (Positive: {pos_total}, Negative: {len(selected) - pos_total})"
    )
    print(f"  Light breakdown : {dict(sorted(light_counts.items()))}")
    print(f"  Scene breakdown : {dict(sorted(scene_counts.items()))}")
    print(f"Saved locked GT      -> {gt_path}")
    print(f"Saved agent manifest -> {manifest_path}")


if __name__ == "__main__":
    main()