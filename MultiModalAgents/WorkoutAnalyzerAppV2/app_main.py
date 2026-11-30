# WorkoutAnalyzerAppV2/app_main.py
# Single-Stage Streaming Showcase UI (LinkedIn Demo Edition)
import base64
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src" / "phase3"))

from kinematics import extract_keyframes_b64
from phase3_pipeline import run_phase3_pipeline

st.set_page_config(
    page_title="WorkoutAnalyzerApp V2 — Edge CV & Local VLM Coach",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Clean Showcase Styling ---
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .hero-header {
            text-align: center;
            margin-bottom: 0.9rem;
        }
        .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        .hero-sub {
            font-size: 0.96rem;
            opacity: 0.82;
            margin-bottom: 0.65rem;
        }
        .pill-row {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.75rem;
        }
        .tech-pill {
            display: inline-block;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(30, 41, 59, 0.45);
        }
        .route-badge-locked {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
            margin-bottom: 0.55rem;
        }
        .route-badge-open {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
            margin-bottom: 0.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _probe_orientation(uploaded_file) -> str:
    """Detect whether an uploaded clip is portrait or landscape for centered stage framing."""
    key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("probe_key") == key:
        return st.session_state.get("probe_orientation", "portrait")

    orientation = "portrait"
    tmp_path = None
    try:
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name
        cap = cv2.VideoCapture(tmp_path)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                orientation = "landscape" if w >= h else "portrait"
        cap.release()
    except Exception:
        orientation = "portrait"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    st.session_state["probe_key"] = key
    st.session_state["probe_orientation"] = orientation
    return orientation


def _compute_routing_status(priors_ens: dict, lock_thresh: float = 0.65, margin_thresh: float = 0.25):
    """Mirror vlm_grounding.py deterministic routing logic for UI badge display."""
    top2 = priors_ens.get("top2_candidates", [])
    p1 = float(top2[0].get("blend_prob", 0.0)) if len(top2) >= 1 else 0.0
    p2 = float(top2[1].get("blend_prob", 0.0)) if len(top2) >= 2 else 0.0
    margin = p1 - p2
    is_locked = (p1 >= lock_thresh) and (margin >= margin_thresh)
    return is_locked, p1, margin


# --- Sidebar Controls (Collapsed by Default for Clean Demo Recording) ---
st.sidebar.title("⚙️ Edge Pipeline Controls")
st.sidebar.caption("Sequential 4 GB VRAM Orchestrator (GTX 1050 Ti)")

vlm_model = st.sidebar.text_input("Local Ollama VLM Tag", value="bonsai-2:4b")
skip_vlm = st.sidebar.checkbox("Stage 1 Only (Skip VLM Critique)", value=False)
live_preview = st.sidebar.checkbox("Live Frame-by-Frame Stream", value=True)

stage_framing = st.sidebar.selectbox(
    "Stage Framing",
    options=["Auto (Match Video)", "Compact Portrait (9:16)", "Wide Landscape (16:9)"],
    index=0,
)

preset = st.sidebar.radio(
    "Phase 2 Ensemble Operating Point",
    options=[
        "0.3 TCN / 0.7 RF (Best Top-2 VLM Prior — 82.5% OOF)",
        "0.7 TCN / 0.3 RF (Best Standalone Top-1 — 68.3% OOF)",
        "Custom Blend",
    ],
    index=0,
)

if preset.startswith("0.3"):
    w_tcn, w_rf = 0.3, 0.7
elif preset.startswith("0.7"):
    w_tcn, w_rf = 0.7, 0.3
else:
    w_tcn = st.sidebar.slider("TCN Weight (w_tcn)", 0.0, 1.0, 0.3, 0.05)
    w_rf = round(1.0 - w_tcn, 2)
    st.sidebar.caption(f"Random Forest Weight (w_rf): **{w_rf:.2f}**")

with st.sidebar.expander("Locked Model Artifacts", expanded=False):
    eq_weights = st.text_input(
        "YOLO11s Equipment Weights",
        value=str(ROOT_DIR / "models" / "yolo11s_v3_1_640_best.pt"),
    )
    tcn_weights = st.text_input(
        "TCN-96 Checkpoint",
        value=str(ROOT_DIR / "models" / "phase2_tcn96_c64_best.pt"),
    )
    rf_weights = st.text_input(
        "Random Forest Bundle",
        value=str(ROOT_DIR / "models" / "phase2_rf_clipstats.joblib"),
    )


# --- Centered Showcase Header ---
st.markdown(
    f"""
    <div class="hero-header">
        <div class="hero-title">🏋️ WorkoutAnalyzerApp V2</div>
        <div class="hero-sub">
            100% Local Edge Biomechanics &amp; Neuro-Symbolic VLM Coaching — No Cloud APIs
        </div>
        <div class="pill-row">
            <span class="tech-pill">GTX 1050 Ti • 4 GB VRAM</span>
            <span class="tech-pill">Dual-YOLO (Equip + Pose)</span>
            <span class="tech-pill">TCN-96 + RF Ensemble</span>
            <span class="tech-pill">CUDA Flush → {vlm_model}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Compact Upload & Action Bar ---
u_col, b_col = st.columns([3.0, 1.2], vertical_alignment="bottom")
with u_col:
    uploaded = st.file_uploader(
        "Upload a gym workout clip",
        type=["mp4", "mov", "avi"],
        label_visibility="collapsed",
    )

run_btn = False
with b_col:
    run_btn = st.button(
        "🚀 Stream & Analyze",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None),
    )

if uploaded is not None:
    clip_sig = f"{uploaded.name}:{uploaded.size}"
    same_clip = st.session_state.get("last_clip_sig") == clip_sig

    # Choose clean centered proportions so portrait clips fit comfortably on screen
    if stage_framing.startswith("Compact"):
        orientation = "portrait"
    elif stage_framing.startswith("Wide"):
        orientation = "landscape"
    else:
        orientation = _probe_orientation(uploaded)

    stage_ratios = [1.05, 1.9, 1.05] if orientation == "portrait" else [0.35, 3.3, 0.35]

    _, center_col, _ = st.columns(stage_ratios)
    with center_col:
        stage_label_slot = st.empty()
        stage_media_slot = st.empty()
        stage_progress_slot = st.empty()

        # Idle / post-run stage state (single focused panel)
        if not run_btn:
            if same_clip and st.session_state.get("last_annotated_video"):
                stage_label_slot.caption(
                    f"🎯 **Annotated Dual-YOLO Playback** — `{uploaded.name}` "
                    f"(YOLO11s_v3.1 Equipment + YOLO11n-pose)"
                )
                stage_media_slot.video(st.session_state["last_annotated_video"])
            else:
                stage_label_slot.caption(
                    f"🎥 **Ready to Stream** — `{uploaded.name}` "
                    f"({uploaded.size / (1024**2):.2f} MB) • Click **Stream & Analyze** above"
                )
                stage_media_slot.video(uploaded)

    if run_btn:
        suffix = Path(uploaded.name).suffix or ".mp4"
        tmp_in_path = None
        tmp_out_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded.getbuffer())
                tmp_in_path = tmp_in.name

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_out:
                tmp_out_path = tmp_out.name

            with center_col:
                stage_label_slot.caption(
                    f"🔴 **LIVE Edge Perception Stream** — `{uploaded.name}` on GTX 1050 Ti"
                )
                progress_bar = stage_progress_slot.progress(
                    0.0, text="Stage 1A: Initializing Dual-YOLO (Equipment + Pose)..."
                )

            def on_frame(vis_rgb, idx, total):
                pct = min(1.0, idx / max(1, total))
                if live_preview:
                    stage_media_slot.image(
                        vis_rgb,
                        caption=f"Dual-YOLO Live Feed • Sampled Frame {idx}/{total}",
                        use_container_width=True,
                    )
                progress_bar.progress(
                    pct * 0.65,
                    text=f"Stage 1A Perception Stream: {int(pct * 100)}% ({idx}/{total} frames)",
                )

            def on_stage(msg):
                if "Stage 1B" in msg:
                    progress_bar.progress(
                        0.72, text="Stage 1B: Scoring TCN-96 + RandomForest Ensemble..."
                    )
                elif "Stage 2" in msg:
                    stage_label_slot.caption(
                        f"🧠 **Stage 2 Local VLM Grounding** — CUDA Flushed (32 MB) → `{vlm_model}`"
                    )
                    progress_bar.progress(
                        0.85,
                        text=f"Stage 2: VRAM flushed — querying local `{vlm_model}` (keep_alive=0)...",
                    )

            result = run_phase3_pipeline(
                video_path=tmp_in_path,
                eq_weights=eq_weights,
                tcn_weights=tcn_weights,
                rf_weights=rf_weights,
                vlm_model=vlm_model,
                w_tcn=w_tcn,
                w_rf=w_rf,
                skip_vlm=skip_vlm,
                annotated_video_out=tmp_out_path,
                frame_callback=on_frame,
                stage_callback=on_stage,
            )
            result["prior_payload"]["video_file"] = uploaded.name

            progress_bar.progress(0.95, text="Finalizing H.264 playback & grounding keyframes...")
            kf_slots = result["prior_payload"]["biomechanics"]["keyframes"]
            keyframes_b64 = extract_keyframes_b64(tmp_in_path, kf_slots, max_width=640)

            annotated_bytes = None
            if os.path.exists(tmp_out_path) and os.path.getsize(tmp_out_path) > 0:
                with open(tmp_out_path, "rb") as vf:
                    annotated_bytes = vf.read()

            stage_progress_slot.empty()
            if annotated_bytes:
                stage_label_slot.caption(
                    f"✅ **Complete in {result['telemetry']['total_sec']:.2f}s** — "
                    f"Annotated Dual-YOLO Playback (`{uploaded.name}`)"
                )
                stage_media_slot.video(annotated_bytes)

            st.session_state["last_result"] = result
            st.session_state["last_keyframes"] = keyframes_b64
            st.session_state["last_annotated_video"] = annotated_bytes
            st.session_state["last_raw_video"] = uploaded.getvalue()
            st.session_state["last_filename"] = uploaded.name
            st.session_state["last_clip_sig"] = clip_sig
            st.session_state["last_vlm_model"] = vlm_model
        finally:
            if tmp_in_path and os.path.exists(tmp_in_path):
                os.remove(tmp_in_path)
            if tmp_out_path and os.path.exists(tmp_out_path):
                os.remove(tmp_out_path)


# --- Results Section (Rendered from Session State) ---
if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    kf_b64 = st.session_state.get("last_keyframes", {})
    annotated_bytes = st.session_state.get("last_annotated_video")
    raw_bytes = st.session_state.get("last_raw_video")
    used_vlm = st.session_state.get("last_vlm_model", vlm_model)

    prior = res["prior_payload"]
    bio = prior["biomechanics"]
    priors_ens = prior["activity_priors"]
    tel = res["telemetry"]
    stages = tel["stages"]

    st.divider()

    # 1. Edge Telemetry Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("⚡ Total Latency", f"{tel['total_sec']:.2f}s")
    s1_sec = stages.get("stage1a_perception_sec", 0.0) + stages.get("stage1b_ensemble_sec", 0.0)
    m2.metric("🎯 Stage 1 (YOLO + Ensemble)", f"{s1_sec:.2f}s")
    s2_sec = stages.get("stage2_vlm_sec")
    m3.metric("🧠 Stage 2 (Local VLM)", f"{s2_sec:.2f}s" if s2_sec is not None else "Skipped")
    vram_pre = stages.get("vram_pre_vlm", {})
    if vram_pre.get("cuda"):
        m4.metric(
            "💾 Peak PyTorch VRAM",
            f"{vram_pre['max_allocated_mb']:.1f} MB",
            delta=f"{vram_pre['device_used_mb']:.0f} / {vram_pre['device_total_mb']:.0f} MB post-flush",
            delta_color="off",
        )
    else:
        m4.metric("💻 Compute Device", "CPU")

    # 2. Grounded VLM Coaching Card
    if res.get("vlm_critique"):
        is_locked, p1, margin = _compute_routing_status(priors_ens)
        top1_name = priors_ens.get("top1_label", "unknown")
        st.subheader(f"🧠 Grounded Biomechanical Coaching (`{used_vlm}`)")
        with st.container(border=True):
            if is_locked:
                st.markdown(
                    f'<span class="route-badge-locked">'
                    f"🔒 Neuro-Symbolic Router: LOCKED ({top1_name} • {p1*100:.1f}% | +{margin*100:.1f}% margin)"
                    f"</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span class="route-badge-open">'
                    f"🔍 Neuro-Symbolic Router: OPEN VISUAL VERIFICATION (Top-1 {top1_name} • {p1*100:.1f}%)"
                    f"</span>",
                    unsafe_allow_html=True,
                )
            st.markdown(res["vlm_critique"])

    # 3. Clean Tabbed Deep Dive for Smooth Demo Navigation
    tab_bio, tab_kf, tab_export = st.tabs(
        ["📊 Ensemble, Equipment & Kinematics", "🎞️ 3 Grounding Keyframes", "⬇️ Exports & Telemetry"]
    )

    with tab_bio:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### 🎯 Phase 2 Ensemble Priors (Top-2)")
            top2 = priors_ens["top2_candidates"]
            df_top2 = pd.DataFrame(top2)
            st.dataframe(
                df_top2[["rank", "movement_family", "blend_prob", "tcn_prob", "rf_prob"]],
                use_container_width=True,
                hide_index=True,
            )
            chart_df = df_top2.set_index("movement_family")[["blend_prob", "tcn_prob", "rf_prob"]]
            st.bar_chart(chart_df, stack=False)

            st.markdown("#### 🏋️ Detected Equipment")
            eq = bio.get("detected_equipment", {})
            if eq:
                eq_rows = [
                    {
                        "equipment": name,
                        "presence_%": info["frame_presence_pct"],
                        "max_conf": info["max_conf"],
                        "min_wrist_dist": info["min_wrist_dist_torso"],
                        "in_hands": "✅" if info["in_hands_likely"] else "—",
                    }
                    for name, info in eq.items()
                ]
                st.dataframe(pd.DataFrame(eq_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No equipment exceeded presence threshold (bodyweight or hand-occluded).")

        with right:
            st.markdown("#### 📐 Biomechanical Kinematics")
            k1, k2, k3 = st.columns(3)
            k1.metric("Estimated Reps", bio["estimated_reps"])
            k2.metric("Tracked Joint", bio["primary_joint_tracked"].capitalize())
            k3.metric("Pose Confidence", f"{prior['mean_pose_conf']:.2f}")

            st.caption(f"**Rep Tracking Mode:** `{bio.get('rep_tracking_mode', 'n/a')}`")
            if bio.get("camera_projection_note"):
                if "foreshortened" in bio["camera_projection_note"].lower():
                    st.warning(bio["camera_projection_note"])
                else:
                    st.info(bio["camera_projection_note"])

            rom = bio.get("joint_angles_deg", {})
            if rom:
                rom_rows = [
                    {
                        "joint": j.capitalize(),
                        "min_deg": vals["min_deg"],
                        "max_deg": vals["max_deg"],
                        "rom_deg": vals["rom_deg"],
                    }
                    for j, vals in rom.items()
                ]
                st.dataframe(pd.DataFrame(rom_rows), use_container_width=True, hide_index=True)

    with tab_kf:
        if kf_b64:
            kf_cols = st.columns(3)
            labels = [
                ("setup_frame_idx", "1. Setup"),
                ("peak_inflection_frame_idx", "2. Peak Inflection"),
                ("finish_frame_idx", "3. Finish / Lockout"),
            ]
            for col, (key, title) in zip(kf_cols, labels):
                if key in kf_b64:
                    f_idx = bio["keyframes"].get(key, "?")
                    col.image(
                        base64.b64decode(kf_b64[key]),
                        caption=f"{title} (Frame #{f_idx})",
                        use_container_width=True,
                    )
        else:
            st.info("No keyframes cached for this run.")

    with tab_export:
        stem = Path(st.session_state.get("last_filename", "workout")).stem
        dl1, dl2 = st.columns(2)
        with dl1:
            if annotated_bytes:
                st.download_button(
                    label="🎬 Download Annotated Dual-YOLO Video (MP4)",
                    data=annotated_bytes,
                    file_name=f"{stem}_dual_yolo_overlay.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
        with dl2:
            st.download_button(
                label="⬇️ Download Full JSON Report",
                data=json.dumps(res, indent=2),
                file_name=f"{stem}_phase3_report.json",
                mime="application/json",
                use_container_width=True,
            )

        if raw_bytes:
            with st.expander("Compare with Original Unannotated Clip", expanded=False):
                _, raw_center, _ = st.columns([1.0, 2.0, 1.0])
                with raw_center:
                    st.video(raw_bytes)

        with st.expander("Inspect Raw JSON Payload & Hardware Telemetry", expanded=False):
            st.json(res)
