"""
SentinelVision — Streamlit Dashboard
=====================================
Real-time Face Anti-Spoofing UI with:
  • Sidebar  → Image upload / Webcam feed
  • Left Col → Raw image + YOLO bounding boxes
  • Right Col → "The Reasoning Lab" (Moondream JSON)
  • Bottom   → Plotly Gauge (Liveness Score %)
  • Log      → Architect's Decision Log
"""

import sys
import os
import datetime

import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from PIL import Image

# Ensure the project root is on the path so `src` can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.liveness_engine import (
    run_full_pipeline,
    draw_bounding_boxes,
    LivenessVerdict,
)


# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentinelVision — Face Anti-Spoofing",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS — premium dark-theme styling
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ─────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

    html, body, [class*="stApp"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header banner ──────────────────────── */
    .sentinel-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    }
    .sentinel-header h1 {
        margin: 0;
        color: #e0e0ff;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .sentinel-header p {
        margin: 0;
        color: #a9a9d4;
        font-size: 0.95rem;
    }

    /* ── Section cards ──────────────────────── */
    .reasoning-card {
        background: linear-gradient(160deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 16px rgba(0,0,0,0.3);
    }
    .reasoning-card h3 {
        color: #818cf8;
        margin-top: 0;
        font-weight: 600;
    }

    /* ── Decision badge ─────────────────────── */
    .decision-badge {
        display: inline-block;
        padding: 0.5rem 1.2rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .badge-green  { background: #065f46; color: #6ee7b7; border: 1px solid #34d399; }
    .badge-orange { background: #78350f; color: #fbbf24; border: 1px solid #f59e0b; }
    .badge-red    { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }

    /* ── Log area ───────────────────────────── */
    .log-scroll {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        max-height: 320px;
        overflow-y: auto;
        font-size: 0.88rem;
        line-height: 1.6;
        color: #c9d1d9;
    }

    /* ── Sidebar tweaks ─────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] label {
        color: #c4b5fd !important;
    }

    /* ── Metric styling ─────────────────────── */
    .json-row {
        display: flex;
        justify-content: space-between;
        padding: 0.35rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.06);
        color: #e2e8f0;
        font-size: 0.9rem;
    }
    .json-key   { color: #818cf8; font-weight: 600; }
    .json-true  { color: #f87171; font-weight: 700; }
    .json-false { color: #34d399; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="sentinel-header">
        <div>
            <h1>🛡️ SentinelVision</h1>
            <p>Hybrid YOLO + Moondream Face Anti-Spoofing Dashboard</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — Image Source
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📷 Image Source")
    source = st.radio(
        "Choose input:", ["Upload Image", "Webcam (Live)"], index=0, label_visibility="collapsed"
    )

    image_bgr: np.ndarray | None = None

    if source == "Upload Image":
        uploaded = st.file_uploader(
            "Drop an image here", type=["jpg", "jpeg", "png", "bmp", "webp"]
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    else:
        cam_image = st.camera_input("Capture from webcam")
        if cam_image is not None:
            pil_img = Image.open(cam_image).convert("RGB")
            image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    st.markdown("---")
    st.markdown(
        "**Engine weights**\n\n"
        "Drop your YOLO `.pt` file into `models/` and set\n"
        "`YOLO_MODEL_PATH` in the env if needed."
    )
    st.markdown(
        f"<small style='color:#6b7280'>Session started "
        f"{datetime.datetime.now():%Y-%m-%d %H:%M}</small>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main stage
# ──────────────────────────────────────────────────────────────────────────────
if image_bgr is None:
    st.info(
        "👈 Upload an image or open the webcam from the sidebar to begin analysis.",
        icon="🖼️",
    )
    st.stop()

# Run the full liveness pipeline
verdict: LivenessVerdict = run_full_pipeline(image_bgr)

# ── Two-column layout ────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1], gap="large")

# ---------- Left: Image + Bounding Boxes ----------
with col_left:
    st.markdown("### 🖼️ Detection Overlay")
    overlay = draw_bounding_boxes(image_bgr, verdict.yolo_result)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    st.image(overlay_rgb, width="stretch")

    # Quick stats row
    c1, c2, c3 = st.columns(3)
    c1.metric("Faces", len([b for b in verdict.yolo_result.bounding_boxes if b["label"].lower() in ("face","real_face","live")]))
    c2.metric("Phone Edge", "⚠️ YES" if verdict.yolo_result.phone_edge_detected else "✅ NO")
    c3.metric("YOLO Score", f"{verdict.yolo_result.raw_score:.1f}")

# ---------- Right: The Reasoning Lab ----------
with col_right:
    st.markdown("### 🧠 The Reasoning Lab")

    reasoning = verdict.moondream_result.reasoning_json
    if reasoning:
        st.markdown('<div class="reasoning-card">', unsafe_allow_html=True)
        st.markdown("<h3>Moondream Analysis</h3>", unsafe_allow_html=True)
        for key, val in reasoning.items():
            if isinstance(val, bool):
                val_class = "json-true" if val else "json-false"
                val_str = str(val).upper()
            else:
                val_class = ""
                val_str = str(val)
            st.markdown(
                f'<div class="json-row">'
                f'<span class="json-key">{key}</span>'
                f'<span class="{val_class}">{val_str}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("No Moondream reasoning available.")

    st.markdown("")

    # InsightFace analysis card
    insight_json = verdict.insightface_result.analysis_json
    if insight_json:
        st.markdown('<div class="reasoning-card">', unsafe_allow_html=True)
        st.markdown("<h3>👤 InsightFace Analysis</h3>", unsafe_allow_html=True)
        display_items = {
            "detection_confidence": verdict.insightface_result.detection_confidence,
            "embedding_norm": verdict.insightface_result.embedding_norm,
            "landmark_symmetry": verdict.insightface_result.landmark_symmetry,
            "pose": verdict.insightface_result.pose,
        }
        for key, val in display_items.items():
            if isinstance(val, dict):
                val_str = ", ".join(f"{k}: {v}" for k, v in val.items())
            elif isinstance(val, float):
                val_str = f"{val:.4f}"
            else:
                val_str = str(val)
            st.markdown(
                f'<div class="json-row">'
                f'<span class="json-key">{key}</span>'
                f'<span>{val_str}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("No InsightFace analysis available.")

    st.markdown("")

    # Decision badge
    score = verdict.total_score
    if score >= 75:
        badge = "badge-green"
    elif score >= 40:
        badge = "badge-orange"
    else:
        badge = "badge-red"

    st.markdown(
        f'<span class="decision-badge {badge}">{verdict.decision}</span>',
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────────
# Bottom: Plotly Gauge
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Liveness Score")

gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=verdict.total_score,
        number={"suffix": "%", "font": {"size": 54, "color": "#e2e8f0"}},
        title={"text": "Weighted Liveness Score", "font": {"size": 18, "color": "#94a3b8"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 2,
                "tickcolor": "#475569",
                "tickfont": {"color": "#94a3b8"},
            },
            "bar": {"color": "#6366f1", "thickness": 0.3},
            "bgcolor": "#1e293b",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(239,68,68,0.35)"},
                {"range": [40, 75], "color": "rgba(234,179,8,0.30)"},
                {"range": [75, 100], "color": "rgba(34,197,94,0.30)"},
            ],
            "threshold": {
                "line": {"color": "#f8fafc", "width": 3},
                "thickness": 0.8,
                "value": verdict.total_score,
            },
        },
    )
)
gauge.update_layout(
    height=300,
    margin=dict(l=40, r=40, t=50, b=20),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font={"family": "Inter, sans-serif"},
)
st.plotly_chart(gauge, width="stretch")

# ──────────────────────────────────────────────────────────────────────────────
# Architect's Decision Log
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("### 📝 Architect's Decision Log")

log_md = "\n\n".join(verdict.decision_log)
st.markdown(
    f'<div class="log-scroll">\n\n{log_md}\n\n</div>',
    unsafe_allow_html=True,
)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding:1.5rem 0 0.5rem; color:#475569; font-size:0.8rem;">
        SentinelVision v0.1 · YOLO + Moondream Hybrid Pipeline · Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
