"""
SentinelVision — Liveness Engine
================================
Weighted Liveness Score:
    S_total = (0.4 × YOLO_Conf) + (0.6 × Moondream_JSON_Reasoning)

YOLO  → Detect face + "Phone Edge" spoof indicator
Moondream → Moiré patterns & specular reflections
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
YOLO_WEIGHT   = 0.4
MOON_WEIGHT   = 0.6
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "models/yolo_face.pt")

logger = logging.getLogger("SentinelVision")

# ---------------------------------------------------------------------------
# Data classes for structured results
# ---------------------------------------------------------------------------

@dataclass
class YOLOResult:
    """Result bundle returned by YOLO detection."""
    face_detected: bool = False
    face_confidence: float = 0.0
    phone_edge_detected: bool = False
    phone_edge_confidence: float = 0.0
    bounding_boxes: list[dict[str, Any]] = field(default_factory=list)
    raw_score: float = 0.0  # 0‑100 scale


@dataclass
class MoondreamResult:
    """Result bundle returned by Moondream reasoning."""
    moire_detected: bool = False
    moire_confidence: float = 0.0
    specular_detected: bool = False
    specular_confidence: float = 0.0
    reasoning_json: dict[str, Any] = field(default_factory=dict)
    raw_score: float = 0.0  # 0‑100 scale


@dataclass
class LivenessVerdict:
    """Final verdict combining YOLO + Moondream."""
    total_score: float = 0.0
    yolo_result: YOLOResult = field(default_factory=YOLOResult)
    moondream_result: MoondreamResult = field(default_factory=MoondreamResult)
    decision: str = "UNKNOWN"
    decision_log: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# YOLO Detection (stub — swap in real weights)
# ---------------------------------------------------------------------------

def run_yolo_detection(image: np.ndarray) -> YOLOResult:
    """
    Run YOLOv8 on *image* to detect faces and phone‑edge artefacts.

    Parameters
    ----------
    image : np.ndarray
        BGR image (OpenCV format).

    Returns
    -------
    YOLOResult
        Structured detection result with bounding boxes.
    """
    result = YOLOResult()

    try:
        from ultralytics import YOLO

        if not os.path.isfile(YOLO_MODEL_PATH):
            logger.warning(
                "YOLO weights not found at '%s'. Using DEMO stub results.",
                YOLO_MODEL_PATH,
            )
            return _yolo_demo_stub(image)

        model = YOLO(YOLO_MODEL_PATH)
        predictions = model(image, verbose=False)

        for pred in predictions:
            for box in pred.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = pred.names.get(cls_id, f"class_{cls_id}")

                bbox_entry = {
                    "label": label,
                    "confidence": round(conf, 4),
                    "box": [x1, y1, x2, y2],
                }
                result.bounding_boxes.append(bbox_entry)

                if label.lower() in ("face", "real_face", "live"):
                    result.face_detected = True
                    result.face_confidence = max(result.face_confidence, conf)

                if label.lower() in ("phone_edge", "phone", "spoof", "screen"):
                    result.phone_edge_detected = True
                    result.phone_edge_confidence = max(
                        result.phone_edge_confidence, conf
                    )

        # Score: high confidence face WITHOUT phone edge → high YOLO score
        if result.face_detected and not result.phone_edge_detected:
            result.raw_score = result.face_confidence * 100
        elif result.phone_edge_detected:
            result.raw_score = max(0, (1 - result.phone_edge_confidence) * 50)
        else:
            result.raw_score = 0.0

    except ImportError:
        logger.error("ultralytics not installed — returning demo stub.")
        return _yolo_demo_stub(image)
    except Exception as exc:
        logger.exception("YOLO detection failed: %s", exc)
        return _yolo_demo_stub(image)

    return result


def _yolo_demo_stub(image: np.ndarray) -> YOLOResult:
    """Return realistic-looking demo data so the UI works without weights."""
    h, w = image.shape[:2]
    return YOLOResult(
        face_detected=True,
        face_confidence=0.92,
        phone_edge_detected=False,
        phone_edge_confidence=0.0,
        bounding_boxes=[
            {
                "label": "face",
                "confidence": 0.92,
                "box": [int(w * 0.25), int(h * 0.15), int(w * 0.75), int(h * 0.85)],
            }
        ],
        raw_score=92.0,
    )


# ---------------------------------------------------------------------------
# Moondream VLM Reasoning (stub — swap in real model)
# ---------------------------------------------------------------------------

def run_moondream_analysis(image: np.ndarray) -> MoondreamResult:
    """
    Query Moondream VLM to analyse the image for spoofing artefacts.

    Parameters
    ----------
    image : np.ndarray
        BGR image (OpenCV format).

    Returns
    -------
    MoondreamResult
        Structured reasoning result.
    """
    result = MoondreamResult()

    try:
        import moondream as md

        # ------------------------------------------------------------------
        # TODO (David): Replace this block with your Moondream query logic.
        #   model = md.vl(model="<your-model-id>")
        #   pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        #   encoded = model.encode_image(pil_img)
        #   answer  = model.query(encoded, "Analyze for moire patterns...")
        #   ... parse answer into result fields ...
        # ------------------------------------------------------------------

        logger.warning("Moondream real inference not configured — using DEMO stub.")
        return _moondream_demo_stub()

    except ImportError:
        logger.error("moondream not installed — returning demo stub.")
        return _moondream_demo_stub()
    except Exception as exc:
        logger.exception("Moondream analysis failed: %s", exc)
        return _moondream_demo_stub()


def _moondream_demo_stub() -> MoondreamResult:
    """Return realistic demo data so the UI renders without a model."""
    return MoondreamResult(
        moire_detected=False,
        moire_confidence=0.08,
        specular_detected=False,
        specular_confidence=0.12,
        reasoning_json={
            "moire_detected": False,
            "moire_confidence": 0.08,
            "specular_detected": False,
            "specular_confidence": 0.12,
            "texture_analysis": "Natural skin micro-texture present",
            "edge_analysis": "No digital screen border artefacts",
            "verdict": "Image appears to be a live capture",
        },
        raw_score=88.0,
    )


# ---------------------------------------------------------------------------
# Weighted Liveness Score
# ---------------------------------------------------------------------------

def compute_liveness_score(yolo_score: float, moondream_score: float) -> float:
    """
    Weighted Liveness Score:
        S_total = (0.4 × YOLO_Conf) + (0.6 × Moondream_Reasoning)

    Both inputs should be on a 0‑100 scale.
    Returns a value clamped to [0, 100].
    """
    score = (YOLO_WEIGHT * yolo_score) + (MOON_WEIGHT * moondream_score)
    return round(max(0.0, min(100.0, score)), 2)


# ---------------------------------------------------------------------------
# Decision mapping
# ---------------------------------------------------------------------------

def get_decision(score: float) -> tuple[str, str]:
    """
    Map a liveness score (0‑100) to a human-readable verdict.

    Returns
    -------
    (decision, colour)
        e.g. ("ACCESS DENIED", "red")
    """
    if score < 40:
        return "ACCESS DENIED", "red"
    elif score < 75:
        return "CAUTION — MANUAL REVIEW REQUIRED", "orange"
    else:
        return "ACCESS GRANTED", "green"


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(image: np.ndarray) -> LivenessVerdict:
    """
    Execute the complete YOLO → Moondream → Score → Verdict pipeline.

    Parameters
    ----------
    image : np.ndarray
        BGR image (OpenCV format).

    Returns
    -------
    LivenessVerdict
        Full verdict with score, sub-results, decision, and log.
    """
    log: list[str] = []

    # --- Step 1: YOLO ---
    log.append("🔍 **Step 1** — Running YOLO face & phone-edge detection …")
    yolo = run_yolo_detection(image)
    log.append(
        f"  ↳ Face detected: **{yolo.face_detected}** "
        f"(conf {yolo.face_confidence:.2f})"
    )
    if yolo.phone_edge_detected:
        log.append(
            f"  ⚠️ Phone edge detected (conf {yolo.phone_edge_confidence:.2f}) "
            "— spoof indicator!"
        )
    log.append(f"  ↳ YOLO raw score: **{yolo.raw_score:.1f}** / 100")

    # --- Step 2: Moondream ---
    log.append("🧠 **Step 2** — Running Moondream VLM reasoning …")
    moon = run_moondream_analysis(image)
    log.append(f"  ↳ Moiré detected: **{moon.moire_detected}**")
    log.append(f"  ↳ Specular reflections: **{moon.specular_detected}**")
    log.append(f"  ↳ Moondream raw score: **{moon.raw_score:.1f}** / 100")

    # --- Step 3: Combined score ---
    total = compute_liveness_score(yolo.raw_score, moon.raw_score)
    decision, colour = get_decision(total)
    log.append(
        f"📊 **Step 3** — Weighted Score: "
        f"(0.4 × {yolo.raw_score:.1f}) + (0.6 × {moon.raw_score:.1f}) = **{total:.1f}%**"
    )
    log.append(f"🏁 **Verdict: {decision}**")

    return LivenessVerdict(
        total_score=total,
        yolo_result=yolo,
        moondream_result=moon,
        decision=decision,
        decision_log=log,
    )


# ---------------------------------------------------------------------------
# Overlay bounding boxes on image
# ---------------------------------------------------------------------------

def draw_bounding_boxes(image: np.ndarray, yolo_result: YOLOResult) -> np.ndarray:
    """Draw YOLO bounding boxes + labels on a *copy* of the input image."""
    overlay = image.copy()

    colour_map = {
        "face": (0, 220, 120),
        "real_face": (0, 220, 120),
        "live": (0, 220, 120),
        "phone_edge": (0, 0, 255),
        "phone": (0, 0, 255),
        "spoof": (0, 0, 255),
        "screen": (0, 0, 255),
    }

    for bbox in yolo_result.bounding_boxes:
        x1, y1, x2, y2 = bbox["box"]
        label = bbox["label"]
        conf = bbox["confidence"]
        colour = colour_map.get(label.lower(), (255, 200, 0))

        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, 2)
        text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 10), (x1 + tw + 6, y1), colour, -1)
        cv2.putText(
            overlay, text, (x1 + 3, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return overlay
