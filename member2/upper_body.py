"""
upper_body.py
=============

Upper-body spatial biomechanics module — Member 2's core algorithms.

Contains landmark extraction, geometric joint angles (elbow, shoulder, torso, neck),
bilateral symmetry difference, wrist offset calculation, and upper-body skeleton drawing.

Extracted directly from member2/CV_Project_Module2.ipynb.
Includes assess_upper_body_frame() as the real-time single-frame integration adapter.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants & Landmark Indices
# ---------------------------------------------------------------------------

LANDMARK_IDX: Dict[str, int] = {
    "NOSE": 0,
    "LEFT_SHOULDER": 11,
    "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13,
    "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15,
    "RIGHT_WRIST": 16,
    "LEFT_HIP": 23,
    "RIGHT_HIP": 24,
}

IDEAL_ELBOW_RANGES: Dict[str, Dict[str, Tuple[int, int]]] = {
    "Push-up": {"bottom": (70, 100), "top": (150, 180)},
    "Bicep Curl": {"bottom": (150, 180), "top": (30, 65)},
    "Shoulder Press": {"bottom": (70, 110), "top": (150, 180)},
}


# ---------------------------------------------------------------------------
# Geometric & Biomechanical Primitives (from Notebook Cell 19)
# ---------------------------------------------------------------------------

def get_point(landmarks: Any, name: str, w: int, h: int) -> np.ndarray:
    """Extract a landmark by name and convert to pixel coordinates."""
    lm = landmarks[LANDMARK_IDX[name]]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Compute the midpoint of two 2D points."""
    return (p1 + p2) / 2.0


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b, formed by points a-b-c, in degrees."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cosine = np.dot(ba, bc) / (norm_ba * norm_bc + 1e-6)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def inclination_from_vertical(p_top: np.ndarray, p_bottom: np.ndarray) -> float:
    """Angle between the segment p_bottom->p_top and the vertical axis, in degrees."""
    dx = p_top[0] - p_bottom[0]
    dy = p_top[1] - p_bottom[1]
    return float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6)))


def wrist_alignment_offset(elbow: np.ndarray, wrist: np.ndarray) -> float:
    """Normalized horizontal deviation of the wrist relative to the forearm line."""
    dx = wrist[0] - elbow[0]
    limb_len = np.linalg.norm(wrist - elbow) + 1e-6
    return float(dx / limb_len)


# ---------------------------------------------------------------------------
# Feature Extraction (from Notebook Cell 21)
# ---------------------------------------------------------------------------

def compute_upper_body_features(
    landmarks: Any, w: int, h: int
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Extract all 9 biomechanical upper-body features and keypoint positions.

    Parameters
    ----------
    landmarks : List or Sequence of MediaPipe NormalizedLandmark
        Raw 33 landmarks from MediaPipe Tasks API.
    w, h : int
        Frame width and height in pixels.

    Returns
    -------
    features : Dict[str, float]
        Dictionary with keys:
        - left_elbow_angle, right_elbow_angle
        - left_shoulder_angle, right_shoulder_angle
        - torso_angle, neck_angle
        - symmetry_diff
        - left_wrist_offset, right_wrist_offset
    points : Dict[str, np.ndarray]
        Pixel-coordinate arrays for upper body keypoints.
    """
    pts = {name: get_point(landmarks, name, w, h) for name in LANDMARK_IDX}
    pts["L_SH"] = pts["LEFT_SHOULDER"]
    pts["R_SH"] = pts["RIGHT_SHOULDER"]
    pts["L_EL"] = pts["LEFT_ELBOW"]
    pts["R_EL"] = pts["RIGHT_ELBOW"]
    pts["L_WR"] = pts["LEFT_WRIST"]
    pts["R_WR"] = pts["RIGHT_WRIST"]
    pts["L_HIP"] = pts["LEFT_HIP"]
    pts["R_HIP"] = pts["RIGHT_HIP"]
    pts["HIP_MID"] = midpoint(pts["L_HIP"], pts["R_HIP"])
    pts["NECK"] = midpoint(pts["L_SH"], pts["R_SH"])
    pts["NOSE"] = pts["NOSE"]

    left_elbow_angle = calculate_angle(pts["L_SH"], pts["L_EL"], pts["L_WR"])
    right_elbow_angle = calculate_angle(pts["R_SH"], pts["R_EL"], pts["R_WR"])
    left_shoulder_angle = calculate_angle(pts["L_EL"], pts["L_SH"], pts["L_HIP"])
    right_shoulder_angle = calculate_angle(pts["R_EL"], pts["R_SH"], pts["R_HIP"])
    torso_angle = inclination_from_vertical(pts["NECK"], pts["HIP_MID"])
    neck_angle = calculate_angle(pts["NOSE"], pts["NECK"], pts["HIP_MID"])
    symmetry_diff = abs(left_elbow_angle - right_elbow_angle)
    left_wrist_offset = wrist_alignment_offset(pts["L_EL"], pts["L_WR"])
    right_wrist_offset = wrist_alignment_offset(pts["R_EL"], pts["R_WR"])

    features = {
        "left_elbow_angle": round(left_elbow_angle, 1),
        "right_elbow_angle": round(right_elbow_angle, 1),
        "left_shoulder_angle": round(left_shoulder_angle, 1),
        "right_shoulder_angle": round(right_shoulder_angle, 1),
        "torso_angle": round(torso_angle, 1),
        "neck_angle": round(neck_angle, 1),
        "symmetry_diff": round(symmetry_diff, 1),
        "left_wrist_offset": round(left_wrist_offset, 3),
        "right_wrist_offset": round(right_wrist_offset, 3),
    }
    return features, pts


# ---------------------------------------------------------------------------
# Visualization Helpers (from Notebook Cells 21, 29)
# ---------------------------------------------------------------------------

def draw_upper_body_skeleton(frame: np.ndarray, pts: Dict[str, np.ndarray]) -> np.ndarray:
    """Draw the upper-body skeleton and joints onto the frame."""
    edges = [
        ("L_SH", "R_SH"),
        ("L_SH", "L_EL"),
        ("L_EL", "L_WR"),
        ("R_SH", "R_EL"),
        ("R_EL", "R_WR"),
        ("NECK", "HIP_MID"),
        ("NOSE", "NECK"),
    ]
    for a, b in edges:
        if a in pts and b in pts:
            pa, pb = pts[a].astype(int), pts[b].astype(int)
            cv2.line(frame, tuple(pa), tuple(pb), (255, 120, 0), 2, cv2.LINE_AA)
    for k in ["L_SH", "R_SH", "L_EL", "R_EL", "L_WR", "R_WR", "NECK", "NOSE"]:
        if k in pts:
            cv2.circle(frame, tuple(pts[k].astype(int)), 4, (0, 255, 120), -1)
    return frame


def draw_angle_annotation(
    frame: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    ideal_min: float,
    ideal_max: float,
    label: str,
    radius: int = 45,
) -> Tuple[float, bool]:
    """Draw limb segments, angle arc, and OK/FIX annotation."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    cv2.line(frame, tuple(a.astype(int)), tuple(b.astype(int)), (255, 255, 0), 2)
    cv2.line(frame, tuple(b.astype(int)), tuple(c.astype(int)), (255, 255, 0), 2)

    angle = calculate_angle(a, b, c)
    ok = ideal_min <= angle <= ideal_max
    color = (0, 200, 0) if ok else (0, 0, 255)

    ang1 = np.degrees(np.arctan2((a - b)[1], (a - b)[0]))
    ang2 = np.degrees(np.arctan2((c - b)[1], (c - b)[0]))
    cv2.ellipse(
        frame,
        tuple(b.astype(int)),
        (radius, radius),
        0,
        float(min(ang1, ang2)),
        float(max(ang1, ang2)),
        color,
        2,
    )

    verdict = "OK" if ok else "FIX"
    text = f"{label}: {angle:.0f}deg [{verdict}] ({ideal_min}-{ideal_max})"
    cv2.putText(
        frame,
        text,
        (int(b[0]) + 10, int(b[1]) + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )
    return angle, ok


# ---------------------------------------------------------------------------
# Real-Time Single-Frame Assessment Adapter (NEW Integration Bridge)
# ---------------------------------------------------------------------------

def assess_upper_body_frame(features: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
    """Real-time per-frame upper-body biomechanical assessment.

    Adapts the thresholds from Member 2's notebook cell 33 (neck alignment,
    symmetry diff <= 15 deg, shoulder stability) to evaluate a single frame.

    Parameters
    ----------
    features : Dict[str, float]
        Dictionary returned by compute_upper_body_features().

    Returns
    -------
    scores : Dict[str, float]
        - shoulder_stability_10: 0-10 score based on symmetry difference
        - neck_alignment_10: 0-10 score based on neck deviation
        - upper_body_score_pct: 0-100 overall upper body form score
    feedback : List[str]
        List of formatted check and warning strings with symbols.
    """
    symmetry_diff = features.get("symmetry_diff", 0.0)
    neck_angle = features.get("neck_angle", 0.0)
    torso_angle = features.get("torso_angle", 0.0)

    # 1. Shoulder stability & bilateral symmetry
    # Cell 33 formula: shoulder_stability = max(0.0, 10 - symmetry_mean / 5)
    shoulder_stability = max(0.0, min(10.0, 10.0 - symmetry_diff / 5.0))

    # 2. Neck alignment
    # Cell 33 checks if neck_angle < 20 deg deviation from vertical column
    if neck_angle < 20.0:
        neck_alignment = 10.0
    else:
        neck_alignment = max(0.0, 10.0 - (neck_angle - 20.0) / 3.0)

    # 3. Overall upper body score (0-100 scale)
    overall_score = round(((shoulder_stability + neck_alignment) / 20.0) * 100.0, 1)

    scores = {
        "shoulder_stability_10": round(shoulder_stability, 1),
        "neck_alignment_10": round(neck_alignment, 1),
        "upper_body_score_pct": overall_score,
    }

    feedback: List[str] = []
    # Symmetry check
    if symmetry_diff <= 15.0:
        feedback.append("\u2713 Upper body symmetry balanced")
    else:
        feedback.append(f"\u26a0 Left/right arm imbalance (diff: {symmetry_diff:.0f}\u00b0)")

    # Neck check
    if neck_angle < 20.0:
        feedback.append("\u2713 Neck neutral and aligned")
    else:
        feedback.append(f"\u26a0 Neutralize neck (tilt: {neck_angle:.0f}\u00b0)")

    # Wrist check
    left_offset = abs(features.get("left_wrist_offset", 0.0))
    right_offset = abs(features.get("right_wrist_offset", 0.0))
    if left_offset > 0.35 or right_offset > 0.35:
        feedback.append("\u26a0 Straighten wrist with forearm")

    return scores, feedback
