"""
temporal_analytics.py
=====================

Temporal Pose Analytics module — Member 3's core algorithms.

Contains feature extraction, Range of Motion (ROM), bilateral symmetry,
postural stability, movement smoothness, fatigue detection via regression,
rep consistency, and composite quality scoring.

Extracted directly from AI_Gym_Form_Corrector_Temporal_Pose_Analytics.ipynb.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD: float = 0.5
SMOOTHNESS_WINDOW: int = 5

QUALITY_WEIGHTS: Dict[str, float] = {
    "rom": 0.30,
    "symmetry": 0.20,
    "stability": 0.20,
    "smoothness": 0.15,
    "consistency": 0.15,
}

LANDMARK_INDICES: Dict[str, int] = {
    "LEFT_SHOULDER": 11,
    "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13,
    "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15,
    "RIGHT_WRIST": 16,
    "LEFT_HIP": 23,
    "RIGHT_HIP": 24,
    "LEFT_KNEE": 25,
    "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27,
    "RIGHT_ANKLE": 28,
}


# ---------------------------------------------------------------------------
# Geometric & Signal Primitives
# ---------------------------------------------------------------------------

def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculate the angle (in degrees) at vertex `b`, formed by points a-b-c.

    Parameters
    ----------
    a : np.ndarray, shape (2,) or (3,)
        Coordinates of the first point.
    b : np.ndarray, shape (2,) or (3,)
        Coordinates of the vertex point, where the angle is measured.
    c : np.ndarray, shape (2,) or (3,)
        Coordinates of the third point.

    Returns
    -------
    float
        The angle at vertex `b`, in degrees, in the range [0, 180].
    """
    a, b, c = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64)
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 0.0  # Degenerate case: coincident landmarks

    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle_rad = np.arccos(cosine_angle)
    return float(np.degrees(angle_rad))


def calculate_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Compute the Euclidean distance between two points."""
    p1, p2 = np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64)
    return float(np.linalg.norm(p1 - p2))


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Apply a centred moving-average filter to a 1-D signal."""
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or len(values) == 0:
        return values.copy()
    window = min(window, len(values))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def normalize_score(value: float, min_val: float, max_val: float, invert: bool = False) -> float:
    """Linearly rescale a raw metric value onto a common 0-100 quality scale."""
    if max_val == min_val:
        return 100.0
    score = 100.0 * (value - min_val) / (max_val - min_val)
    score = float(np.clip(score, 0.0, 100.0))
    return (100.0 - score) if invert else score


def calculate_center(points: List[np.ndarray]) -> np.ndarray:
    """Compute the arithmetic mean (centroid) of a list of landmark coordinates."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in points], axis=0)
    return stacked.mean(axis=0)


def landmark_xy(frame_landmarks: Dict[str, Tuple[float, float, float, float]], joint: str) -> np.ndarray:
    """Extract the (x, y) coordinate of a single joint from a frame's landmark dict."""
    x, y, _, _ = frame_landmarks[joint]
    return np.array([x, y], dtype=np.float64)


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

def extract_features(pose_history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a pose_history sequence into a time-series DataFrame of
    biomechanical joint angles.

    Returns DataFrame with columns:
        ['frame_idx', 'timestamp',
         'left_knee_angle', 'right_knee_angle',
         'left_hip_angle', 'right_hip_angle',
         'left_shoulder_angle', 'right_shoulder_angle',
         'torso_angle',
         'hip_center_x', 'hip_center_y',
         'shoulder_center_x', 'shoulder_center_y']
    """
    rows: List[Dict[str, float]] = []

    for frame in pose_history:
        lm = frame["landmarks"]

        left_knee = calculate_angle(landmark_xy(lm, "LEFT_HIP"), landmark_xy(lm, "LEFT_KNEE"), landmark_xy(lm, "LEFT_ANKLE"))
        right_knee = calculate_angle(landmark_xy(lm, "RIGHT_HIP"), landmark_xy(lm, "RIGHT_KNEE"), landmark_xy(lm, "RIGHT_ANKLE"))

        left_hip = calculate_angle(landmark_xy(lm, "LEFT_SHOULDER"), landmark_xy(lm, "LEFT_HIP"), landmark_xy(lm, "LEFT_KNEE"))
        right_hip = calculate_angle(landmark_xy(lm, "RIGHT_SHOULDER"), landmark_xy(lm, "RIGHT_HIP"), landmark_xy(lm, "RIGHT_KNEE"))

        left_shoulder = calculate_angle(landmark_xy(lm, "LEFT_ELBOW"), landmark_xy(lm, "LEFT_SHOULDER"), landmark_xy(lm, "LEFT_HIP"))
        right_shoulder = calculate_angle(landmark_xy(lm, "RIGHT_ELBOW"), landmark_xy(lm, "RIGHT_SHOULDER"), landmark_xy(lm, "RIGHT_HIP"))

        hip_center = calculate_center([landmark_xy(lm, "LEFT_HIP"), landmark_xy(lm, "RIGHT_HIP")])
        shoulder_center = calculate_center([landmark_xy(lm, "LEFT_SHOULDER"), landmark_xy(lm, "RIGHT_SHOULDER")])

        # Torso angle relative to vertical: use a synthetic point directly
        # above the hip-centre as the vertical reference for calculate_angle.
        vertical_reference = hip_center + np.array([0.0, -0.1])
        torso_angle = calculate_angle(vertical_reference, hip_center, shoulder_center)

        rows.append({
            "frame_idx": frame["frame_idx"],
            "timestamp": frame["timestamp"],
            "left_knee_angle": left_knee,
            "right_knee_angle": right_knee,
            "left_hip_angle": left_hip,
            "right_hip_angle": right_hip,
            "left_shoulder_angle": left_shoulder,
            "right_shoulder_angle": right_shoulder,
            "torso_angle": torso_angle,
            "hip_center_x": hip_center[0],
            "hip_center_y": hip_center[1],
            "shoulder_center_x": shoulder_center[0],
            "shoulder_center_y": shoulder_center[1],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metric Calculators
# ---------------------------------------------------------------------------

def calculate_rom(angle_series: np.ndarray) -> Dict[str, float]:
    """Compute Range of Motion (max - min angle) across a joint-angle signal."""
    angle_series = np.asarray(angle_series, dtype=np.float64)
    if len(angle_series) == 0:
        return {"max_angle": 0.0, "min_angle": 0.0, "rom": 0.0}
    max_angle = float(np.max(angle_series))
    min_angle = float(np.min(angle_series))
    return {"max_angle": max_angle, "min_angle": min_angle, "rom": max_angle - min_angle}


def calculate_symmetry(left_series: np.ndarray, right_series: np.ndarray, max_expected_diff: float = 30.0) -> Dict[str, float]:
    """Compare left- and right-side joint-angle time series to quantify
    bilateral movement symmetry."""
    left_series = np.asarray(left_series, dtype=np.float64)
    right_series = np.asarray(right_series, dtype=np.float64)
    if len(left_series) == 0 or len(right_series) == 0:
        return {"average_difference": 0.0, "maximum_difference": 0.0, "symmetry_score": 100.0}
    diff = np.abs(left_series - right_series)

    average_difference = float(np.mean(diff))
    maximum_difference = float(np.max(diff))
    symmetry_score = normalize_score(average_difference, 0.0, max_expected_diff, invert=True)

    return {
        "average_difference": average_difference,
        "maximum_difference": maximum_difference,
        "symmetry_score": symmetry_score,
    }


def calculate_stability(center_x: np.ndarray, center_y: np.ndarray, max_expected_sway: float = 0.08) -> Dict[str, float]:
    """Quantify postural stability from the frame-to-frame trajectory of a body
    reference point (e.g. hip-centre or shoulder-centre)."""
    center_x = np.asarray(center_x, dtype=np.float64)
    center_y = np.asarray(center_y, dtype=np.float64)

    sway_values = []
    for t in range(1, len(center_x)):
        prev_point = np.array([center_x[t - 1], center_y[t - 1]])
        curr_point = np.array([center_x[t], center_y[t]])
        sway_values.append(calculate_distance(prev_point, curr_point))

    sway_values = np.asarray(sway_values, dtype=np.float64)
    average_sway = float(np.mean(sway_values)) if len(sway_values) else 0.0
    max_sway = float(np.max(sway_values)) if len(sway_values) else 0.0
    stability_score = normalize_score(average_sway, 0.0, max_expected_sway, invert=True)

    return {"average_sway": average_sway, "max_sway": max_sway, "stability_score": stability_score}


def calculate_smoothness(angle_series: np.ndarray, window: int = SMOOTHNESS_WINDOW, max_expected_variance: float = 25.0) -> Dict[str, Any]:
    """Quantify the smoothness of a joint-angle trajectory."""
    angle_series = np.asarray(angle_series, dtype=np.float64)
    if len(angle_series) < 3:
        return {
            "velocity": np.array([]),
            "acceleration": np.array([]),
            "acceleration_variance": 0.0,
            "smoothness_score": 100.0,
        }

    smoothed = moving_average(angle_series, window)
    velocity = np.diff(smoothed)
    acceleration = np.diff(velocity)

    acceleration_variance = float(np.var(acceleration)) if len(acceleration) else 0.0
    smoothness_score = normalize_score(acceleration_variance, 0.0, max_expected_variance, invert=True)

    return {
        "velocity": velocity,
        "acceleration": acceleration,
        "acceleration_variance": acceleration_variance,
        "smoothness_score": smoothness_score,
    }


def segment_repetitions(angle_series: np.ndarray, prominence: float = 5.0) -> List[Tuple[int, int]]:
    """Segment a joint-angle time series into individual repetitions by finding
    the 'bottom' (minimum-angle) frame of each rep."""
    if len(angle_series) < 2:
        return [(0, max(0, len(angle_series) - 1))]

    inverted = -angle_series
    troughs, _ = find_peaks(inverted, prominence=prominence)

    if len(troughs) < 2:
        return [(0, len(angle_series) - 1)]

    segments = []
    boundaries = [0] + list(troughs) + [len(angle_series) - 1]
    for i in range(len(boundaries) - 1):
        segments.append((boundaries[i], boundaries[i + 1]))
    return segments


def detect_fatigue(angle_series: np.ndarray) -> Dict[str, Any]:
    """Estimate fatigue by regressing per-repetition Range of Motion against
    repetition index."""
    if len(angle_series) < 2:
        return {
            "rep_roms": [],
            "slope": 0.0,
            "intercept": 0.0,
            "r_value": 0.0,
            "fatigue_level": "Low",
        }

    segments = segment_repetitions(angle_series)
    rep_roms = [calculate_rom(angle_series[start:end + 1])["rom"] for start, end in segments]
    rep_indices = np.arange(len(rep_roms))

    if len(rep_roms) >= 2:
        slope, intercept, r_value, _, _ = stats.linregress(rep_indices, rep_roms)
    else:
        slope, intercept, r_value = 0.0, rep_roms[0] if rep_roms else 0.0, 0.0

    if slope <= -1.5:
        fatigue_level = "High"
    elif slope <= -0.3:
        fatigue_level = "Medium"
    else:
        fatigue_level = "Low"

    return {
        "rep_roms": rep_roms,
        "slope": float(slope),
        "intercept": float(intercept),
        "r_value": float(r_value),
        "fatigue_level": fatigue_level,
    }


def calculate_consistency(rep_values: List[float], max_expected_std: float = 15.0) -> Dict[str, float]:
    """Quantify rep-to-rep consistency of a per-repetition metric."""
    values = np.asarray(rep_values, dtype=np.float64)
    if len(values) == 0:
        return {"std_deviation": 0.0, "average_deviation": 0.0, "consistency_score": 100.0}

    mean_value = float(np.mean(values))
    std_deviation = float(np.std(values))
    average_deviation = float(np.mean(np.abs(values - mean_value)))
    consistency_score = normalize_score(std_deviation, 0.0, max_expected_std, invert=True)

    return {
        "std_deviation": std_deviation,
        "average_deviation": average_deviation,
        "consistency_score": consistency_score,
    }


def calculate_quality(
    rom_degrees: float,
    symmetry_score: float,
    stability_score: float,
    smoothness_score: float,
    consistency_score: float,
    weights: Dict[str, float] = QUALITY_WEIGHTS,
    target_rom_degrees: float = 90.0,
) -> Dict[str, float]:
    """Fuse independent temporal sub-scores into a single weighted Quality Score."""
    rom_score = normalize_score(rom_degrees, 0.0, target_rom_degrees)

    quality_score = (
        weights["rom"] * rom_score
        + weights["symmetry"] * symmetry_score
        + weights["stability"] * stability_score
        + weights["smoothness"] * smoothness_score
        + weights["consistency"] * consistency_score
    )

    return {
        "rom_score": rom_score,
        "symmetry_score": symmetry_score,
        "stability_score": stability_score,
        "smoothness_score": smoothness_score,
        "consistency_score": consistency_score,
        "quality_score": float(quality_score),
    }


def generate_report(
    rom_result: Dict[str, float],
    symmetry_result: Dict[str, float],
    stability_score: float,
    smoothness_result: Dict[str, Any],
    fatigue_result: Dict[str, Any],
    consistency_result: Dict[str, float],
    quality_result: Dict[str, float],
) -> Dict[str, Any]:
    """Assemble every computed temporal metric into a single structured report."""
    return {
        "rom": {
            "max_angle": round(rom_result["max_angle"], 2),
            "min_angle": round(rom_result["min_angle"], 2),
            "range_of_motion": round(rom_result["rom"], 2),
        },
        "symmetry_score": round(symmetry_result["symmetry_score"], 2),
        "stability_score": round(stability_score, 2),
        "smoothness_score": round(smoothness_result["smoothness_score"], 2),
        "fatigue_level": fatigue_result["fatigue_level"],
        "consistency_score": round(consistency_result["consistency_score"], 2),
        "quality_score": round(quality_result["quality_score"], 2),
    }


# ---------------------------------------------------------------------------
# PoseAnalytics Class
# ---------------------------------------------------------------------------

class PoseAnalytics:
    """Reusable Temporal Pose Analytics engine — Member 3's integration surface.

    Parameters
    ----------
    pose_history : List[Dict[str, Any]]
        A sequence of per-frame landmark dictionaries:
        each entry is {"frame_idx": int, "timestamp": float, "landmarks": {joint_name: (x,y,z,vis)}}.
    quality_weights : Dict[str, float], optional
        Overrides QUALITY_WEIGHTS if a different weighting scheme is needed.
    target_rom_degrees : float, optional
        ROM (degrees) considered a "perfect" full-depth repetition.
    """

    def __init__(
        self,
        pose_history: List[Dict[str, Any]],
        quality_weights: Optional[Dict[str, float]] = None,
        target_rom_degrees: float = 90.0,
    ) -> None:
        if not pose_history:
            raise ValueError("pose_history must contain at least one frame.")

        self.pose_history = pose_history
        self.quality_weights = quality_weights or QUALITY_WEIGHTS
        self.target_rom_degrees = target_rom_degrees

        # Cached, lazily-populated results.
        self._features_df: Optional[pd.DataFrame] = None
        self._rom_result: Optional[Dict[str, float]] = None
        self._symmetry_result: Optional[Dict[str, float]] = None
        self._stability_score: Optional[float] = None
        self._smoothness_result: Optional[Dict[str, Any]] = None
        self._fatigue_result: Optional[Dict[str, Any]] = None
        self._consistency_result: Optional[Dict[str, float]] = None
        self._quality_result: Optional[Dict[str, float]] = None

    def extract_features(self) -> pd.DataFrame:
        """Extract the joint-angle time series."""
        if self._features_df is None:
            self._features_df = extract_features(self.pose_history)
        return self._features_df

    def _avg_knee_angle(self) -> np.ndarray:
        df = self.extract_features()
        return ((df["left_knee_angle"] + df["right_knee_angle"]) / 2.0).to_numpy()

    def calculate_rom(self) -> Dict[str, float]:
        """Range of Motion of the averaged knee angle."""
        if self._rom_result is None:
            self._rom_result = calculate_rom(self._avg_knee_angle())
        return self._rom_result

    def calculate_symmetry(self) -> Dict[str, float]:
        """Left/right knee symmetry."""
        if self._symmetry_result is None:
            df = self.extract_features()
            self._symmetry_result = calculate_symmetry(
                df["left_knee_angle"].to_numpy(), df["right_knee_angle"].to_numpy()
            )
        return self._symmetry_result

    def calculate_stability(self) -> float:
        """Combined hip/shoulder-centre stability score."""
        if self._stability_score is None:
            df = self.extract_features()
            hip = calculate_stability(df["hip_center_x"].to_numpy(), df["hip_center_y"].to_numpy())
            shoulder = calculate_stability(df["shoulder_center_x"].to_numpy(), df["shoulder_center_y"].to_numpy())
            self._stability_score = float(np.mean([hip["stability_score"], shoulder["stability_score"]]))
        return self._stability_score

    def calculate_smoothness(self) -> Dict[str, Any]:
        """Velocity/acceleration-based smoothness score."""
        if self._smoothness_result is None:
            self._smoothness_result = calculate_smoothness(self._avg_knee_angle(), window=SMOOTHNESS_WINDOW)
        return self._smoothness_result

    def detect_fatigue(self) -> Dict[str, Any]:
        """Per-repetition ROM regression -> fatigue level."""
        if self._fatigue_result is None:
            smoothed = moving_average(self._avg_knee_angle(), SMOOTHNESS_WINDOW)
            self._fatigue_result = detect_fatigue(smoothed)
        return self._fatigue_result

    def calculate_consistency(self) -> Dict[str, float]:
        """Rep-to-rep ROM consistency."""
        if self._consistency_result is None:
            fatigue = self.detect_fatigue()
            self._consistency_result = calculate_consistency(fatigue["rep_roms"])
        return self._consistency_result

    def calculate_quality(self) -> Dict[str, float]:
        """Weighted fusion of all sub-scores into one Quality Score."""
        if self._quality_result is None:
            self._quality_result = calculate_quality(
                rom_degrees=self.calculate_rom()["rom"],
                symmetry_score=self.calculate_symmetry()["symmetry_score"],
                stability_score=self.calculate_stability(),
                smoothness_score=self.calculate_smoothness()["smoothness_score"],
                consistency_score=self.calculate_consistency()["consistency_score"],
                weights=self.quality_weights,
                target_rom_degrees=self.target_rom_degrees,
            )
        return self._quality_result

    def generate_report(self) -> Dict[str, Any]:
        """Assemble the full structured JSON-ready report."""
        return generate_report(
            rom_result=self.calculate_rom(),
            symmetry_result=self.calculate_symmetry(),
            stability_score=self.calculate_stability(),
            smoothness_result=self.calculate_smoothness(),
            fatigue_result=self.detect_fatigue(),
            consistency_result=self.calculate_consistency(),
            quality_result=self.calculate_quality(),
        )
