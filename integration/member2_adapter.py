"""
member2_adapter.py
==================

Integration adapter for Member 2 — Upper-Body Spatial Biomechanics.

Consumes shared MediaPipe Tasks API raw landmarks, runs compute_upper_body_features,
real-time upper-body rep tracking, and assess_upper_body_frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from member2.upper_body import (
    compute_upper_body_features,
    assess_upper_body_frame,
    draw_upper_body_skeleton,
)


@dataclass
class UpperBodyResult:
    """Standardized output structure for Member 2 upper-body analysis."""
    is_detected: bool
    features: Optional[Dict[str, float]]
    points: Optional[Dict[str, np.ndarray]]
    scores: Optional[Dict[str, float]]
    feedback_messages: List[str] = field(default_factory=list)
    exercise_name: str = "Upper Body"
    rep_count: int = 0
    stage: str = "-"


class UpperBodyModule:
    """Adapter wrapping Member 2's upper-body biomechanics pipeline."""

    def __init__(self) -> None:
        self.rep_count: int = 0
        self.rep_state: str = "start"
        self.exercise_name: str = "General Upper Body"
        self._elbow_angles_history: List[float] = []

    def process(self, raw_landmarks: Optional[List[Any]], width: int, height: int) -> UpperBodyResult:
        """Process raw landmarks for upper body features and form assessment.

        Parameters
        ----------
        raw_landmarks : Optional[List[NormalizedLandmark]]
            Raw 33 MediaPipe landmarks from the shared pose engine.
        width, height : int
            Video frame dimensions in pixels.

        Returns
        -------
        UpperBodyResult
        """
        if raw_landmarks is None or len(raw_landmarks) < 33:
            return UpperBodyResult(
                is_detected=False,
                features=None,
                points=None,
                scores=None,
                feedback_messages=["No upper body detected"],
                exercise_name=self.exercise_name,
                rep_count=self.rep_count,
                stage=self.rep_state,
            )

        try:
            features, pts = compute_upper_body_features(raw_landmarks, width, height)
            scores, feedback_msgs = assess_upper_body_frame(features)

            # Real-time upper body rep tracking & exercise estimation
            elbow_avg = (features["left_elbow_angle"] + features["right_elbow_angle"]) / 2.0
            self._elbow_angles_history.append(elbow_avg)
            if len(self._elbow_angles_history) > 60:
                self._elbow_angles_history.pop(0)

            # Exercise heuristic based on Member 2's notebook cell 31
            torso_angle = features["torso_angle"]
            if torso_angle > 45.0:
                self.exercise_name = "Push-up"
            elif (features["left_shoulder_angle"] + features["right_shoulder_angle"]) / 2.0 > 130.0:
                self.exercise_name = "Shoulder Press"
            else:
                self.exercise_name = "Bicep Curl / Upper Arm"

            # Rep counting state machine (Cell 31)
            if self.exercise_name == "Bicep Curl / Upper Arm":
                if self.rep_state in ("start", "extended") and elbow_avg < 65.0:
                    self.rep_state = "curled"
                elif self.rep_state == "curled" and elbow_avg > 150.0:
                    self.rep_state = "extended"
                    self.rep_count += 1
            else:
                # Push-up or Shoulder Press
                if self.rep_state in ("start", "up") and elbow_avg < 95.0:
                    self.rep_state = "down"
                elif self.rep_state == "down" and elbow_avg > 150.0:
                    self.rep_state = "up"
                    self.rep_count += 1

            return UpperBodyResult(
                is_detected=True,
                features=features,
                points=pts,
                scores=scores,
                feedback_messages=feedback_msgs,
                exercise_name=self.exercise_name,
                rep_count=self.rep_count,
                stage=self.rep_state.capitalize(),
            )

        except Exception as exc:
            # Graceful degradation on unexpected input
            return UpperBodyResult(
                is_detected=False,
                features=None,
                points=None,
                scores=None,
                feedback_messages=[f"Upper body tracking note: {exc}"],
                exercise_name=self.exercise_name,
                rep_count=self.rep_count,
                stage=self.rep_state,
            )

    def draw_skeleton(self, frame: np.ndarray, pts: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
        """Render upper body skeleton overlay."""
        if pts is not None:
            return draw_upper_body_skeleton(frame, pts)
        return frame

    def reset(self) -> None:
        """Reset upper body rep counters and states."""
        self.rep_count = 0
        self.rep_state = "start"
        self._elbow_angles_history.clear()
