"""
member1_adapter.py
==================

Integration adapter for Member 1 — Lower-Body Spatial Biomechanics.

Consumes shared MediaPipe Tasks API raw landmarks, extracts LowerBodyLandmarks
via PoseDetector._extract, runs exercise detection, rep/hold tracking,
and biomechanical form assessment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional
import numpy as np

from config import Landmark
from pose_detector import PoseDetector, LowerBodyLandmarks
from exercise_detector import (
    ExerciseType,
    JointAngles,
    compute_joint_angles,
    classify_exercise,
)
from rep_counter import RepCounter, HoldTracker
from feedback import assess_frame, FeedbackResult


_HOLD_BASED_EXERCISES = (ExerciseType.WALL_SIT,)


@dataclass
class LowerBodyResult:
    """Standardized output structure for Member 1 lower-body analysis."""
    is_detected: bool
    landmarks: Optional[LowerBodyLandmarks]
    angles: Optional[JointAngles]
    exercise_type: ExerciseType
    rep_count: Optional[int]
    hold_seconds: Optional[float]
    stage_label: str
    feedback: Optional[FeedbackResult]


class LowerBodyModule:
    """Adapter wrapping Member 1's lower-body analysis pipeline."""

    def __init__(self) -> None:
        self.active_exercise: ExerciseType = ExerciseType.UNKNOWN
        self.rep_counter: Optional[RepCounter] = None
        self.hold_tracker: Optional[HoldTracker] = None

    def process(self, raw_landmarks: Optional[List[Any]]) -> LowerBodyResult:
        """Process a single frame's raw landmarks from the shared pose engine.

        Parameters
        ----------
        raw_landmarks : Optional[List[NormalizedLandmark]]
            Raw 33 MediaPipe landmarks or None if no pose detected.

        Returns
        -------
        LowerBodyResult
        """
        if raw_landmarks is None:
            return LowerBodyResult(
                is_detected=False,
                landmarks=None,
                angles=None,
                exercise_type=ExerciseType.UNKNOWN,
                rep_count=self.rep_counter.rep_count if self.rep_counter else None,
                hold_seconds=self.hold_tracker.current_hold_seconds if self.hold_tracker else None,
                stage_label="-",
                feedback=None,
            )

        # Convert raw landmarks to Member 1's LowerBodyLandmarks using the existing static method
        lb_landmarks = LowerBodyLandmarks(
            left_shoulder=PoseDetector._extract(raw_landmarks, Landmark.LEFT_SHOULDER),
            right_shoulder=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_SHOULDER),
            left_hip=PoseDetector._extract(raw_landmarks, Landmark.LEFT_HIP),
            right_hip=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_HIP),
            left_knee=PoseDetector._extract(raw_landmarks, Landmark.LEFT_KNEE),
            right_knee=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_KNEE),
            left_ankle=PoseDetector._extract(raw_landmarks, Landmark.LEFT_ANKLE),
            right_ankle=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_ANKLE),
            left_heel=PoseDetector._extract(raw_landmarks, Landmark.LEFT_HEEL),
            right_heel=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_HEEL),
            left_foot_index=PoseDetector._extract(raw_landmarks, Landmark.LEFT_FOOT_INDEX),
            right_foot_index=PoseDetector._extract(raw_landmarks, Landmark.RIGHT_FOOT_INDEX),
        )

        angles: Optional[JointAngles] = None
        exercise_type: ExerciseType = ExerciseType.UNKNOWN
        feedback: Optional[FeedbackResult] = None
        rep_count: Optional[int] = None
        hold_seconds: Optional[float] = None
        stage_label: str = "-"

        if lb_landmarks.is_complete():
            angles = compute_joint_angles(lb_landmarks)

            if angles is not None:
                exercise_type = classify_exercise(lb_landmarks, angles)

                # Maintain tracker continuity or switch if exercise changes
                if exercise_type != self.active_exercise:
                    self.active_exercise = exercise_type
                    if exercise_type in _HOLD_BASED_EXERCISES:
                        self.hold_tracker = HoldTracker()
                        self.rep_counter = None
                    elif exercise_type in (
                        ExerciseType.SQUAT,
                        ExerciseType.LUNGE,
                        ExerciseType.CALF_RAISE,
                        ExerciseType.GLUTE_BRIDGE,
                    ):
                        self.rep_counter = RepCounter(exercise_type=exercise_type)
                        self.hold_tracker = None
                    else:
                        self.rep_counter = None
                        self.hold_tracker = None

                if self.rep_counter is not None:
                    rep_count = self.rep_counter.update(angles, lb_landmarks)
                    stage_label = self.rep_counter.stage.name
                elif self.hold_tracker is not None:
                    hold_seconds = self.hold_tracker.update(angles)
                    stage_label = "Holding" if self.hold_tracker.is_holding else "Not in position"

                feedback = assess_frame(lb_landmarks, angles, exercise_type)

        return LowerBodyResult(
            is_detected=True,
            landmarks=lb_landmarks,
            angles=angles,
            exercise_type=exercise_type,
            rep_count=rep_count,
            hold_seconds=hold_seconds,
            stage_label=stage_label,
            feedback=feedback,
        )

    def reset(self) -> None:
        """Reset internal rep counters and hold timers."""
        if self.rep_counter is not None:
            self.rep_counter.reset()
        if self.hold_tracker is not None:
            self.hold_tracker.reset()
        self.active_exercise = ExerciseType.UNKNOWN
