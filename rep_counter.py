"""
rep_counter.py
===============

Contains two trackers:

  - RepCounter: a finite-state machine that converts a stream of
    per-frame joint angles into accurate repetition counts, for
    Squat, Lunge, Calf Raise, and Glute Bridge.
  - HoldTracker: a duration tracker for isometric exercises (Wall Sit)
    that don't have discrete reps, only "how long was the hold".

RepCounter state machine (per exercise instance):

    UP ----(drive value reaches the "engage" zone,
             held for min_frames_in_down_state)----> DOWN
    DOWN ----(drive value reaches the "release" zone)----> UP  [rep += 1]

The "hold for N frames" requirement on the way into DOWN is what
prevents a single noisy frame (e.g. a momentary tracking glitch) from
triggering a false engaged state and inflating the rep count. The rep
is only counted on the DOWN -> UP transition, i.e. once a full
engage-then-release cycle is confirmed — this guarantees no double
counting from bouncing near the peak of the movement.

Different exercises peak in different directions (a bent knee is a
LOW angle, a lifted heel is a HIGH ratio) — see _compute_drive() for
how each exercise's "engage" and "release" zones are defined.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto

import time

from config import (
    REP_COUNTER_CONFIG,
    WALL_SIT_CONFIG,
    HOLD_TRACKER_CONFIG,
    CALF_RAISE_CONFIG,
    GLUTE_BRIDGE_CONFIG,
)
from angle_utils import average
from exercise_detector import ExerciseType, JointAngles, _heel_lift_ratio
from pose_detector import LowerBodyLandmarks


class RepStage(Enum):
    UP = auto()
    DOWN = auto()


@dataclass
class RepCounter:
    """Tracks repetitions for a single exercise session.

    A new RepCounter should be instantiated whenever the detected
    exercise type changes, so counts don't bleed between exercises.
    """

    exercise_type: ExerciseType
    stage: RepStage = RepStage.UP
    rep_count: int = 0
    _consecutive_down_frames: int = field(default=0, init=False, repr=False)
    _last_drive_angle: float = field(default=180.0, init=False, repr=False)

    def update(self, angles: JointAngles, landmarks: LowerBodyLandmarks | None = None) -> int:
        """Feed one frame's data into the state machine.

        Args:
            angles: The current frame's computed joint angles.
            landmarks: Current frame's landmarks. Only required for
                exercises whose drive metric isn't a joint angle
                (currently: Calf Raise, which uses heel-lift ratio).

        Returns:
            The updated total rep count (also available via
            self.rep_count).
        """
        cfg = REP_COUNTER_CONFIG
        drive_value, peak_is_high, engage_threshold, release_threshold = (
            self._compute_drive(angles, landmarks)
        )

        # Denoise: ignore negligible frame-to-frame fluctuations.
        if abs(drive_value - self._last_drive_angle) < cfg.angle_noise_deadband:
            drive_value = self._last_drive_angle
        else:
            self._last_drive_angle = drive_value

        reached_engage = (
            drive_value >= engage_threshold if peak_is_high
            else drive_value <= engage_threshold
        )
        reached_release = (
            drive_value <= release_threshold if peak_is_high
            else drive_value >= release_threshold
        )

        if self.stage is RepStage.UP:
            if reached_engage:
                self._consecutive_down_frames += 1
                if self._consecutive_down_frames >= cfg.min_frames_in_down_state:
                    self.stage = RepStage.DOWN
            else:
                self._consecutive_down_frames = 0

        elif self.stage is RepStage.DOWN:
            if reached_release:
                self.stage = RepStage.UP
                self._consecutive_down_frames = 0
                self.rep_count += 1

        return self.rep_count

    def reset(self) -> None:
        """Reset the counter back to zero (e.g. user starts a new set)."""
        self.rep_count = 0
        self.stage = RepStage.UP
        self._consecutive_down_frames = 0
        self._last_drive_angle = 180.0

    def _compute_drive(
        self, angles: JointAngles, landmarks: LowerBodyLandmarks | None
    ) -> tuple[float, bool, float, float]:
        """Determine the metric driving the FSM for the current exercise.

        Different exercises peak in different directions:
          - Squat / Lunge: the "engaged" position is a LOW knee angle
            (bent knees), so peak_is_high=False.
          - Calf Raise / Glute Bridge: the "engaged" position is a HIGH
            value (heel lifted / hips extended), so peak_is_high=True.

        Returns:
            (drive_value, peak_is_high, engage_threshold, release_threshold)
        """
        rc_cfg = REP_COUNTER_CONFIG

        if self.exercise_type is ExerciseType.LUNGE:
            value = min(angles.left_knee, angles.right_knee)
            return value, False, rc_cfg.down_angle_threshold, rc_cfg.up_angle_threshold

        if self.exercise_type is ExerciseType.CALF_RAISE:
            ratio = _heel_lift_ratio(landmarks) if landmarks is not None else None
            value = ratio if ratio is not None else 0.0
            return (
                value, True,
                CALF_RAISE_CONFIG.heel_lift_ratio_threshold,
                CALF_RAISE_CONFIG.heel_lift_rest_ratio_threshold,
            )

        if self.exercise_type is ExerciseType.GLUTE_BRIDGE:
            value = average(angles.left_hip, angles.right_hip)
            return (
                value, True,
                GLUTE_BRIDGE_CONFIG.hip_up_angle_threshold,
                GLUTE_BRIDGE_CONFIG.hip_down_angle_threshold,
            )

        # Default: squat-style averaging (also covers SQUAT itself).
        value = average(angles.left_knee, angles.right_knee)
        return value, False, rc_cfg.down_angle_threshold, rc_cfg.up_angle_threshold


@dataclass
class HoldTracker:
    """Tracks an isometric hold (currently used for Wall Sit).

    Unlike RepCounter, this doesn't count discrete repetitions — it
    measures continuous time spent within the target angle zone,
    tolerating brief tracking jitter without resetting the timer.
    """

    is_holding: bool = False
    current_hold_seconds: float = 0.0
    best_hold_seconds: float = 0.0
    _hold_start_time: float | None = field(default=None, init=False, repr=False)
    _break_frame_count: int = field(default=0, init=False, repr=False)

    def update(self, angles: JointAngles) -> float:
        """Feed one frame's joint angles into the hold tracker.

        Args:
            angles: The current frame's computed joint angles.

        Returns:
            The current hold duration in seconds (0.0 if not holding).
        """
        cfg = WALL_SIT_CONFIG
        avg_knee_angle = average(angles.left_knee, angles.right_knee)
        avg_hip_angle = average(angles.left_hip, angles.right_hip)

        in_target_zone = (
            cfg.knee_angle_target_min <= avg_knee_angle <= cfg.knee_angle_target_max
            and cfg.hip_angle_target_min <= avg_hip_angle <= cfg.hip_angle_target_max
        )

        now = time.monotonic()

        if in_target_zone:
            self._break_frame_count = 0
            if not self.is_holding:
                self.is_holding = True
                self._hold_start_time = now
            self.current_hold_seconds = now - self._hold_start_time
            self.best_hold_seconds = max(self.best_hold_seconds, self.current_hold_seconds)
        else:
            if self.is_holding:
                self._break_frame_count += 1
                if self._break_frame_count > HOLD_TRACKER_CONFIG.max_break_frames:
                    # Too many consecutive frames outside the zone: hold broken.
                    self.is_holding = False
                    self._hold_start_time = None
                    self.current_hold_seconds = 0.0
                    self._break_frame_count = 0

        return self.current_hold_seconds

    def reset(self) -> None:
        """Reset the tracker (e.g. user starts a new hold attempt)."""
        self.is_holding = False
        self.current_hold_seconds = 0.0
        self.best_hold_seconds = 0.0
        self._hold_start_time = None
        self._break_frame_count = 0
