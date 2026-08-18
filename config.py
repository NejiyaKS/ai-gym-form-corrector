"""
config.py
=========

Central configuration for Module 1 — Lower Body Vision Analysis.

Every threshold, index, and tunable value used across the module lives
here so that no other file contains a "magic number". If you need to
tune the system for a different camera angle, body type, or exercise
style, this is the only file you should have to touch.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Final


# ---------------------------------------------------------------------------
# MediaPipe Pose landmark indices (subset relevant to Module 1)
# ---------------------------------------------------------------------------
# MediaPipe's PoseLandmark enum has 33 points. We only care about the lower
# body (plus shoulders/hips for torso inclination), so we map the exact
# indices we need instead of importing the full enum everywhere.

class Landmark:
    """MediaPipe Pose landmark indices used by this module."""

    LEFT_SHOULDER: Final[int] = 11
    RIGHT_SHOULDER: Final[int] = 12
    LEFT_HIP: Final[int] = 23
    RIGHT_HIP: Final[int] = 24
    LEFT_KNEE: Final[int] = 25
    RIGHT_KNEE: Final[int] = 26
    LEFT_ANKLE: Final[int] = 27
    RIGHT_ANKLE: Final[int] = 28
    LEFT_HEEL: Final[int] = 29
    RIGHT_HEEL: Final[int] = 30
    LEFT_FOOT_INDEX: Final[int] = 31
    RIGHT_FOOT_INDEX: Final[int] = 32


# ---------------------------------------------------------------------------
# MediaPipe Pose model configuration (new Tasks API — mp.solutions is
# deprecated/removed in current MediaPipe releases, so this module uses
# mediapipe.tasks.python.vision.PoseLandmarker instead of the old
# mp.solutions.pose API)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PoseModelConfig:
    # Local path where the .task model file is stored once downloaded.
    model_path: str = "models/pose_landmarker_lite.task"
    # Official Google-hosted model download URL (auto-downloaded on first
    # run if model_path doesn't exist). "lite" = fastest, "full"/"heavy"
    # trade speed for accuracy — see README for how to switch.
    model_download_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
    num_poses: int = 1
    min_pose_detection_confidence: float = 0.6
    min_pose_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    # Landmarks are gated on PRESENCE (is this joint within the camera
    # frame at all?) rather than VISIBILITY (is it unoccluded?). In a
    # side-view video, the leg closer to the camera partially blocks the
    # far leg, which tanks that leg's visibility score even though
    # MediaPipe still estimates its position reasonably well from
    # learned body priors. Gating on presence keeps those estimates
    # instead of discarding them; a lower threshold than a strict
    # "fully unoccluded" check is appropriate here.
    presence_threshold: float = 0.3


POSE_MODEL_CONFIG: Final[PoseModelConfig] = PoseModelConfig()


# ---------------------------------------------------------------------------
# Camera / video source configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraConfig:
    device_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    flip_horizontal: bool = True       # mirror view feels natural for a live webcam


CAMERA_CONFIG: Final[CameraConfig] = CameraConfig()


# ---------------------------------------------------------------------------
# Exercise detection thresholds
# ---------------------------------------------------------------------------
# These angle ranges decide whether the user is currently doing a squat
# or a lunge, based on knee angle patterns and stance width.

@dataclass(frozen=True)
class ExerciseDetectionConfig:
    # A squat has both knees bending roughly together.
    squat_knee_angle_symmetry_max_diff: float = 25.0   # degrees

    # A lunge has one knee much more bent than the other, and one leg
    # extended far behind/in front of the other (large ankle separation
    # along the depth/forward axis).
    lunge_knee_angle_min_diff: float = 35.0             # degrees
    lunge_min_stance_length_ratio: float = 1.3          # vs. hip width

    # Angle below which we consider the person "standing" (not exercising).
    standing_knee_angle_min: float = 160.0


EXERCISE_DETECTION_CONFIG: Final[ExerciseDetectionConfig] = ExerciseDetectionConfig()


@dataclass(frozen=True)
class CalfRaiseConfig:
    """Standing, ankle-dominant movement: knees stay nearly straight,
    heel lifts off the ground."""
    knee_angle_min_for_standing: float = 160.0  # must be standing, not squatting
    # Heel lift is measured as (foot_index.y - heel.y), normalised by
    # shin length (knee-to-ankle distance) so it works at any camera
    # distance. Larger value = heel lifted higher off the ground.
    heel_lift_ratio_threshold: float = 0.12
    # Below this ratio, the heel is considered back down / resting.
    heel_lift_rest_ratio_threshold: float = 0.03


CALF_RAISE_CONFIG: Final[CalfRaiseConfig] = CalfRaiseConfig()


@dataclass(frozen=True)
class GluteBridgeConfig:
    """Floor-based hip-hinge movement: knees stay bent throughout, hip
    angle opens and closes as the hips lift."""
    knee_angle_max: float = 140.0   # knees must stay bent (rules out squat/standing)
    hip_up_angle_threshold: float = 155.0    # hips fully extended at top
    hip_down_angle_threshold: float = 110.0  # hips lowered at bottom
    # Torso (shoulder-to-hip line) must be closer to horizontal than
    # vertical to confirm the person is lying down, not standing/squatting.
    # This is the primary signal that separates Glute Bridge from a squat
    # where the torso happens to stay upright.
    min_torso_tilt_from_vertical: float = 55.0


GLUTE_BRIDGE_CONFIG: Final[GluteBridgeConfig] = GluteBridgeConfig()


@dataclass(frozen=True)
class WallSitConfig:
    """Isometric hold: knee AND hip angle both held near 90 degrees,
    with minimal movement, for a sustained duration."""
    knee_angle_target_min: float = 75.0
    knee_angle_target_max: float = 105.0
    hip_angle_target_min: float = 75.0
    hip_angle_target_max: float = 105.0
    min_valid_hold_seconds: float = 1.0   # below this, don't count as a "hold"


WALL_SIT_CONFIG: Final[WallSitConfig] = WallSitConfig()


@dataclass(frozen=True)
class HoldTrackerConfig:
    """Generic isometric-hold timing config (used by Wall Sit)."""
    max_break_frames: int = 10   # frames allowed to briefly leave the target
    # zone (tracking jitter) before the hold is considered broken


HOLD_TRACKER_CONFIG: Final[HoldTrackerConfig] = HoldTrackerConfig()


# ---------------------------------------------------------------------------
# Rep counting thresholds (finite-state machine)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RepCounterConfig:
    # State transitions are driven by the *average* knee angle.
    up_angle_threshold: float = 160.0     # angle above this = "up" position
    down_angle_threshold: float = 100.0   # angle below this = "down" position

    # Require the rep to hold near the bottom briefly to avoid counting
    # small bounces/noise as valid reps.
    min_frames_in_down_state: int = 3

    # Ignore angle deltas smaller than this frame-to-frame (denoise).
    angle_noise_deadband: float = 2.0


REP_COUNTER_CONFIG: Final[RepCounterConfig] = RepCounterConfig()


# ---------------------------------------------------------------------------
# Squat depth classification thresholds
# ---------------------------------------------------------------------------
# Based on the *minimum* knee angle reached during a rep (smaller angle =
# deeper squat).

@dataclass(frozen=True)
class SquatDepthConfig:
    partial_squat_min_angle: float = 120.0   # angle > this => Partial
    parallel_squat_min_angle: float = 90.0   # 90-120       => Parallel
    # anything <= parallel_squat_min_angle    => Deep


SQUAT_DEPTH_CONFIG: Final[SquatDepthConfig] = SquatDepthConfig()


# ---------------------------------------------------------------------------
# Knee alignment (valgus collapse) thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KneeAlignmentConfig:
    # Horizontal (x-axis) distance, normalised to hip width, that the knee
    # is allowed to drift inward of the ankle before we flag collapse.
    max_inward_knee_offset_ratio: float = 0.15


KNEE_ALIGNMENT_CONFIG: Final[KneeAlignmentConfig] = KneeAlignmentConfig()


# ---------------------------------------------------------------------------
# Leg symmetry thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymmetryConfig:
    max_knee_angle_diff: float = 15.0   # degrees, above this => "Uneven squat"


SYMMETRY_CONFIG: Final[SymmetryConfig] = SymmetryConfig()


# ---------------------------------------------------------------------------
# Foot placement (stance width) thresholds
# ---------------------------------------------------------------------------
# Expressed as a ratio of (ankle-to-ankle distance) / (hip-to-hip distance).

@dataclass(frozen=True)
class FootPlacementConfig:
    narrow_stance_max_ratio: float = 0.9
    wide_stance_min_ratio: float = 1.6
    # between narrow_stance_max_ratio and wide_stance_min_ratio => "Normal"


FOOT_PLACEMENT_CONFIG: Final[FootPlacementConfig] = FootPlacementConfig()


# ---------------------------------------------------------------------------
# Torso inclination thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TorsoConfig:
    # Angle of the torso line (hip->shoulder) from vertical, in degrees.
    max_forward_lean_angle: float = 45.0


TORSO_CONFIG: Final[TorsoConfig] = TorsoConfig()


# ---------------------------------------------------------------------------
# Overlay / UI display configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DisplayConfig:
    font_scale: float = 0.7
    font_thickness: int = 2
    line_height_px: int = 30
    text_color_bgr: tuple[int, int, int] = (255, 255, 255)
    warning_color_bgr: tuple[int, int, int] = (0, 0, 255)
    success_color_bgr: tuple[int, int, int] = (0, 200, 0)
    skeleton_color_bgr: tuple[int, int, int] = (0, 255, 255)
    overlay_panel_alpha: float = 0.4
    fps_smoothing_factor: float = 0.9   # exponential moving average weight


DISPLAY_CONFIG: Final[DisplayConfig] = DisplayConfig()


# ---------------------------------------------------------------------------
# Feedback message strings (kept centralised for easy localisation/reuse)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeedbackMessages:
    good_depth: str = "Good Depth"
    knees_aligned: str = "Knees Aligned"
    balanced_legs: str = "Balanced Legs"

    go_lower: str = "Go Lower"
    knees_inward: str = "Knees Inward"
    uneven_weight: str = "Uneven Weight Distribution"
    lean_forward: str = "Lean Forward"

    knees_collapsing: str = "Knees collapsing inward."
    uneven_squat: str = "Uneven squat detected."
    leaning_forward: str = "Leaning too far forward"

    stance_too_narrow: str = "Too Narrow"
    stance_normal: str = "Normal"
    stance_too_wide: str = "Too Wide"

    squat_partial: str = "Partial Squat"
    squat_parallel: str = "Parallel Squat"
    squat_deep: str = "Deep Squat"

    hold_active: str = "Hold Steady"
    hold_broken: str = "Adjust Position"
    heel_not_lifted: str = "Lift Heels Higher"
    hips_not_extended: str = "Extend Hips Fully"


FEEDBACK_MESSAGES: Final[FeedbackMessages] = FeedbackMessages()
