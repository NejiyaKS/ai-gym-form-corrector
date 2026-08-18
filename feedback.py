"""
feedback.py
============

Turns raw geometry (landmarks + joint angles) into the biomechanical
quality checks the spec calls for:

  - Squat depth classification (Partial / Parallel / Deep)
  - Knee alignment / valgus (inward collapse) detection
  - Leg symmetry (left vs. right knee angle comparison)
  - Foot placement / stance width (Narrow / Normal / Wide)
  - Torso inclination (forward lean)

...and assembles them into a single FeedbackResult containing both the
individual analysis values (for the overlay) and the human-readable
✓/⚠ messages (for live feedback).

This module is pure analysis — it does not draw anything on screen.
Rendering is main.py's job.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from config import (
    SQUAT_DEPTH_CONFIG,
    KNEE_ALIGNMENT_CONFIG,
    SYMMETRY_CONFIG,
    FOOT_PLACEMENT_CONFIG,
    TORSO_CONFIG,
    CALF_RAISE_CONFIG,
    GLUTE_BRIDGE_CONFIG,
    FEEDBACK_MESSAGES,
)
from angle_utils import (
    Point2D,
    euclidean_distance,
    horizontal_offset,
    midpoint,
    tilt_from_vertical,
    average,
)
from exercise_detector import JointAngles, ExerciseType, _heel_lift_ratio
from pose_detector import LowerBodyLandmarks


# ---------------------------------------------------------------------------
# Individual check results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SquatDepthResult:
    label: str            # "Partial Squat" / "Parallel Squat" / "Deep Squat"
    average_knee_angle: float


@dataclass(frozen=True)
class KneeAlignmentResult:
    left_collapsed: bool
    right_collapsed: bool

    @property
    def is_aligned(self) -> bool:
        return not (self.left_collapsed or self.right_collapsed)


@dataclass(frozen=True)
class SymmetryResult:
    knee_angle_diff: float
    is_balanced: bool


@dataclass(frozen=True)
class FootPlacementResult:
    label: str             # "Too Narrow" / "Normal" / "Too Wide"
    stance_ratio: float     # ankle distance / hip distance


@dataclass(frozen=True)
class TorsoResult:
    lean_angle: float
    is_leaning_too_far: bool


@dataclass
class FeedbackResult:
    """Aggregated output for a single frame, ready for overlay rendering."""
    depth: SquatDepthResult | None
    alignment: KneeAlignmentResult | None
    symmetry: SymmetryResult | None
    foot_placement: FootPlacementResult | None
    torso: TorsoResult | None
    heel_lifted: bool | None = None       # Calf Raise only
    hip_extended: bool | None = None      # Glute Bridge only
    messages: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def classify_squat_depth(angles: JointAngles) -> SquatDepthResult:
    """Classify squat depth from the current average knee angle.

    Smaller knee angle => deeper squat. Thresholds are configured in
    config.SQUAT_DEPTH_CONFIG.
    """
    cfg = SQUAT_DEPTH_CONFIG
    avg_knee_angle = average(angles.left_knee, angles.right_knee)

    if avg_knee_angle > cfg.partial_squat_min_angle:
        label = FEEDBACK_MESSAGES.squat_partial
    elif avg_knee_angle > cfg.parallel_squat_min_angle:
        label = FEEDBACK_MESSAGES.squat_parallel
    else:
        label = FEEDBACK_MESSAGES.squat_deep

    return SquatDepthResult(label=label, average_knee_angle=avg_knee_angle)


def check_knee_alignment(landmarks: LowerBodyLandmarks) -> KneeAlignmentResult | None:
    """Detect inward knee collapse (valgus) by comparing each knee's
    horizontal position to its corresponding ankle, normalised by hip
    width.

    A knee is "collapsed" if it has drifted inward (toward the body's
    midline) of its ankle by more than the configured ratio of hip
    width.
    """
    required = (
        landmarks.left_hip, landmarks.right_hip,
        landmarks.left_knee, landmarks.right_knee,
        landmarks.left_ankle, landmarks.right_ankle,
    )
    if any(point is None for point in required):
        return None

    cfg = KNEE_ALIGNMENT_CONFIG
    hip_width = euclidean_distance(landmarks.left_hip, landmarks.right_hip)
    if hip_width == 0.0:
        return None
    max_offset = cfg.max_inward_knee_offset_ratio * hip_width

    # Left knee collapses inward if it moves to the RIGHT of the left ankle
    # (i.e. toward the body's centreline) beyond the tolerance.
    left_offset = horizontal_offset(landmarks.left_ankle, landmarks.left_knee)
    left_collapsed = left_offset > max_offset

    # Right knee collapses inward if it moves to the LEFT of the right
    # ankle beyond the tolerance.
    right_offset = horizontal_offset(landmarks.right_ankle, landmarks.right_knee)
    right_collapsed = right_offset < -max_offset

    return KneeAlignmentResult(left_collapsed=left_collapsed, right_collapsed=right_collapsed)


def check_leg_symmetry(angles: JointAngles) -> SymmetryResult | None:
    """Compare left vs. right knee angle to catch uneven squats (e.g.
    shifting weight onto one leg).

    Returns None when only one leg was actually visible this frame
    (angles.single_leg_visible) — the "difference" would just be
    comparing the mirrored leg to itself, which is always zero and
    would misleadingly report "Balanced" rather than "not measurable".
    """
    if angles.single_leg_visible:
        return None
    diff = abs(angles.left_knee - angles.right_knee)
    is_balanced = diff <= SYMMETRY_CONFIG.max_knee_angle_diff
    return SymmetryResult(knee_angle_diff=diff, is_balanced=is_balanced)


def check_foot_placement(landmarks: LowerBodyLandmarks) -> FootPlacementResult | None:
    """Classify stance width as Narrow / Normal / Wide, using the ratio
    of ankle-to-ankle distance over hip-to-hip distance."""
    if landmarks.left_hip is None or landmarks.right_hip is None:
        return None
    if landmarks.left_ankle is None or landmarks.right_ankle is None:
        return None

    hip_width = euclidean_distance(landmarks.left_hip, landmarks.right_hip)
    if hip_width == 0.0:
        return None
    ankle_distance = euclidean_distance(landmarks.left_ankle, landmarks.right_ankle)
    ratio = ankle_distance / hip_width

    cfg = FOOT_PLACEMENT_CONFIG
    if ratio < cfg.narrow_stance_max_ratio:
        label = FEEDBACK_MESSAGES.stance_too_narrow
    elif ratio > cfg.wide_stance_min_ratio:
        label = FEEDBACK_MESSAGES.stance_too_wide
    else:
        label = FEEDBACK_MESSAGES.stance_normal

    return FootPlacementResult(label=label, stance_ratio=ratio)


def check_heel_lift(landmarks: LowerBodyLandmarks) -> bool | None:
    """For Calf Raise: whether the heel is currently lifted high enough
    to count as a good rep. Returns None if landmarks are insufficient."""
    ratio = _heel_lift_ratio(landmarks)
    if ratio is None:
        return None
    return ratio >= CALF_RAISE_CONFIG.heel_lift_ratio_threshold


def check_hip_extension(angles: JointAngles) -> bool | None:
    """For Glute Bridge: whether the hips are currently extended enough
    (near the top of the bridge) to count as good form."""
    avg_hip_angle = average(angles.left_hip, angles.right_hip)
    return avg_hip_angle >= GLUTE_BRIDGE_CONFIG.hip_up_angle_threshold


def check_torso_inclination(landmarks: LowerBodyLandmarks) -> TorsoResult | None:
    """Estimate forward lean using the shoulder-midpoint-to-hip-midpoint
    line's deviation from vertical."""
    required = (
        landmarks.left_shoulder, landmarks.right_shoulder,
        landmarks.left_hip, landmarks.right_hip,
    )
    if any(point is None for point in required):
        return None

    shoulder_mid = midpoint(landmarks.left_shoulder, landmarks.right_shoulder)
    hip_mid = midpoint(landmarks.left_hip, landmarks.right_hip)
    lean_angle = tilt_from_vertical(top=shoulder_mid, bottom=hip_mid)
    is_leaning_too_far = lean_angle > TORSO_CONFIG.max_forward_lean_angle

    return TorsoResult(lean_angle=lean_angle, is_leaning_too_far=is_leaning_too_far)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def assess_frame(
    landmarks: LowerBodyLandmarks,
    angles: JointAngles,
    exercise_type: ExerciseType,
) -> FeedbackResult:
    """Run every applicable check for the current frame and assemble the
    live feedback message list.

    Depth classification only applies meaningfully to squats; for
    lunges it is skipped (depth is not a defined concept in the spec
    for that exercise).
    """
    depth = classify_squat_depth(angles) if exercise_type is ExerciseType.SQUAT else None
    # Knee valgus checks are only meaningful for standing, weight-bearing
    # movements — skip for the floor-based Glute Bridge.
    alignment = (
        check_knee_alignment(landmarks)
        if exercise_type is not ExerciseType.GLUTE_BRIDGE else None
    )
    symmetry = check_leg_symmetry(angles)
    foot_placement = (
        check_foot_placement(landmarks)
        if exercise_type in (ExerciseType.SQUAT, ExerciseType.STANDING, ExerciseType.CALF_RAISE)
        else None
    )
    torso = check_torso_inclination(landmarks)
    heel_lifted = check_heel_lift(landmarks) if exercise_type is ExerciseType.CALF_RAISE else None
    hip_extended = check_hip_extension(angles) if exercise_type is ExerciseType.GLUTE_BRIDGE else None

    messages: list[str] = []

    if depth is not None:
        if depth.label == FEEDBACK_MESSAGES.squat_deep or depth.label == FEEDBACK_MESSAGES.squat_parallel:
            messages.append(f"\u2713 {FEEDBACK_MESSAGES.good_depth}")
        else:
            messages.append(f"\u26a0 {FEEDBACK_MESSAGES.go_lower}")

    if alignment is not None:
        if alignment.is_aligned:
            messages.append(f"\u2713 {FEEDBACK_MESSAGES.knees_aligned}")
        else:
            messages.append(f"\u26a0 {FEEDBACK_MESSAGES.knees_inward}")

    if symmetry is not None:
        if symmetry.is_balanced:
            messages.append(f"\u2713 {FEEDBACK_MESSAGES.balanced_legs}")
        else:
            messages.append(f"\u26a0 {FEEDBACK_MESSAGES.uneven_weight}")

    if torso is not None and torso.is_leaning_too_far:
        messages.append(f"\u26a0 {FEEDBACK_MESSAGES.lean_forward}")

    if heel_lifted is not None and not heel_lifted:
        messages.append(f"\u26a0 {FEEDBACK_MESSAGES.heel_not_lifted}")

    if hip_extended is not None and not hip_extended:
        messages.append(f"\u26a0 {FEEDBACK_MESSAGES.hips_not_extended}")

    if exercise_type is ExerciseType.WALL_SIT:
        messages.append(f"\u2713 {FEEDBACK_MESSAGES.hold_active}")

    return FeedbackResult(
        depth=depth,
        alignment=alignment,
        symmetry=symmetry,
        foot_placement=foot_placement,
        torso=torso,
        heel_lifted=heel_lifted,
        hip_extended=hip_extended,
        messages=messages,
    )
