"""
exercise_detector.py
=====================

Classifies which exercise (Squat, Lunge, or Standing/Unknown) is
currently being performed, purely from the geometry of a single frame's
landmarks. This module does NOT track state across frames — that is
the rep_counter's job. It only answers "what does *this* frame look
like?".

Classification logic:
  - Standing: both knees are nearly straight.
  - Squat: both knees bend together (roughly symmetric angles), stance
    width is normal/moderate.
  - Lunge: one knee is bent significantly more than the other AND the
    ankles are far apart along the depth axis (one leg forward, one
    leg back) relative to hip width.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto

from config import (
    EXERCISE_DETECTION_CONFIG,
    CALF_RAISE_CONFIG,
    GLUTE_BRIDGE_CONFIG,
    WALL_SIT_CONFIG,
)
from angle_utils import (
    Point2D, calculate_angle, euclidean_distance, average, midpoint, tilt_from_vertical,
)
from pose_detector import LowerBodyLandmarks


class ExerciseType(Enum):
    STANDING = auto()
    SQUAT = auto()
    LUNGE = auto()
    CALF_RAISE = auto()
    GLUTE_BRIDGE = auto()
    WALL_SIT = auto()
    UNKNOWN = auto()   # incomplete landmarks / can't classify yet


@dataclass(frozen=True)
class JointAngles:
    """All joint angles computed for a single frame.

    single_leg_visible is True when only one leg had enough detected
    landmarks to compute real angles — the other side's fields are then
    MIRRORED copies of the visible leg, not independent measurements
    (common in side-view video, where the far leg is occluded by the
    near one). Downstream code should treat left/right comparisons
    (symmetry, lunge asymmetry) as not meaningful when this is True.
    """
    left_knee: float
    right_knee: float
    left_hip: float
    right_hip: float
    left_ankle: float
    right_ankle: float
    single_leg_visible: bool = False


def _compute_leg_angles(
    hip: Point2D | None, knee: Point2D | None, ankle: Point2D | None,
    foot_index: Point2D | None, shoulder: Point2D | None, other_hip: Point2D | None,
) -> tuple[float, float, float] | None:
    """Compute (knee_angle, hip_angle, ankle_angle) for ONE leg, or None
    if that leg's core landmarks (hip/knee/ankle) aren't available.

    foot_index missing -> ankle_angle falls back to 180.0 (straight)
    rather than dropping the whole leg, since it's the least critical
    of the three angles for exercise classification.
    shoulder missing -> hip_angle uses the opposite hip as a stand-in
    reference point, same graceful-degradation approach as before.
    """
    if hip is None or knee is None or ankle is None:
        return None

    knee_angle = calculate_angle(hip, knee, ankle)

    if shoulder is not None:
        hip_angle = calculate_angle(shoulder, hip, knee)
    elif other_hip is not None:
        hip_angle = calculate_angle(other_hip, hip, knee)
    else:
        hip_angle = 180.0  # no reference available; assume neutral/extended

    ankle_angle = calculate_angle(knee, ankle, foot_index) if foot_index is not None else 180.0

    return knee_angle, hip_angle, ankle_angle


def compute_joint_angles(landmarks: LowerBodyLandmarks) -> JointAngles | None:
    """Compute every lower-body joint angle for one frame.

    Each leg is computed independently. If only one leg has usable
    landmarks (common in side-view video, where the near leg occludes
    the far one), that leg's angles are MIRRORED to both sides so
    downstream averaging/classification logic still works — with
    JointAngles.single_leg_visible flagging this so left/right
    COMPARISON logic (symmetry, lunge detection) knows not to trust
    the (meaningless, always-zero) difference.

    Returns None only if NEITHER leg has usable landmarks at all.
    """
    left = _compute_leg_angles(
        landmarks.left_hip, landmarks.left_knee, landmarks.left_ankle,
        landmarks.left_foot_index, landmarks.left_shoulder, landmarks.right_hip,
    )
    right = _compute_leg_angles(
        landmarks.right_hip, landmarks.right_knee, landmarks.right_ankle,
        landmarks.right_foot_index, landmarks.right_shoulder, landmarks.left_hip,
    )

    if left is None and right is None:
        return None

    if left is not None and right is not None:
        (lk, lh, la), (rk, rh, ra) = left, right
        return JointAngles(
            left_knee=lk, right_knee=rk,
            left_hip=lh, right_hip=rh,
            left_ankle=la, right_ankle=ra,
            single_leg_visible=False,
        )

    # Only one leg available — mirror it to both sides.
    visible = left if left is not None else right
    k, h, a = visible
    return JointAngles(
        left_knee=k, right_knee=k,
        left_hip=h, right_hip=h,
        left_ankle=a, right_ankle=a,
        single_leg_visible=True,
    )


def _heel_lift_ratio(landmarks: LowerBodyLandmarks) -> float | None:
    """Average left/right heel-lift ratio: how far the heel has risen
    above the foot-index (toe) point, normalised by shin length so it
    is scale-invariant across camera distances. Falls back to whichever
    single leg is visible if the other is occluded (common in side-view
    video), rather than requiring both.

    Returns None if NEITHER leg has the required landmarks.
    """
    def _one_leg_lift(knee, ankle, heel, foot_index) -> float | None:
        if knee is None or ankle is None or heel is None or foot_index is None:
            return None
        shin = euclidean_distance(knee, ankle)
        if shin == 0.0:
            return None
        # Image y grows downward, so a smaller heel.y than foot_index.y
        # means the heel has lifted higher than the toe.
        return (foot_index.y - heel.y) / shin

    left_lift = _one_leg_lift(landmarks.left_knee, landmarks.left_ankle, landmarks.left_heel, landmarks.left_foot_index)
    right_lift = _one_leg_lift(landmarks.right_knee, landmarks.right_ankle, landmarks.right_heel, landmarks.right_foot_index)

    values = [v for v in (left_lift, right_lift) if v is not None]
    if not values:
        return None
    return average(*values)


def _midpoint_or_single(left: Point2D | None, right: Point2D | None) -> Point2D | None:
    """Return the midpoint of left/right if both are available, whichever
    single point is available if only one is, or None if neither is.

    Lets torso-tilt calculations degrade gracefully from a side view,
    where only one shoulder/hip is reliably visible.
    """
    if left is not None and right is not None:
        return midpoint(left, right)
    return left if left is not None else right


def classify_exercise(landmarks: LowerBodyLandmarks, angles: JointAngles) -> ExerciseType:
    """Classify the current frame as one of the supported exercise types.

    Detection is purely geometric and frame-local (no temporal memory).
    Checks run in an order chosen so that more specific patterns are
    tested before broader ones (e.g. Calf Raise, which looks like
    Standing except for the heel lift, is checked before Standing).

    NOTE on limitations: Wall Sit and a held Deep Squat can look
    geometrically identical from a single frame (both have knee/hip
    angles near 90 degrees). This function returns its best geometric
    guess; rep_counter.HoldTracker resolves the ambiguity using
    *duration* (a true Wall Sit is held; a squat rep passes through
    ~90 degrees only briefly). Similarly, Glute Bridge is typically
    filmed from the side while lying down — since angle math is
    orientation-agnostic, it still works, but is heuristic.

    NOTE on side-view video: Lunge detection specifically requires
    comparing left vs. right knee angle and measuring front-to-back
    ankle separation — both fundamentally need BOTH legs visible. In a
    side-view video where the far leg is occluded, this comparison is
    unavailable (not just noisy), so Lunge classification is skipped
    rather than guessed at. Squat, Standing, Calf Raise, Glute Bridge,
    and Wall Sit don't have this limitation since they rely on a
    single leg's angle (mirrored — see JointAngles.single_leg_visible)
    plus torso geometry, both of which remain valid from the side.

    Args:
        landmarks: Full lower-body landmarks for this frame.
        angles: Pre-computed joint angles for this frame.

    Returns:
        The detected ExerciseType.
    """
    cfg = EXERCISE_DETECTION_CONFIG
    calf_cfg = CALF_RAISE_CONFIG
    bridge_cfg = GLUTE_BRIDGE_CONFIG
    wall_cfg = WALL_SIT_CONFIG

    knee_angle_diff = abs(angles.left_knee - angles.right_knee)
    avg_knee_angle = average(angles.left_knee, angles.right_knee)
    avg_hip_angle = average(angles.left_hip, angles.right_hip)

    legs_straight = (
        angles.left_knee >= calf_cfg.knee_angle_min_for_standing
        and angles.right_knee >= calf_cfg.knee_angle_min_for_standing
    )

    # --- Calf Raise: standing tall, heels lifted off the ground -------
    if legs_straight:
        heel_lift = _heel_lift_ratio(landmarks)
        if heel_lift is not None and heel_lift >= calf_cfg.heel_lift_ratio_threshold:
            return ExerciseType.CALF_RAISE

    # --- Standing: legs straight, no meaningful heel lift -------------
    if legs_straight:
        return ExerciseType.STANDING

    # --- Lunge: large knee asymmetry + long front-to-back stance ------
    # Requires BOTH legs' hip and ankle landmarks — this comparison is
    # fundamentally unavailable with only one leg visible (side view),
    # so it's skipped (not guessed at) rather than gated with a hard
    # UNKNOWN return that would also block the checks below it.
    if (
        not angles.single_leg_visible
        and landmarks.left_hip is not None and landmarks.right_hip is not None
        and landmarks.left_ankle is not None and landmarks.right_ankle is not None
    ):
        hip_width = euclidean_distance(landmarks.left_hip, landmarks.right_hip)
        ankle_separation = euclidean_distance(landmarks.left_ankle, landmarks.right_ankle)
        stance_length_ratio = (ankle_separation / hip_width) if hip_width > 0 else 0.0

        if (
            knee_angle_diff >= cfg.lunge_knee_angle_min_diff
            and stance_length_ratio >= cfg.lunge_min_stance_length_ratio
        ):
            return ExerciseType.LUNGE

    # --- Glute Bridge: performed lying down, so the torso (shoulder-to-
    # hip line) is close to horizontal — this is the primary signal,
    # since it's what actually distinguishes lying down from a squat
    # where the torso happens to stay relatively upright. Knee bend
    # staying moderate and roughly symmetric confirms it's a bridge
    # and not e.g. a person lying still doing nothing.
    #
    # Uses whichever shoulder/hip landmarks are actually available
    # (midpoint if both sides visible, single point if only one side
    # is) so this still works from a side view.
    shoulder_point = _midpoint_or_single(landmarks.left_shoulder, landmarks.right_shoulder)
    hip_point = _midpoint_or_single(landmarks.left_hip, landmarks.right_hip)

    if shoulder_point is not None and hip_point is not None:
        torso_tilt = tilt_from_vertical(top=shoulder_point, bottom=hip_point)

        if (
            torso_tilt >= bridge_cfg.min_torso_tilt_from_vertical
            and knee_angle_diff <= cfg.squat_knee_angle_symmetry_max_diff
            and avg_knee_angle <= bridge_cfg.knee_angle_max
            and avg_hip_angle >= bridge_cfg.hip_down_angle_threshold
        ):
            return ExerciseType.GLUTE_BRIDGE

    # --- Wall Sit: both knee AND hip angle held near 90 degrees -------
    if (
        knee_angle_diff <= cfg.squat_knee_angle_symmetry_max_diff
        and wall_cfg.knee_angle_target_min <= avg_knee_angle <= wall_cfg.knee_angle_target_max
        and wall_cfg.hip_angle_target_min <= avg_hip_angle <= wall_cfg.hip_angle_target_max
    ):
        return ExerciseType.WALL_SIT

    # --- Squat: knees bend roughly together ----------------------------
    if knee_angle_diff <= cfg.squat_knee_angle_symmetry_max_diff:
        return ExerciseType.SQUAT

    # Doesn't cleanly match any known pattern (e.g. mid-transition frame).
    return ExerciseType.UNKNOWN
