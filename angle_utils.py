"""
angle_utils.py
==============

Pure geometry utilities used to turn raw MediaPipe landmark coordinates
into biomechanically meaningful numbers (joint angles, distances, tilt).

This module has ZERO dependency on MediaPipe, OpenCV, or any other part
of the pipeline — it only operates on plain (x, y) coordinate tuples.
That keeps it trivially unit-testable and reusable by other modules
(e.g. an upper-body module could import these same functions).
"""

from __future__ import annotations
import math
from typing import NamedTuple


class Point2D(NamedTuple):
    """A simple 2D point, normalised image coordinates (0.0 - 1.0)."""
    x: float
    y: float


def calculate_angle(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Calculate the interior angle (in degrees) at vertex `b`, formed by
    the line segments b->a and b->c.

    This is the standard "joint angle" calculation: for a knee angle you
    would pass (hip, knee, ankle); for a hip angle, (shoulder, hip, knee).

    Args:
        a: First point (e.g. hip).
        b: Vertex point (e.g. knee) — the angle is measured here.
        c: Third point (e.g. ankle).

    Returns:
        The angle at `b` in degrees, in the range [0, 180].
    """
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]
    magnitude_ba = math.hypot(*ba)
    magnitude_bc = math.hypot(*bc)

    if magnitude_ba == 0.0 or magnitude_bc == 0.0:
        # Degenerate case: landmarks overlap (e.g. occluded joint).
        return 0.0

    cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
    # Clamp to avoid floating point domain errors in acos (e.g. 1.0000001).
    cosine_angle = max(-1.0, min(1.0, cosine_angle))

    angle_radians = math.acos(cosine_angle)
    return math.degrees(angle_radians)


def euclidean_distance(a: Point2D, b: Point2D) -> float:
    """Straight-line distance between two normalised 2D points."""
    return math.hypot(a.x - b.x, a.y - b.y)


def horizontal_offset(a: Point2D, b: Point2D) -> float:
    """Signed horizontal (x-axis) distance from point `a` to point `b`.

    Positive means `b` is to the right of `a`. Used for knee-vs-ankle
    valgus (inward collapse) detection.
    """
    return b.x - a.x


def midpoint(a: Point2D, b: Point2D) -> Point2D:
    """Midpoint between two 2D points."""
    return Point2D(x=(a.x + b.x) / 2.0, y=(a.y + b.y) / 2.0)


def tilt_from_vertical(top: Point2D, bottom: Point2D) -> float:
    """Angle (in degrees) that the line from `bottom` to `top` deviates
    from a perfectly vertical line.

    Used for torso inclination: pass (shoulder_midpoint, hip_midpoint).
    A result of 0 means perfectly upright; larger values mean more lean.

    Returns:
        Absolute tilt angle in degrees, in the range [0, 90].
    """
    dx = top.x - bottom.x
    dy = top.y - bottom.y

    if dx == 0.0 and dy == 0.0:
        return 0.0

    # atan2(dx, -dy) gives 0 when the segment points straight up
    # (screen y grows downward, hence the negation).
    angle_radians = math.atan2(abs(dx), abs(dy))
    return math.degrees(angle_radians)


def average(*values: float) -> float:
    """Simple arithmetic mean, guarding against an empty input."""
    if not values:
        return 0.0
    return sum(values) / len(values)
