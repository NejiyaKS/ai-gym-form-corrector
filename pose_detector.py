"""
pose_detector.py
=================

Thin wrapper around MediaPipe's Pose Landmarker. Responsible ONLY for:
  1. Running pose inference on a video frame.
  2. Drawing the skeleton overlay.
  3. Extracting the specific lower-body (+ shoulder) landmarks this
     module cares about, as normalised Point2D coordinates, with
     visibility filtering.

No exercise logic, no angle math, no rep counting lives here — this
file's only job is "frame in, landmarks out".

IMPORTANT — API version note:
MediaPipe's old `mp.solutions.pose` ("Legacy Solutions") API was
deprecated by Google in 2023 and is broken/missing entirely on current
PyPI releases (raises `AttributeError: module 'mediapipe' has no
attribute 'solutions'`). This file uses the replacement, supported
**Tasks API** (`mediapipe.tasks.python.vision.PoseLandmarker`)
instead. It requires a downloaded `.task` model file, which this file
auto-downloads on first run (see PoseModelConfig in config.py).
"""

from __future__ import annotations
import os
import urllib.request
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from config import Landmark, POSE_MODEL_CONFIG
from angle_utils import Point2D


# ---------------------------------------------------------------------------
# Lower-body-only skeleton connections and landmark indices, for drawing.
# (mp.solutions.drawing_utils is part of the deprecated Legacy Solutions
# API and is unavailable, so we draw the skeleton ourselves — and since
# this module only analyses the lower body, we deliberately only DRAW
# the lower body too: hips, knees, ankles, heels, foot-tips. The
# underlying MediaPipe model still detects the full 33-point skeleton
# internally — that's required for accurate tracking, since MediaPipe
# uses whole-body context to anchor lower-body landmarks — this only
# changes what gets rendered on screen.)
# ---------------------------------------------------------------------------
LOWER_BODY_DRAW_INDICES: list[int] = [
    Landmark.LEFT_HIP, Landmark.RIGHT_HIP,
    Landmark.LEFT_KNEE, Landmark.RIGHT_KNEE,
    Landmark.LEFT_ANKLE, Landmark.RIGHT_ANKLE,
    Landmark.LEFT_HEEL, Landmark.RIGHT_HEEL,
    Landmark.LEFT_FOOT_INDEX, Landmark.RIGHT_FOOT_INDEX,
]

POSE_CONNECTIONS: list[tuple[int, int]] = [
    (Landmark.LEFT_HIP, Landmark.RIGHT_HIP),                                    # hip line
    (Landmark.LEFT_HIP, Landmark.LEFT_KNEE),
    (Landmark.LEFT_KNEE, Landmark.LEFT_ANKLE),
    (Landmark.LEFT_ANKLE, Landmark.LEFT_HEEL),
    (Landmark.LEFT_HEEL, Landmark.LEFT_FOOT_INDEX),
    (Landmark.LEFT_ANKLE, Landmark.LEFT_FOOT_INDEX),                            # left leg
    (Landmark.RIGHT_HIP, Landmark.RIGHT_KNEE),
    (Landmark.RIGHT_KNEE, Landmark.RIGHT_ANKLE),
    (Landmark.RIGHT_ANKLE, Landmark.RIGHT_HEEL),
    (Landmark.RIGHT_HEEL, Landmark.RIGHT_FOOT_INDEX),
    (Landmark.RIGHT_ANKLE, Landmark.RIGHT_FOOT_INDEX),                          # right leg
]


@dataclass
class LowerBodyLandmarks:
    """Container for every landmark this module needs, already converted
    to normalised Point2D coordinates. Any field may be None if the
    underlying MediaPipe landmark visibility fell below the configured
    threshold (i.e. the joint is occluded or off-screen).
    """

    left_shoulder: Optional[Point2D]
    right_shoulder: Optional[Point2D]
    left_hip: Optional[Point2D]
    right_hip: Optional[Point2D]
    left_knee: Optional[Point2D]
    right_knee: Optional[Point2D]
    left_ankle: Optional[Point2D]
    right_ankle: Optional[Point2D]
    left_heel: Optional[Point2D]
    right_heel: Optional[Point2D]
    left_foot_index: Optional[Point2D]
    right_foot_index: Optional[Point2D]

    def is_complete(self) -> bool:
        """True if at least one full leg (hip + knee + ankle) was
        detected with sufficient presence.

        Deliberately does NOT require both legs — a side-view video
        commonly has the far leg occluded by the near one, and still
        needs to be analysable using whichever leg is visible.
        """
        left_leg = (self.left_hip, self.left_knee, self.left_ankle)
        right_leg = (self.right_hip, self.right_knee, self.right_ankle)
        left_complete = all(point is not None for point in left_leg)
        right_complete = all(point is not None for point in right_leg)
        return left_complete or right_complete


def _ensure_model_downloaded(model_path: str, download_url: str) -> None:
    """Download the .task model file if it isn't already present locally.

    Raises:
        RuntimeError: If the download fails (e.g. no internet access).
            The error message includes the manual-download fallback.
    """
    if os.path.exists(model_path):
        return

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    print(f"Downloading pose model to '{model_path}' (first run only)...")
    try:
        urllib.request.urlretrieve(download_url, model_path)
        print("Model downloaded successfully.")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the pose model from {download_url}.\n"
            f"If you're offline or behind a firewall, download it manually "
            f"from that URL in a browser and save it to: {model_path}\n"
            f"Original error: {exc}"
        ) from exc


class PoseDetector:
    """Wraps mediapipe.tasks.python.vision.PoseLandmarker for single-person,
    real-time inference (works for both live webcam frames and video files
    played frame-by-frame)."""

    def __init__(self) -> None:
        cfg = POSE_MODEL_CONFIG
        _ensure_model_downloaded(cfg.model_path, cfg.model_download_url)

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=cfg.model_path),
            running_mode=RunningMode.VIDEO,
            num_poses=cfg.num_poses,
            min_pose_detection_confidence=cfg.min_pose_detection_confidence,
            min_pose_presence_confidence=cfg.min_pose_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._last_result = None       # cached for draw_skeleton()
        self._last_frame_shape: Optional[tuple[int, int]] = None
        self._frame_timestamp_ms = 0   # must increase monotonically per call

    def process(self, frame_bgr: np.ndarray) -> Optional[LowerBodyLandmarks]:
        """Run pose estimation on a single BGR frame.

        Args:
            frame_bgr: The camera/video frame in OpenCV's default BGR format.

        Returns:
            A LowerBodyLandmarks instance, or None if no person was
            detected at all in the frame.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # RunningMode.VIDEO requires strictly increasing timestamps.
        self._frame_timestamp_ms += 33  # ~30fps assumption; monotonic is all that matters
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        self._last_result = result
        self._last_frame_shape = frame_bgr.shape[:2]

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]  # first (only) detected person
        return LowerBodyLandmarks(
            left_shoulder=self._extract(landmarks, Landmark.LEFT_SHOULDER),
            right_shoulder=self._extract(landmarks, Landmark.RIGHT_SHOULDER),
            left_hip=self._extract(landmarks, Landmark.LEFT_HIP),
            right_hip=self._extract(landmarks, Landmark.RIGHT_HIP),
            left_knee=self._extract(landmarks, Landmark.LEFT_KNEE),
            right_knee=self._extract(landmarks, Landmark.RIGHT_KNEE),
            left_ankle=self._extract(landmarks, Landmark.LEFT_ANKLE),
            right_ankle=self._extract(landmarks, Landmark.RIGHT_ANKLE),
            left_heel=self._extract(landmarks, Landmark.LEFT_HEEL),
            right_heel=self._extract(landmarks, Landmark.RIGHT_HEEL),
            left_foot_index=self._extract(landmarks, Landmark.LEFT_FOOT_INDEX),
            right_foot_index=self._extract(landmarks, Landmark.RIGHT_FOOT_INDEX),
        )

    def draw_skeleton(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw the lower-body skeleton and a bounding box onto the frame
        in-place, using the last results cached from process().

        Only lower-body landmarks (hips, knees, ankles, heels, foot-tips)
        are drawn — upper body is intentionally omitted from the visual,
        even though MediaPipe detects it internally (see module note).
        Safe to call even if no person was detected (it's then a no-op).

        Args:
            frame_bgr: The frame to draw onto.

        Returns:
            The same frame, with the skeleton drawn (mutated in-place,
            also returned for convenience/chaining).
        """
        if self._last_result is None or not self._last_result.pose_landmarks:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        landmarks = self._last_result.pose_landmarks[0]
        lower_body_points_px = {
            idx: (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
            for idx in LOWER_BODY_DRAW_INDICES
        }

        # Bounding box around just the lower-body points, with a small
        # margin so it doesn't hug the joints too tightly.
        margin = 20
        xs = [x for x, _ in lower_body_points_px.values()]
        ys = [y for _, y in lower_body_points_px.values()]
        top_left = (max(min(xs) - margin, 0), max(min(ys) - margin, 0))
        bottom_right = (min(max(xs) + margin, w - 1), min(max(ys) + margin, h - 1))
        cv2.rectangle(frame_bgr, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(
            frame_bgr, "Lower Body", (top_left[0], max(top_left[1] - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA,
        )

        for start_idx, end_idx in POSE_CONNECTIONS:
            cv2.line(frame_bgr, lower_body_points_px[start_idx], lower_body_points_px[end_idx], (0, 200, 200), 2)
        for x, y in lower_body_points_px.values():
            cv2.circle(frame_bgr, (x, y), 4, (0, 255, 255), -1)

        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe resources. Call once when shutting down."""
        self._landmarker.close()

    @staticmethod
    def _extract(landmarks, index: int) -> Optional[Point2D]:
        """Convert one MediaPipe landmark to Point2D, or None if its
        presence score is below the configured trust threshold.

        Gated on presence (in-frame at all) rather than visibility
        (unoccluded) — see PoseModelConfig.presence_threshold for why.
        """
        lm = landmarks[index]
        if lm.presence < POSE_MODEL_CONFIG.presence_threshold:
            return None
        return Point2D(x=lm.x, y=lm.y)
