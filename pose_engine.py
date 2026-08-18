"""
pose_engine.py
==============

Single Shared MediaPipe Pose Estimation Engine.

Hosts ONE MediaPipe Tasks API PoseLandmarker instance, runs inference ONCE per video frame,
and outputs the shared 33-point raw landmark list consumed by all three member modules:
  - Member 1: Lower-Body Spatial Biomechanics
  - Member 2: Upper-Body Spatial Biomechanics
  - Member 3: Temporal Pose Analytics
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from config import POSE_MODEL_CONFIG
from pose_detector import _ensure_model_downloaded


class SharedPoseEngine:
    """Singleton-style MediaPipe pose estimator shared across all modules."""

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
        self._last_result = None
        self._last_raw_landmarks: Optional[List[Any]] = None
        self._frame_timestamp_ms: int = 0

    def process(self, frame_bgr: np.ndarray) -> Optional[List[Any]]:
        """Run pose estimation ONCE on a single BGR frame.

        Args:
            frame_bgr: The camera/video frame in OpenCV BGR format.

        Returns:
            List of 33 NormalizedLandmark objects for the first detected person,
            or None if no person was detected.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Strictly monotonic timestamps required for RunningMode.VIDEO
        self._frame_timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)
        self._last_result = result

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            self._last_raw_landmarks = None
            return None

        self._last_raw_landmarks = result.pose_landmarks[0]
        return self._last_raw_landmarks

    @property
    def last_raw_landmarks(self) -> Optional[List[Any]]:
        """Access the latest cached raw landmark list."""
        return self._last_raw_landmarks

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
