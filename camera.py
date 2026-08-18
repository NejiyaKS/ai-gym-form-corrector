"""
camera.py
==========

Thin wrapper around OpenCV's VideoCapture. Responsible ONLY for opening
a video source (live webcam OR a pre-recorded video file), reading
frames, optional mirroring, and clean release.

No pose estimation, no analysis, no drawing happens here.
"""

from __future__ import annotations
import os
from typing import Optional, Union

import cv2
import numpy as np

from config import CAMERA_CONFIG


class Camera:
    """Manages the lifecycle of a video capture session.

    Supports two sources:
      - Live webcam (default): pass no arguments, or an integer device
        index, to open() / the constructor.
      - Video file: pass a file path as `source` to read from a
        pre-recorded video instead of a live camera. Horizontal
        mirroring is automatically disabled for file sources (it only
        makes sense for a live selfie-style webcam view).
    """

    def __init__(self, source: Optional[Union[int, str]] = None) -> None:
        """
        Args:
            source: None or an int -> live webcam at that device index
                (defaults to CAMERA_CONFIG.device_index if None).
                A str -> path to a video file to read frames from.
        """
        self._source: Union[int, str] = (
            CAMERA_CONFIG.device_index if source is None else source
        )
        self._is_file_source: bool = isinstance(self._source, str)
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the configured video source (webcam or file) and, for a
        webcam, set the requested capture resolution.

        Raises:
            RuntimeError: If the source cannot be opened — e.g. the
                webcam is disconnected/in use, or the video file path
                doesn't exist / isn't a readable video format.
        """
        if self._is_file_source and not os.path.exists(self._source):
            raise RuntimeError(f"Video file not found: {self._source}")

        self._capture = cv2.VideoCapture(self._source)

        if not self._is_file_source:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CONFIG.frame_width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CONFIG.frame_height)

        if not self._capture.isOpened():
            if self._is_file_source:
                raise RuntimeError(
                    f"Could not open video file '{self._source}'. It may be "
                    f"corrupted or in a codec OpenCV can't decode."
                )
            raise RuntimeError(
                f"Could not open camera at device index {self._source}. "
                f"Check that it is connected and not in use by another "
                f"application."
            )

    def read_frame(self) -> Optional[np.ndarray]:
        """Read a single frame from the video source.

        Returns:
            The BGR frame as a NumPy array, or None if no frame could
            be read (camera disconnected, or end of video file reached).
        """
        if self._capture is None:
            raise RuntimeError("Camera.open() must be called before read_frame().")

        success, frame = self._capture.read()
        if not success:
            return None

        # Mirroring only makes sense for a live, selfie-style webcam view.
        if CAMERA_CONFIG.flip_horizontal and not self._is_file_source:
            frame = cv2.flip(frame, 1)

        return frame

    def get_source_fps(self) -> float:
        """The source's native frames-per-second (mainly useful for
        pacing playback of a video file). Returns 0.0 if unknown."""
        if self._capture is None:
            return 0.0
        return self._capture.get(cv2.CAP_PROP_FPS) or 0.0

    def is_file_source(self) -> bool:
        """Whether this Camera is reading from a video file (vs. a
        live webcam)."""
        return self._is_file_source

    def is_opened(self) -> bool:
        """Whether the underlying capture device is currently open."""
        return self._capture is not None and self._capture.isOpened()

    def release(self) -> None:
        """Release the video source. Safe to call multiple times."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
