"""
member3_adapter.py
==================

Integration adapter for Member 3 — Temporal Pose Analytics.

Maintains a rolling temporal window (pose_history), converts shared MediaPipe
landmarks to Member 3's schema, and executes PoseAnalytics.generate_report()
to provide real-time ROM, symmetry, stability, smoothness, fatigue, consistency,
and overall quality metrics.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from member3.temporal_analytics import (
    LANDMARK_INDICES,
    QUALITY_WEIGHTS,
    PoseAnalytics,
)


@dataclass
class TemporalResult:
    """Standardized output structure for Member 3 temporal analytics."""
    has_data: bool
    frames_buffered: int
    rom_degrees: float = 0.0
    max_angle: float = 0.0
    min_angle: float = 0.0
    symmetry_score: float = 100.0
    stability_score: float = 100.0
    smoothness_score: float = 100.0
    fatigue_level: str = "Low"
    consistency_score: float = 100.0
    quality_score: float = 100.0
    report: Optional[Dict[str, Any]] = None


class TemporalAnalyticsModule:
    """Adapter maintaining a rolling temporal pose history and executing analytics."""

    def __init__(self, window_size: int = 90, min_frames: int = 15, update_interval: int = 1) -> None:
        """
        Parameters
        ----------
        window_size : int
            Maximum number of frames in the rolling history buffer (~3s at 30fps).
        min_frames : int
            Minimum frames required before computing temporal metrics.
        update_interval : int
            How often to re-compute PoseAnalytics (every N frames).
        """
        self.window_size = window_size
        self.min_frames = min_frames
        self.update_interval = update_interval
        self.history_buffer: collections.deque = collections.deque(maxlen=window_size)
        self.last_result: TemporalResult = TemporalResult(has_data=False, frames_buffered=0)
        self._frame_count: int = 0

    def process(
        self,
        frame_idx: int,
        timestamp: float,
        raw_landmarks: Optional[List[Any]],
    ) -> TemporalResult:
        """Add a frame to the temporal history and update analytics.

        Parameters
        ----------
        frame_idx : int
            Sequential frame index.
        timestamp : float
            Frame timestamp in seconds.
        raw_landmarks : Optional[List[NormalizedLandmark]]
            Raw 33 landmarks from the shared pose engine.

        Returns
        -------
        TemporalResult
        """
        self._frame_count += 1

        if raw_landmarks is not None and len(raw_landmarks) >= 33:
            # Build landmark map matching Member 3's exact dictionary schema
            landmarks_dict: Dict[str, tuple[float, float, float, float]] = {}
            for name, idx in LANDMARK_INDICES.items():
                lm = raw_landmarks[idx]
                vis = getattr(lm, "visibility", 1.0)
                if vis is None:
                    vis = 1.0
                landmarks_dict[name] = (float(lm.x), float(lm.y), float(lm.z), float(vis))

            frame_entry = {
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "landmarks": landmarks_dict,
            }
            self.history_buffer.append(frame_entry)

        buffered_count = len(self.history_buffer)

        # Only compute analytics if we have sufficient frames and on interval
        if buffered_count >= self.min_frames and (self._frame_count % self.update_interval == 0):
            try:
                history_list = list(self.history_buffer)
                engine = PoseAnalytics(pose_history=history_list, quality_weights=QUALITY_WEIGHTS)
                report = engine.generate_report()

                self.last_result = TemporalResult(
                    has_data=True,
                    frames_buffered=buffered_count,
                    rom_degrees=report["rom"]["range_of_motion"],
                    max_angle=report["rom"]["max_angle"],
                    min_angle=report["rom"]["min_angle"],
                    symmetry_score=report["symmetry_score"],
                    stability_score=report["stability_score"],
                    smoothness_score=report["smoothness_score"],
                    fatigue_level=report["fatigue_level"],
                    consistency_score=report["consistency_score"],
                    quality_score=report["quality_score"],
                    report=report,
                )
            except Exception:
                # Retain last stable result on computation edge cases (e.g. static poses)
                self.last_result.frames_buffered = buffered_count

        else:
            self.last_result.frames_buffered = buffered_count

        return self.last_result

    def reset(self) -> None:
        """Clear rolling temporal buffer and reset metrics."""
        self.history_buffer.clear()
        self.last_result = TemporalResult(has_data=False, frames_buffered=0)
        self._frame_count = 0
