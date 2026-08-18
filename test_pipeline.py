"""
test_pipeline.py
================

Automated unit and smoke tests for the integrated AI Gym Form Corrector pipeline.
Tests all three member adapters, math logic, and the shared pose engine.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
import numpy as np

# Member 1
from config import Landmark
from exercise_detector import ExerciseType
from integration.member1_adapter import LowerBodyModule, LowerBodyResult

# Member 2
from integration.member2_adapter import UpperBodyModule, UpperBodyResult
from member2.upper_body import compute_upper_body_features, assess_upper_body_frame

# Member 3
from integration.member3_adapter import TemporalAnalyticsModule, TemporalResult
from member3.temporal_analytics import PoseAnalytics, LANDMARK_INDICES

# Shared engine
from pose_engine import SharedPoseEngine


def make_mock_landmark(x: float, y: float, z: float = 0.0, visibility: float = 0.9, presence: float = 0.9):
    """Create a mock MediaPipe NormalizedLandmark object."""
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility, presence=presence)


def make_mock_landmarks_full(knee_angle: float = 90.0) -> list:
    """Generate a 33-point mock landmark array approximating a standing/squatting human."""
    lms = [make_mock_landmark(0.5, 0.5) for _ in range(33)]

    # Head / Nose
    lms[0] = make_mock_landmark(0.5, 0.15)

    # Shoulders
    lms[11] = make_mock_landmark(0.42, 0.28)
    lms[12] = make_mock_landmark(0.58, 0.28)

    # Elbows
    lms[13] = make_mock_landmark(0.38, 0.42)
    lms[14] = make_mock_landmark(0.62, 0.42)

    # Wrists
    lms[15] = make_mock_landmark(0.38, 0.55)
    lms[16] = make_mock_landmark(0.62, 0.55)

    # Hips
    lms[23] = make_mock_landmark(0.44, 0.55)
    lms[24] = make_mock_landmark(0.56, 0.55)

    # Knees (adjust based on desired angle)
    knee_offset_x = 0.05 if knee_angle < 120 else 0.0
    lms[25] = make_mock_landmark(0.44 - knee_offset_x, 0.72)
    lms[26] = make_mock_landmark(0.56 + knee_offset_x, 0.72)

    # Ankles
    lms[27] = make_mock_landmark(0.44, 0.90)
    lms[28] = make_mock_landmark(0.56, 0.90)

    # Heels & Foot indices
    lms[29] = make_mock_landmark(0.44, 0.92)
    lms[30] = make_mock_landmark(0.56, 0.92)
    lms[31] = make_mock_landmark(0.42, 0.94)
    lms[32] = make_mock_landmark(0.58, 0.94)

    return lms


class TestGymFormCorrectorIntegration(unittest.TestCase):

    def test_member1_adapter_missing_landmarks(self):
        m1 = LowerBodyModule()
        res = m1.process(None)
        self.assertFalse(res.is_detected)
        self.assertIsNone(res.angles)
        self.assertEqual(res.exercise_type, ExerciseType.UNKNOWN)

        # Test when rep_counter is active and landmarks temporarily become None
        lms = make_mock_landmarks_full(knee_angle=170.0)
        m1.process(lms)
        res2 = m1.process(None)
        self.assertFalse(res2.is_detected)
        self.assertIsNone(res2.angles)

    def test_member1_adapter_with_landmarks(self):
        m1 = LowerBodyModule()
        lms = make_mock_landmarks_full(knee_angle=170.0)
        res = m1.process(lms)
        self.assertTrue(res.is_detected)
        self.assertIsNotNone(res.landmarks)
        self.assertIsNotNone(res.angles)
        self.assertIsInstance(res.exercise_type, ExerciseType)

    def test_member2_adapter(self):
        m2 = UpperBodyModule()
        # Missing
        res_none = m2.process(None, 640, 480)
        self.assertFalse(res_none.is_detected)

        # Present
        lms = make_mock_landmarks_full()
        res = m2.process(lms, 640, 480)
        self.assertTrue(res.is_detected)
        self.assertIsNotNone(res.features)
        self.assertIn("left_elbow_angle", res.features)
        self.assertIn("torso_angle", res.features)
        self.assertIsNotNone(res.scores)
        self.assertIn("shoulder_stability_10", res.scores)
        self.assertIn("upper_body_score_pct", res.scores)

    def test_member3_adapter_temporal(self):
        m3 = TemporalAnalyticsModule(window_size=30, min_frames=10)
        self.assertFalse(m3.last_result.has_data)

        # Feed 20 synthetic frames simulating squat oscillation
        for i in range(25):
            angle = 160.0 - 60.0 * np.sin(i * 0.3) ** 2
            lms = make_mock_landmarks_full(knee_angle=angle)
            res = m3.process(frame_idx=i, timestamp=i * 0.033, raw_landmarks=lms)

        self.assertTrue(res.has_data)
        self.assertGreater(res.frames_buffered, 0)
        self.assertGreater(res.rom_degrees, 0.0)
        self.assertGreaterEqual(res.symmetry_score, 0.0)
        self.assertGreaterEqual(res.stability_score, 0.0)
        self.assertGreaterEqual(res.smoothness_score, 0.0)
        self.assertGreaterEqual(res.quality_score, 0.0)
        self.assertIsNotNone(res.report)

    def test_shared_pose_engine_init(self):
        engine = SharedPoseEngine()
        self.assertIsNotNone(engine._landmarker)
        # Test dummy frame inference
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_landmarks = engine.process(dummy_frame)
        # On a pure black frame, no person will be detected -> None
        self.assertIsNone(raw_landmarks)
        engine.close()


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestGymFormCorrectorIntegration)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
