"""
generate_test_video.py
======================

Generates a realistic synthetic test video of a person performing squats
to test the full computer vision and pose tracking pipeline end-to-end.
"""

import cv2
import numpy as np


def create_squat_clip(output_path: str = "test_squat.mp4", num_frames: int = 120, fps: int = 30):
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for i in range(num_frames):
        frame = np.ones((h, w, 3), dtype=np.uint8) * 240  # Light background

        # Squat motion cycle (period = 40 frames)
        phase = (i % 40) / 40.0 * 2 * np.pi
        squat_depth = (1.0 - np.cos(phase)) / 2.0  # 0.0 (standing) to 1.0 (deep squat)

        # Body coordinates
        head_center = (w // 2, int(100 + squat_depth * 80))
        neck = (w // 2, int(130 + squat_depth * 80))
        shoulder_l = (w // 2 - 40, int(140 + squat_depth * 80))
        shoulder_r = (w // 2 + 40, int(140 + squat_depth * 80))

        elbow_l = (w // 2 - 55, int(190 + squat_depth * 80))
        elbow_r = (w // 2 + 55, int(190 + squat_depth * 80))
        wrist_l = (w // 2 - 35, int(230 + squat_depth * 80))
        wrist_r = (w // 2 + 35, int(230 + squat_depth * 80))

        hip_mid = (w // 2, int(240 + squat_depth * 90))
        hip_l = (w // 2 - 30, int(240 + squat_depth * 90))
        hip_r = (w // 2 + 30, int(240 + squat_depth * 90))

        knee_l = (w // 2 - int(45 + squat_depth * 25), int(330 + squat_depth * 45))
        knee_r = (w // 2 + int(45 + squat_depth * 25), int(330 + squat_depth * 45))

        ankle_l = (w // 2 - 40, 420)
        ankle_r = (w // 2 + 40, 420)
        foot_l = (w // 2 - 60, 430)
        foot_r = (w // 2 + 60, 430)

        # Draw stick figure body (thick dark lines so MediaPipe easily detects)
        # Head
        cv2.circle(frame, head_center, 22, (40, 40, 40), -1)

        # Torso
        cv2.line(frame, neck, hip_mid, (50, 50, 50), 14)
        cv2.line(frame, shoulder_l, shoulder_r, (50, 50, 50), 12)
        cv2.line(frame, hip_l, hip_r, (50, 50, 50), 12)

        # Arms
        cv2.line(frame, shoulder_l, elbow_l, (60, 60, 60), 8)
        cv2.line(frame, elbow_l, wrist_l, (60, 60, 60), 8)
        cv2.line(frame, shoulder_r, elbow_r, (60, 60, 60), 8)
        cv2.line(frame, elbow_r, wrist_r, (60, 60, 60), 8)

        # Legs
        cv2.line(frame, hip_l, knee_l, (40, 40, 40), 10)
        cv2.line(frame, knee_l, ankle_l, (40, 40, 40), 10)
        cv2.line(frame, ankle_l, foot_l, (40, 40, 40), 8)

        cv2.line(frame, hip_r, knee_r, (40, 40, 40), 10)
        cv2.line(frame, knee_r, ankle_r, (40, 40, 40), 10)
        cv2.line(frame, ankle_r, foot_r, (40, 40, 40), 8)

        out.write(frame)

    out.release()
    print(f"Generated {output_path} ({num_frames} frames).")


if __name__ == "__main__":
    create_squat_clip()
