"""
app.py
======

Unified AI Gym Form Corrector Application.

Integrates three specialized Computer Vision & Biomechanics modules:
  - MEMBER 1: Lower-Body Spatial Biomechanics (Hips, Knees, Ankles, Feet, Squat/Lunge/Calf Raise mechanics)
  - MEMBER 2: Upper-Body Spatial Biomechanics (Shoulders, Elbows, Wrists, Neck, Torso mechanics)
  - MEMBER 3: Temporal Pose Analytics (Multi-frame ROM, Symmetry, Stability, Smoothness, Fatigue, Consistency, Quality Score)

Runs on ONE webcam / video stream using ONE shared MediaPipe PoseLandmarker instance.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np

from camera import Camera
from pose_engine import SharedPoseEngine
from integration.member1_adapter import LowerBodyModule, LowerBodyResult
from integration.member2_adapter import UpperBodyModule, UpperBodyResult
from integration.member3_adapter import TemporalAnalyticsModule, TemporalResult
from config import DISPLAY_CONFIG


class FPSTracker:
    """Exponential-moving-average FPS tracker."""

    def __init__(self) -> None:
        self._last_time = time.monotonic()
        self._fps = 0.0

    def tick(self) -> float:
        now = time.monotonic()
        elapsed = now - self._last_time
        self._last_time = now
        if elapsed > 0:
            instant_fps = 1.0 / elapsed
            alpha = DISPLAY_CONFIG.fps_smoothing_factor
            self._fps = alpha * self._fps + (1.0 - alpha) * instant_fps
        return self._fps


def draw_panel(
    frame: np.ndarray,
    title: str,
    lines: List[str],
    top_left: Tuple[int, int],
    width: int = 340,
    accent_color: Tuple[int, int, int] = (0, 200, 255),
    alpha: float = 0.65,
) -> int:
    """Render a styled semi-transparent HUD card on the frame.

    Returns the bottom y-coordinate of the drawn panel.
    """
    x, y = top_left
    line_h = 20
    padding = 10
    panel_h = line_h * (len(lines) + 1) + padding * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + panel_h), (20, 20, 25), -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    # Accent header bar & title
    cv2.rectangle(frame, (x, y), (x + width, y + 24), accent_color, -1)
    cv2.putText(
        frame,
        title,
        (x + 8, y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # Lines
    curr_y = y + 42
    for line in lines:
        text_color = (230, 230, 230)
        if line.startswith("\u2713") or line.startswith("[OK]") or "Balanced" in line or "Low" in line:
            text_color = (80, 230, 80)
        elif line.startswith("\u26a0") or line.startswith("[!]") or "Uneven" in line or "High" in line:
            text_color = (50, 100, 255)
        elif line.startswith("Quality") or line.startswith("Score"):
            text_color = (0, 240, 255)

        cv2.putText(
            frame,
            line,
            (x + padding, curr_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            text_color,
            1,
            cv2.LINE_AA,
        )
        curr_y += line_h

    # Card border
    cv2.rectangle(frame, (x, y), (x + width, y + panel_h), (80, 80, 90), 1)
    return y + panel_h


def draw_hud(
    frame: np.ndarray,
    m1_res: LowerBodyResult,
    m2_res: UpperBodyResult,
    m3_res: TemporalResult,
    fps: float,
    frame_idx: int,
) -> np.ndarray:
    """Render the full 3-module HUD overlay on the video frame."""
    h, w = frame.shape[:2]

    # --- Top Bar ---
    top_bar = frame.copy()
    cv2.rectangle(top_bar, (0, 0), (w, 32), (15, 15, 20), -1)
    cv2.addWeighted(top_bar, 0.85, frame, 0.15, 0, frame)

    if w >= 860:
        title_text = "AI GYM FORM CORRECTOR  |  MEMBER 1 + MEMBER 2 + MEMBER 3"
        cv2.putText(frame, title_text, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2, cv2.LINE_AA)
        stats_text = f"FPS: {fps:.1f}  |  Frame: {frame_idx}  |  [R] Reset  |  [Q] Quit"
        cv2.putText(frame, stats_text, (w - 380, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        title_text = "AI GYM FORM CORRECTOR"
        cv2.putText(frame, title_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 2, cv2.LINE_AA)
        stats_text = f"FPS: {fps:.0f} | [R] Reset | [Q] Quit"
        cv2.putText(frame, stats_text, (w - 210, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    # --- Calculate Composite Score if possible ---
    # Member 1 score estimate from feedback
    m1_score = 100.0
    if m1_res.feedback is not None and m1_res.feedback.messages:
        warnings = [m for m in m1_res.feedback.messages if m.startswith("\u26a0") or m.startswith("?")]
        m1_score = max(20.0, 100.0 - len(warnings) * 20.0)

    # Member 2 score
    m2_score = (
        m2_res.scores.get("upper_body_score_pct", 100.0)
        if (m2_res.scores and m2_res.is_detected)
        else 100.0
    )

    # Member 3 score
    m3_score = m3_res.quality_score if m3_res.has_data else 100.0

    # Composite: 35% Lower + 35% Upper + 30% Temporal
    composite_score = 0.35 * m1_score + 0.35 * m2_score + 0.30 * m3_score

    panel_w = min(310, max(240, int(w * 0.42)))
    left_x = 10
    right_x = w - panel_w - 10

    # --- Score Badge (Top Right) ---
    badge_x = right_x
    badge_y = 38
    badge_w = panel_w
    badge_h = 32
    cv2.rectangle(frame, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), (25, 25, 30), -1)
    cv2.rectangle(frame, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), (0, 200, 255), 2)
    cv2.putText(
        frame,
        f"OVERALL QUALITY: {composite_score:.1f}%",
        (badge_x + int(badge_w * 0.12), badge_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # --- Left Column: Member 1 & Member 2 ---
    # 1. MEMBER 1: LOWER BODY
    m1_lines: List[str] = [
        f"Exercise: {m1_res.exercise_type.name.replace('_', ' ').title()}",
    ]
    if m1_res.hold_seconds is not None:
        m1_lines.append(f"Hold Time: {m1_res.hold_seconds:.1f}s | Stage: {m1_res.stage_label}")
    else:
        m1_lines.append(f"Reps: {m1_res.rep_count if m1_res.rep_count is not None else 0}  |  Stage: {m1_res.stage_label}")

    if m1_res.angles is not None:
        m1_lines.append(f"L Knee: {m1_res.angles.left_knee:.0f}\u00b0   R Knee: {m1_res.angles.right_knee:.0f}\u00b0")
    else:
        m1_lines.append("Knee Angles: --")

    if m1_res.feedback is not None:
        if m1_res.feedback.depth is not None:
            m1_lines.append(f"Depth: {m1_res.feedback.depth.label}")
        if m1_res.feedback.symmetry is not None:
            sym_str = "Balanced" if m1_res.feedback.symmetry.is_balanced else "Uneven"
            m1_lines.append(f"Symmetry: {sym_str}")
        if m1_res.feedback.torso is not None:
            m1_lines.append(f"Torso Lean: {m1_res.feedback.torso.lean_angle:.0f}\u00b0")
        for msg in m1_res.feedback.messages:
            m1_lines.append(msg)
    elif not m1_res.is_detected:
        m1_lines.append("No lower body detected")

    bottom_m1 = draw_panel(
        frame,
        "MEMBER 1: LOWER-BODY SPATIAL",
        m1_lines,
        top_left=(left_x, 38),
        width=panel_w,
        accent_color=(0, 180, 240),
    )

    # 2. MEMBER 2: UPPER BODY
    m2_lines: List[str] = [
        f"Exercise: {m2_res.exercise_name}  |  Reps: {m2_res.rep_count}",
    ]
    if m2_res.features is not None:
        f = m2_res.features
        m2_lines.append(f"Elbows: L {f['left_elbow_angle']:.0f}\u00b0  R {f['right_elbow_angle']:.0f}\u00b0 (Diff: {f['symmetry_diff']:.0f}\u00b0)")
        m2_lines.append(f"Shoulders: L {f['left_shoulder_angle']:.0f}\u00b0  R {f['right_shoulder_angle']:.0f}\u00b0")
        m2_lines.append(f"Torso: {f['torso_angle']:.0f}\u00b0  |  Neck: {f['neck_angle']:.0f}\u00b0")
    else:
        m2_lines.append("Upper-Body Features: --")

    if m2_res.scores is not None:
        s = m2_res.scores
        m2_lines.append(f"Shoulder Stability: {s['shoulder_stability_10']}/10  |  Neck: {s['neck_alignment_10']}/10")
        m2_lines.append(f"Upper-Body Form Score: {s['upper_body_score_pct']:.0f}%")

    for msg in m2_res.feedback_messages:
        m2_lines.append(msg)

    draw_panel(
        frame,
        "MEMBER 2: UPPER-BODY SPATIAL",
        m2_lines,
        top_left=(left_x, bottom_m1 + 8),
        width=panel_w,
        accent_color=(180, 120, 0),
    )

    # --- Right Column: Member 3 ---
    m3_lines: List[str] = [
        f"History Buffer: {m3_res.frames_buffered} frames",
    ]
    if m3_res.has_data:
        m3_lines.append(f"Range of Motion (ROM): {m3_res.rom_degrees:.1f}\u00b0")
        m3_lines.append(f"Knee Angle Range: {m3_res.min_angle:.0f}\u00b0 - {m3_res.max_angle:.0f}\u00b0")
        m3_lines.append(f"Symmetry Score: {m3_res.symmetry_score:.1f} / 100")
        m3_lines.append(f"Postural Stability: {m3_res.stability_score:.1f} / 100")
        m3_lines.append(f"Movement Smoothness: {m3_res.smoothness_score:.1f} / 100")
        m3_lines.append(f"Rep Consistency: {m3_res.consistency_score:.1f} / 100")
        m3_lines.append(f"Fatigue Level: {m3_res.fatigue_level}")
        m3_lines.append(f"Quality Score: {m3_res.quality_score:.1f} / 100")
    else:
        m3_lines.append("Collecting frames for analytics...")
        m3_lines.append(f"Need {15 - m3_res.frames_buffered} more frames to begin.")

    draw_panel(
        frame,
        "MEMBER 3: TEMPORAL POSE ANALYTICS",
        m3_lines,
        top_left=(right_x, badge_y + badge_h + 8),
        width=panel_w,
        accent_color=(60, 200, 100),
    )

    return frame


def run_app(
    video_path: Optional[str] = None,
    camera_id: int = 0,
    flip_horizontal: bool = True,
    window_size: int = 90,
    headless: bool = False,
    max_frames: Optional[int] = None,
) -> None:
    """Main application loop."""
    print("=" * 60)
    print("AI Gym Form Corrector — Unified Real-Time System")
    print("=" * 60)
    print(f"Video Source : {video_path if video_path else f'Webcam (ID: {camera_id})'}")
    print(f"Temporal Window : {window_size} frames")
    print("Starting pipeline...")

    # Resolve video path if provided
    if video_path and not os.path.isabs(video_path):
        if not os.path.exists(video_path):
            parent_candidate = os.path.abspath(os.path.join(os.getcwd(), "..", video_path))
            child_candidate = os.path.abspath(os.path.join(os.getcwd(), os.path.basename(video_path)))
            if os.path.exists(parent_candidate):
                video_path = parent_candidate
            elif os.path.exists(child_candidate):
                video_path = child_candidate
    source = video_path if video_path else camera_id
    camera = Camera(source=source)
    try:
        camera.open()
    except RuntimeError as e:
        print(f"\n[Error] {e}")
        if video_path:
            print("Tip: Provide the path to a real video file (e.g. 'test_squat.mp4' or 'C:/path/to/workout.mp4').")
            print("To use your live webcam instead, run without the --video argument: 'python app.py'")
        return

    # Initialize ONE Shared Pose Engine
    pose_engine = SharedPoseEngine()

    # Initialize Three Member Adapters
    m1_lower = LowerBodyModule()
    m2_upper = UpperBodyModule()
    m3_temporal = TemporalAnalyticsModule(window_size=window_size, min_frames=15, update_interval=1)

    fps_tracker = FPSTracker()
    window_name = "AI Gym Form Corrector — Unified Biomechanics & Temporal Analytics"
    frame_idx = 0

    target_frame_seconds = (
        1.0 / camera.get_source_fps()
        if camera.is_file_source() and camera.get_source_fps() > 0
        else 0.0
    )

    try:
        while True:
            loop_start = time.monotonic()
            frame = camera.read_frame()

            if frame is None:
                if camera.is_file_source():
                    print("Reached end of video file.")
                    break
                print("Warning: Failed to capture camera frame. Retrying...")
                time.sleep(0.01)
                continue

            frame_idx += 1
            h, w = frame.shape[:2]
            timestamp_sec = frame_idx * 0.033

            # --- STEP 1: ONE MediaPipe Inference Call ---
            raw_landmarks = pose_engine.process(frame)

            # --- STEP 2: Dispatch to Member 1 (Lower Body) ---
            m1_result = m1_lower.process(raw_landmarks)

            # --- STEP 3: Dispatch to Member 2 (Upper Body) ---
            m2_result = m2_upper.process(raw_landmarks, w, h)

            # --- STEP 4: Dispatch to Member 3 (Temporal Analytics) ---
            m3_result = m3_temporal.process(frame_idx, timestamp_sec, raw_landmarks)

            # --- STEP 5: Draw Skeletons ---
            if m2_result.is_detected and m2_result.points is not None:
                frame = m2_upper.draw_skeleton(frame, m2_result.points)

            if m1_result.is_detected and raw_landmarks is not None:
                # Draw lower body skeleton lines
                lower_indices = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
                lower_pts = {
                    idx: (int(raw_landmarks[idx].x * w), int(raw_landmarks[idx].y * h))
                    for idx in lower_indices
                }
                connections = [
                    (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
                    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)
                ]
                for p1_i, p2_i in connections:
                    cv2.line(frame, lower_pts[p1_i], lower_pts[p2_i], (0, 200, 255), 2, cv2.LINE_AA)
                for pt in lower_pts.values():
                    cv2.circle(frame, pt, 4, (0, 255, 255), -1)

            # --- STEP 6: Draw Unified 3-Module HUD ---
            fps = fps_tracker.tick()
            frame = draw_hud(frame, m1_result, m2_result, m3_result, fps, frame_idx)

            # --- STEP 7: Display or Headless output ---
            if not headless:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                    print("Exiting on user request.")
                    break
                elif key in (ord("r"), ord("R")):
                    print("Resetting all modules stats...")
                    m1_lower.reset()
                    m2_upper.reset()
                    m3_temporal.reset()

            if max_frames is not None and frame_idx >= max_frames:
                print(f"Reached max requested frames ({max_frames}).")
                break

            # Frame rate pacing for video files
            if target_frame_seconds > 0:
                elapsed = time.monotonic() - loop_start
                remaining = target_frame_seconds - elapsed
                if remaining > 0:
                    time.sleep(remaining)

    finally:
        pose_engine.close()
        camera.release()
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print("WORKOUT SESSION SUMMARY REPORT")
        print("=" * 60)
        print(f"Total Frames Analyzed : {frame_idx}")
        print("\n[MEMBER 1: LOWER BODY BIOMECHANICS]")
        print(f"  Primary Exercise    : {m1_lower.active_exercise.name.replace('_', ' ').title()}")
        if m1_lower.rep_counter is not None:
            print(f"  Completed Reps      : {m1_lower.rep_counter.rep_count}")
        elif m1_lower.hold_tracker is not None:
            print(f"  Hold Time           : {m1_lower.hold_tracker.best_hold_seconds:.1f}s")
        
        print("\n[MEMBER 2: UPPER BODY BIOMECHANICS]")
        print(f"  Upper Body Movement : {m2_upper.exercise_name}")
        print(f"  Upper Body Reps     : {m2_upper.rep_count}")
        if m2_upper.last_result if hasattr(m2_upper, 'last_result') else False:
            pass

        print("\n[MEMBER 3: TEMPORAL POSE ANALYTICS]")
        if m3_temporal.last_result.has_data:
            r = m3_temporal.last_result
            print(f"  Range of Motion (ROM): {r.rom_degrees:.1f}\u00b0 (Min: {r.min_angle:.0f}\u00b0, Max: {r.max_angle:.0f}\u00b0)")
            print(f"  Bilateral Symmetry  : {r.symmetry_score:.1f} / 100")
            print(f"  Postural Stability  : {r.stability_score:.1f} / 100")
            print(f"  Movement Smoothness : {r.smoothness_score:.1f} / 100")
            print(f"  Rep Consistency     : {r.consistency_score:.1f} / 100")
            print(f"  Fatigue Trend       : {r.fatigue_level}")
            print(f"  Quality Score       : {r.quality_score:.1f} / 100")
        else:
            print("  (Session ended before minimum 15 frames for temporal analytics)")

        print("=" * 60)
        print("Application closed cleanly.\n")


def _browse_for_video_file() -> Optional[str]:
    """Open a native OS file-browser dialog to select a video file."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select a workout video file to analyse",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return path or None
    except Exception:
        typed = input("Enter the full path to your video file: ").strip().strip('"')
        return typed or None


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Gym Form Corrector — Unified System")
    parser.add_argument("--video", type=str, default=None, help="Path to video file (optional)")
    parser.add_argument("--select", action="store_true", help="Open a file browser dialog to pick a video file")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default 0)")
    parser.add_argument("--window-size", type=int, default=90, help="Temporal history window size in frames (default 90)")
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal flip for webcam")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window (for automated testing)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (for benchmarks/testing)")
    args = parser.parse_args()

    video_source = args.video
    if args.select and not video_source:
        print("Opening file browser dialog...")
        video_source = _browse_for_video_file()
        if not video_source:
            print("No file selected. Exiting.")
            return

    run_app(
        video_path=video_source,
        camera_id=args.camera,
        flip_horizontal=not args.no_flip,
        window_size=args.window_size,
        headless=args.headless,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
