"""
main.py
========

Entry point for Module 1 — Lower Body Vision Analysis.

Wires together the full real-time pipeline:

    Camera -> PoseDetector -> angle computation -> exercise classification
    -> RepCounter / HoldTracker -> feedback assessment -> overlay render

Run with:  python main.py                     (live webcam)
       or  python main.py --video path/to/clip.mp4   (video file)
Press 'q' to quit, 'r' to reset the current rep counter or hold timer.
"""

from __future__ import annotations
import argparse
import time

import cv2

from config import DISPLAY_CONFIG
from camera import Camera
from pose_detector import PoseDetector
from exercise_detector import ExerciseType, compute_joint_angles, classify_exercise
from rep_counter import RepCounter, HoldTracker
from feedback import assess_frame, FeedbackResult


# Exercises that use discrete rep counting vs. continuous hold timing.
_HOLD_BASED_EXERCISES = (ExerciseType.WALL_SIT,)


class FPSTracker:
    """Simple exponential-moving-average FPS counter."""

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
            self._fps = alpha * self._fps + (1 - alpha) * instant_fps
        return self._fps


def _draw_text_block(frame, lines: list[str], origin: tuple[int, int]) -> None:
    """Draw a semi-transparent panel with a list of text lines."""
    cfg = DISPLAY_CONFIG
    x, y = origin
    line_h = cfg.line_height_px
    panel_h = line_h * len(lines) + 20
    panel_w = 340

    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 10, y - 25), (x + panel_w, y + panel_h - 25), (0, 0, 0), -1)
    cv2.addWeighted(overlay, cfg.overlay_panel_alpha, frame, 1 - cfg.overlay_panel_alpha, 0, frame)

    for i, line in enumerate(lines):
        color = cfg.text_color_bgr
        if line.startswith("\u2713"):
            color = cfg.success_color_bgr
        elif line.startswith("\u26a0"):
            color = cfg.warning_color_bgr
        cv2.putText(
            frame, line, (x, y + i * line_h),
            cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, color, cfg.font_thickness, cv2.LINE_AA,
        )


def _build_overlay_lines(
    exercise_type: ExerciseType,
    rep_count: int | None,
    hold_seconds: float | None,
    stage_label: str,
    angles,
    feedback: FeedbackResult | None,
    fps: float,
) -> list[str]:
    """Assemble the ordered list of overlay text lines for the current frame."""
    lines: list[str] = [f"Exercise: {exercise_type.name.replace('_', ' ').title()}"]

    if exercise_type in _HOLD_BASED_EXERCISES:
        lines.append(f"Hold Time: {hold_seconds:.1f}s" if hold_seconds is not None else "Hold Time: --")
    else:
        lines.append(f"Reps: {rep_count if rep_count is not None else 0}")
        lines.append(f"Stage: {stage_label}")

    if angles is not None:
        lines.append(f"L Knee: {angles.left_knee:.0f} deg   R Knee: {angles.right_knee:.0f} deg")

    if feedback is not None:
        if feedback.depth is not None:
            lines.append(f"Depth: {feedback.depth.label}")
        if feedback.symmetry is not None:
            status = "Balanced" if feedback.symmetry.is_balanced else "Uneven"
            lines.append(f"Symmetry: {status}")
        if feedback.foot_placement is not None:
            lines.append(f"Stance: {feedback.foot_placement.label}")
        if feedback.torso is not None:
            lines.append(f"Torso Lean: {feedback.torso.lean_angle:.0f} deg")

    lines.append(f"FPS: {fps:.1f}")

    if feedback is not None:
        lines.extend(feedback.messages)

    return lines


def run(video_path: str | None = None) -> None:
    """Main real-time loop.

    Args:
        video_path: If provided, reads frames from this video file
            instead of opening a live webcam.
    """
    pose_detector = PoseDetector()
    fps_tracker = FPSTracker()

    active_exercise: ExerciseType = ExerciseType.UNKNOWN
    rep_counter: RepCounter | None = None
    hold_tracker: HoldTracker | None = None

    window_name = "AI Fitness Assistant - Module 1: Lower Body Analysis"
    source_label = f"Video: {video_path}" if video_path else "Live Webcam"
    print(f"Starting Module 1 ({source_label}). Press 'q' to quit, 'r' to reset.")

    with Camera(source=video_path) as camera:
        # Pace playback to roughly match the source video's native FPS so
        # it doesn't just blast through frames as fast as the CPU allows.
        target_frame_seconds = (
            1.0 / camera.get_source_fps() if camera.is_file_source() and camera.get_source_fps() > 0 else 0.0
        )

        try:
            while True:
                loop_start = time.monotonic()
                frame = camera.read_frame()

                if frame is None:
                    if camera.is_file_source():
                        print("Reached end of video file.")
                        break
                    print("Warning: failed to read frame from camera. Retrying...")
                    continue

                landmarks = pose_detector.process(frame)
                frame = pose_detector.draw_skeleton(frame)

                angles = None
                exercise_type = ExerciseType.UNKNOWN
                feedback = None
                rep_count = None
                hold_seconds = None
                stage_label = "-"

                if landmarks is not None and landmarks.is_complete():
                    angles = compute_joint_angles(landmarks)

                    if angles is not None:
                        exercise_type = classify_exercise(landmarks, angles)

                        # Re-instantiate the appropriate tracker whenever the
                        # detected exercise changes, so counts/timers don't
                        # bleed between different exercises.
                        if exercise_type != active_exercise:
                            active_exercise = exercise_type
                            if exercise_type in _HOLD_BASED_EXERCISES:
                                hold_tracker = HoldTracker()
                                rep_counter = None
                            elif exercise_type in (
                                ExerciseType.SQUAT, ExerciseType.LUNGE,
                                ExerciseType.CALF_RAISE, ExerciseType.GLUTE_BRIDGE,
                            ):
                                rep_counter = RepCounter(exercise_type=exercise_type)
                                hold_tracker = None
                            else:
                                rep_counter = None
                                hold_tracker = None

                        if rep_counter is not None:
                            rep_count = rep_counter.update(angles, landmarks)
                            stage_label = rep_counter.stage.name
                        elif hold_tracker is not None:
                            hold_seconds = hold_tracker.update(angles)
                            stage_label = "Holding" if hold_tracker.is_holding else "Not in position"

                        feedback = assess_frame(landmarks, angles, exercise_type)

                fps = fps_tracker.tick()
                overlay_lines = _build_overlay_lines(
                    exercise_type=exercise_type,
                    rep_count=rep_count,
                    hold_seconds=hold_seconds,
                    stage_label=stage_label,
                    angles=angles,
                    feedback=feedback,
                    fps=fps,
                )
                _draw_text_block(frame, overlay_lines, origin=(20, 40))

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    if rep_counter is not None:
                        rep_counter.reset()
                    if hold_tracker is not None:
                        hold_tracker.reset()

                # For video files, sleep off any remaining time in this
                # frame's budget so playback runs at roughly real speed
                # instead of as fast as the CPU can decode frames.
                if target_frame_seconds > 0:
                    elapsed = time.monotonic() - loop_start
                    remaining = target_frame_seconds - elapsed
                    if remaining > 0:
                        time.sleep(remaining)

        finally:
            pose_detector.close()
            cv2.destroyAllWindows()


def _browse_for_video_file() -> str | None:
    """Open a native file-browser dialog so the user can 'upload' a video
    file. Falls back to a typed path if tkinter isn't available (e.g. on
    a minimal Linux install without a display)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()               # hide the empty root window
        root.attributes("-topmost", True)  # bring the dialog to the front
        path = filedialog.askopenfilename(
            title="Select a video file to analyse",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return path or None
    except Exception:
        # No display / tkinter unavailable — fall back to a typed path.
        typed = input("Enter the full path to your video file: ").strip().strip('"')
        return typed or None


def _prompt_for_source(cli_video: str | None) -> str | None:
    """Decide the video source. An explicit --video CLI argument always
    wins (useful for scripting); otherwise ask interactively.

    Returns:
        None to use the live webcam, or a file path string to analyse
        a video file instead.
    """
    if cli_video is not None:
        return cli_video

    print("\nAI Fitness Assistant - Module 1: Lower Body Analysis")
    print("  1. Use live webcam")
    print("  2. Upload a video file")
    choice = input("Choose an option [1/2] (default: 1): ").strip()

    if choice == "2":
        video_path = _browse_for_video_file()
        if not video_path:
            print("No file selected — falling back to live webcam.")
            return None
        return video_path

    return None  # default: webcam


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Fitness Assistant - Module 1: Lower Body Vision Analysis"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a video file to analyse instead of the live webcam.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    video_path = _prompt_for_source(args.video)
    run(video_path=video_path)
