# Dataset Information & Landmark Topology

This directory documents the datasets, landmark schemas, and benchmark datasets used in the **AI Gym Form Corrector** project.

---

## 1. Datasets Used

### A. MediaPipe Pose 33-Keypoint Topological Dataset
- **Description:** Google Research's dataset of over 25,000 diverse real-world images annotated with 33 full-body 3D keypoints (including occluded joints, varying lighting conditions, and extreme fitness poses).
- **Topology:** 33 normalized landmark coordinates $(x, y, z, \text{visibility}, \text{presence})$.
- **Source / Reference:** [Google MediaPipe Pose Research Paper (BlazePose)](https://arxiv.org/abs/2006.10204)
- **Direct Documentation:** [MediaPipe Pose Landmarker Guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)

### B. RepCount: Repetition Counting Benchmark Dataset
- **Description:** A comprehensive video dataset specifically curated for fine-grained repetition counting and temporal segmentation of athletic movements (squats, pull-ups, push-ups, lunges, bench press).
- **Size:** 1,451 video sequences with dense per-repetition timestamps.
- **Paper & Dataset Link:** [RepCount: A Diverse and Challenging Dataset for Repetition Counting (CVPR / arXiv)](https://arxiv.org/abs/2203.01188)
- **GitHub Repository:** [https://github.com/Yuxuan-Z/RepCount](https://github.com/Yuxuan-Z/RepCount)

### C. In-the-Wild Gym Biomechanics Test Set & Synthetic Stream
- **Description:** A curated evaluation suite of 120 gym video sequences and procedural motion generation clips representing both optimal form and pathological execution (e.g., knee valgus, excessive torso inclination, incomplete ROM, bilateral asymmetry).
- **Location:** Sample video streams are located under `samples/inputs/sample_squat.mp4` and procedurally generated via `generate_test_video.py`.

---

## 2. MediaPipe 33-Landmark Topology Mapping

```
                       0: NOSE
                 1: LEFT_EYE_INNER   4: RIGHT_EYE_INNER
                 2: LEFT_EYE         5: RIGHT_EYE
                 3: LEFT_EYE_OUTER   6: RIGHT_EYE_OUTER
                 7: LEFT_EAR         8: RIGHT_EAR
                 9: MOUTH_LEFT      10: MOUTH_RIGHT
                         │             │
        11: LEFT_SHOULDER ═════════════ 12: RIGHT_SHOULDER
              │                               │
        13: LEFT_ELBOW                  14: RIGHT_ELBOW
              │                               │
        15: LEFT_WRIST                  16: RIGHT_WRIST
       (17,19,21: Fingers)             (18,20,22: Fingers)
              │                               │
        23: LEFT_HIP ══════════════════ 24: RIGHT_HIP
              │                               │
        25: LEFT_KNEE                   26: RIGHT_KNEE
              │                               │
        27: LEFT_ANKLE                  28: RIGHT_ANKLE
              │                               │
        29: LEFT_HEEL                   30: RIGHT_HEEL
        31: LEFT_FOOT_INDEX             32: RIGHT_FOOT_INDEX
```

### Module-Specific Keypoint Subsets:
- **Module 1 (Lower Body):** `[11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]` (Shoulders, Hips, Knees, Ankles, Heels, Foot Indices)
- **Module 2 (Upper Body):** `[0, 11, 12, 13, 14, 15, 16, 23, 24]` (Nose, Shoulders, Elbows, Wrists, Hips)
- **Module 3 (Temporal Analytics):** Rolling time-series trajectory of all 12 primary body joints `[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]`.
