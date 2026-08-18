# Pretrained Computer Vision Models

This directory contains the MediaPipe Tasks API pose estimation models used by the **AI Gym Form Corrector**.

---

## 1. Model Files & Download Links

The pipeline uses Google MediaPipe's **PoseLandmarker** `.task` model files (combining pose detector + 33-landmark regressor in TensorFlow Lite float16 format).

| Model Variant | File Name | Size | Speed (CPU) | Accuracy | Download Link |
|---|---|---|---|---|---|
| **Lite (Default)** | `pose_landmarker_lite.task` | **5.7 MB** | ~14 ms (~70 FPS) | High | [Download Lite Model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) |
| **Full** | `pose_landmarker_full.task` | **9.1 MB** | ~22 ms (~45 FPS) | Very High | [Download Full Model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task) |
| **Heavy** | `pose_landmarker_heavy.task` | **29.8 MB** | ~48 ms (~20 FPS) | Maximum | [Download Heavy Model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task) |

> **Note:** The `pose_landmarker_lite.task` (~5.7 MB) is bundled directly in this repository and is also configured to automatically download on first run if missing via `pose_detector.py`.

---

## 2. Automatic Download & Configuration

If running in a fresh environment or container where the model file is not present, `pose_detector._ensure_model_downloaded()` will automatically fetch it from Google Cloud Storage:

```python
# In config.py:
@dataclass(frozen=True)
class PoseModelConfig:
    model_path: str = "models/pose_landmarker_lite.task"
    model_download_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
```

To switch to the **Full** or **Heavy** variant, simply update `model_path` and `model_download_url` in `config.py`.
