# UGV Collision Avoidance Auto-Annotation Pipeline

This project provides a robust, production-grade pipeline for automating collision avoidance annotations. It is designed to work seamlessly across different workstations with a single "One-Click" command.

## 🚀 One-Click Pipeline (Recommended)

The easiest way to process your video is to use the master script. It handles everything: finding the video, extracting frames, runing detection/tracking, and generating all data formats.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python run_full_annotation.py
```

### What this script does:
1.  **Frame Extraction**: Converts your video (e.g., `Collision.mp4`) into high-quality images.
2.  **Object Detection**: Uses YOLOv8 to identify cars, trucks, pedestrians, and obstacles.
3.  **Obstacle Tracking**: Assigns unique IDs to objects so you can track them across frames.
4.  **Multi-Format Export**: Generates `JSON`, `XML`, and `CSV` files ready for VLM/VLA training.
5.  **Visual Verification**: Saves annotated images with bounding boxes drawn.

---

## 📂 Project Structure

- **`run_full_annotation.py`**: The main entry point for the pipeline.
- **`annotate_video.py`**: Core engine for detection and tracking (supports video & images).
- **`scripts/01_extract_frames.py`**: Tool for converting video to frame sequences.
- **`datasets/`**:
  - `annotations/`: Where your CSV/JSON/XML data files are saved.
  - `frames/`: Where the extracted image sequences are stored.
  - `annotated_videos/`: Visual results with bounding boxes.
- **`config.yaml`**: centralized configuration for detection thresholds and path management.

## 📦 Shifting to a New Machine

This project is fully portable and "Git-ready". To deploy on a different Linux or Windows workstation:

1.  **Copy the folder** (excluding large video files if preferred).
2.  **Ensure Python is installed** (3.8+).
3.  **Run Pipeline**:
    ```bash
    pip install -r requirements.txt
    python run_full_annotation.py
    ```

## 📊 CSV Format for VLM Training

The CSV output in `datasets/annotations/` is structured specifically for Vision-Language Model training:

| Column | Description |
| :--- | :--- |
| `frame_id` | Sequential ID of the frame |
| `timestamp_sec` | Exact time code in the video |
| `object_id` | Persistent ID (tracking) across frames |
| `class` | Object type (car, pedestrian, etc.) |
| `center_x/y` | Normalized coordinates of object center |
| `height/width` | Dimensions of the bounding box |

## 🛠️ Configuration

You can tune the pipeline behavior in `config.yaml`:
- **`frame_skip`**: Extract every Nth frame (default 30 for 1fps).
- **`model`**: Choose from `yolov8n.pt` (fast) to `yolov8m.pt` (accurate).
- **`device`**: Set to `cpu` or `cuda` (if you have an NVIDIA GPU).
