# Quick Start Guide

## The Easiest Way to Run

If your video is named `Collision.mp4`, just run:
```bash
python run_full_annotation.py
```

### Step-by-Step Breakdown (Automated)

1.  **Setup**: The script installs required Python packages.
2.  **Extract**: It converts the video into frames (saved in `datasets/frames/`).
3.  **Annotate**: It runs YOLOv8 detection on those frames.
4.  **Export**: It creates your CSV, JSON, and XML files (saved in `datasets/annotations/`).

---

## Technical Details

If you need to customize the run:

### Running on a Custom Video
```bash
python run_full_annotation.py --input my_video.mp4
```

### Changing Configuration
Edit **`config.yaml`** to change:
- **`frame_skip`**: How many frames to skip (e.g., skip 15 for 2fps).
- **`model`**: Which YOLO version to use.
- **`device`**: Set to `cuda` for high-speed GPU processing.

### Validating Results
Once the script finishes, you can see the results with bounding boxes here:
`datasets/annotated_videos/annotated_images/`

### CSV Output (VLM Ready)
The primary training data is produced here:
`datasets/annotations/Collision.csv`
