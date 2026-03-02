# Auto-Annotation Tool for Video Datasets

A powerful, automated pipeline to generate object detection and tracking annotations from raw video footage.
Designed for ease of use: **Just drop your videos in, run one command, and get a complete dataset.**

## 🚀 Key Features

- **Automated Object Detection**: Uses YOLOv8 (auto-downloads models).
- **Structure**: Automatically stays organized in a `data/` folder structure.
- **Multi-Format Export**:
    - **YOLO** (`.txt`) - Ready for training.
    - **JSON** - Full metadata.
    - **CSV** - Flattened statistics.
    - **XML** - Pascal VOC style.
- **Visual Validation**: See exactly what the AI detected with overlaid bounding boxes.

## 📂 Simplified Project Structure

The tool organizes everything into a single `data/` folder for you:

```
data/
├── train/
│   ├── videos/        <-- INPUT: Put your training videos here
│   ├── images/        <-- OUTPUT: Extracted frames
│   ├── labels/        <-- OUTPUT: YOLO .txt files (for training)
│   ├── annotations/   <-- OUTPUT: JSON/CSV files (metadata)
│   └── visualization/ <-- OUTPUT: Annotated videos/images
│
├── val/               <-- Same structure for validation data
│   ├── videos/
│   └── ...
│
└── test/              <-- Same structure for testing data
```

## 🛠️ Setup

1.  **Clone the repository**
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🚦 Usage in 3 Steps

### 1. Run the script once to create folders
```bash
python3 run_full_annotation.py
```
*It will create the `data/` folder structure for you and then exit.*

### 2. Add your Data
Drop your video files (`.mp4`, `.avi`, etc.) into:
-   `data/train/videos/`
-   `data/val/videos/`

### 3. Run the script again
```bash
python3 run_full_annotation.py
```
*Sit back and relax! The tool will:*
1.  Extract frames from your videos.
2.  Detect objects using AI.
3.  Save all annotations and visual proofs in the corresponding folders.

## ⚙️ Configuration (Optional)

Check `config.yaml` if you want to change:
-   **Classes**: What objects to detect (car, person, etc.).
-   **Model**: Use a stronger model (e.g., `yolov8m.pt`) for better accuracy.
-   **Frame Skip**: Process fewer frames to save time.

## 🧪 Testing
 
This project includes a robust test suite to ensure stability. You can verify the entire pipeline (frame extraction -> detection -> export) by running:
 
```bash
python3 -m unittest tests/test_pipeline.py
```
 
## 🤝 Contributing

Open source and ready for your contributions! Fork and submit a PR...

## 📄 License

[MIT License](LICENSE)
