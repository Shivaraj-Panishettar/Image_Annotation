# Deployment Guide - UGV Auto-Annotation Script

This guide provides step-by-step instructions for deploying the annotation script on a new Linux or Windows workstation.

## Prerequisites

- Python 3.8 or higher
- Internet connection (for initial model download)
- Sufficient storage (500MB for dependencies)

## Deployment Steps

### Linux Workstation

#### 2. Setup and Run Pipeline

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Run the master pipeline (auto-installs requirements and processes video)
python run_full_annotation.py
```

#### 3. Verify Installation

```bash
# Test import
python -c "from ultralytics import YOLO; import cv2; print('OK')"

# Check YOLO model download
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print('Model ready')"
```

#### 4. Test Run

```bash
# Create test structure
mkdir -p datasets/{raw_videos,annotations,annotated_videos}

# Place a test video
cp /path/to/test_video.mp4 datasets/raw_videos/

# Run annotation
python annotate_video.py --input datasets/raw_videos/test_video.mp4

# Check outputs
ls datasets/annotations/
ls datasets/annotated_videos/
```

### Windows Workstation

#### 1. Transfer Files

**Option A: Download ZIP**
```powershell
# Extract to desired location
Expand-Archive -Path ugv_annotator.zip -DestinationPath C:\UGV_Annotator
cd C:\UGV_Annotator
```

**Option B: Git Clone**
```powershell
git clone https://github.com/your-repo/ugv-annotator.git
cd ugv-annotator
```

#### 2. Setup Python Environment

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Verify Installation

```powershell
# Test import
python -c "from ultralytics import YOLO; import cv2; print('OK')"

# Download model
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print('Model ready')"
```

#### 4. Test Run

```powershell
# Create directories
New-Item -ItemType Directory -Force -Path datasets\raw_videos,datasets\annotations,datasets\annotated_videos

# Copy test video
Copy-Item "C:\path\to\test_video.mp4" "datasets\raw_videos\"

# Run annotation
python annotate_video.py --input datasets\raw_videos\test_video.mp4

# Check outputs
dir datasets\annotations\
dir datasets\annotated_videos\
```

## Configuration for Different Environments

### CPU-Only Machine
```yaml
# config.yaml
detection:
  model: "yolov8n.pt"  # Fastest model
  device: "cpu"

processing:
  frame_skip: 2  # Process every 2nd frame
```

### GPU Machine (NVIDIA CUDA)
```yaml
# config.yaml
detection:
  model: "yolov8m.pt"  # More accurate model
  device: "cuda"

processing:
  frame_skip: 1  # Process every frame
  max_workers: 2  # Limit parallel jobs (GPU shares memory)
```

### High-Volume Processing
```yaml
# config.yaml
processing:
  max_workers: 8  # More parallel workers
  batch_size: 50

output:
  save_annotated_video: false  # Skip video to save time
  formats:
    - csv  # Only CSV for training
```

## Common Issues

### Issue: Module not found
```bash
# Solution: Activate virtual environment
source venv/bin/activate  # Linux
.\venv\Scripts\Activate.ps1  # Windows
```

### Issue: CUDA out of memory
```yaml
# Solution: Edit config.yaml
detection:
  model: "yolov8n.pt"  # Use smaller model
  device: "cpu"  # Fall back to CPU
```

### Issue: Slow processing
```yaml
# Solution 1: Skip frames
processing:
  frame_skip: 5  # Process every 5th frame

# Solution 2: Disable video output
output:
  save_annotated_video: false
```

### Issue: Model download fails
```bash
# Manual download
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
mkdir -p models
mv yolov8n.pt models/

# Update config
detection:
  model: "models/yolov8n.pt"
```

## Performance Benchmarks

| Hardware | Model | Video (1080p, 30s) | Processing Time |
|----------|-------|-------------------|-----------------|
| CPU (4 cores) | yolov8n | 900 frames | ~5 min |
| CPU (8 cores) | yolov8n | 900 frames | ~3 min |
| GPU (RTX 3060) | yolov8n | 900 frames | ~45s |
| GPU (RTX 3060) | yolov8m | 900 frames | ~2 min |

## Automation

### Batch Processing Script (Linux)

```bash
#!/bin/bash
# batch_annotate.sh

INPUT_DIR=$1
OUTPUT_DIR=${2:-"datasets/annotations"}

for video in "$INPUT_DIR"/*.mp4; do
    echo "Processing: $video"
    python annotate_video.py --input "$video" --output "$OUTPUT_DIR"
done

echo "Batch processing complete!"
```

Usage:
```bash
chmod +x batch_annotate.sh
./batch_annotate.sh /path/to/videos
```

### Schedule Regular Processing (Linux Cron)

```bash
# Edit crontab
crontab -e

# Add this line to process videos daily at 2 AM
0 2 * * * cd /path/to/ugv_annotator && source venv/bin/activate && python annotate_video.py --input /path/to/new_videos --recursive
```

## Maintenance

### Update YOLO Model
```bash
# Download newer model
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"

# Update config.yaml
detection:
  model: "yolov8s.pt"
```

### Update Dependencies
```bash
pip install --upgrade ultralytics opencv-python
```

### Backup Annotations
```bash
# Linux
tar -czf annotations_backup_$(date +%Y%m%d).tar.gz datasets/annotations/

# Windows
Compress-Archive -Path datasets\annotations -DestinationPath annotations_backup.zip
```

## Contact & Support

For issues or questions, refer to the main README.md or project documentation.
