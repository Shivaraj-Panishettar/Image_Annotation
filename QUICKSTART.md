# Quick Start Guide

## 1. Setup
```bash
git clone <your-repo>
cd Annotate
pip install -r requirements.txt
```

## 2. Initialize
Run the script once to create the project folders:
```bash
python run_full_annotation.py
```

## 3. Add Data
You will now see a `data/` folder. Add your videos:

- **Training videos** -> `data/train/videos/`
- **Validation videos** -> `data/val/videos/`

## 4. Annotate
Run the script again:
```bash
python run_full_annotation.py
```

## 5. Done!
Your dataset is ready in:
- `data/train/images` (Frames)
- `data/train/labels` (YOLO Labels)
- `data/train/annotations` (JSON/CSV)
- `data/train/visualization` (Visual proof)
