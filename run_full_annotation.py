#!/usr/bin/env python3
"""
🎬 AUTO-ANNOTATION PIPELINE 🎬
------------------------------
This script is your "One-Click" solution to prepare your video dataset.

It does the heavy lifting for you:
1.  🔍 SCAN: Finds your video files in the 'datasets/raw_videos' folder.
2.  ✂️ SPLIT: Extracts individual frames from your videos (so the AI can look at them one by one).
3.  🤖 DETECT: Uses a smart AI model (YOLO) to find objects like cars, people, and trucks.
4.  📝 WRITE: Saves the results into clean CSV, JSON, and YOLO-ready text files.

Usage:
    python run_full_annotation.py
"""

import os
import sys
import subprocess
from pathlib import Path

def install_dependencies():
    """
    📦 Dependency Check
    Checks if you have all the necessary tools installed.
    If not, it automatically installs them from requirements.txt.
    """
    print("--- 📦 Checking System Dependencies ---")
    try:
        import ultralytics
        import cv2
        import pandas
        print("✅ Great! All dependencies are ready.")
    except ImportError:
        print("🛠️  Installing missing tools... (this might take a minute)")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Auto-Annotation Pipeline")
    parser.add_argument("--input", help="Optional: Path to a specific video file you want to process.")
    args = parser.parse_args()

    # 1️⃣ Setup Environment
    # First, let's make sure your computer has the right tools.
    install_dependencies()
    
    # Load config to get paths
    import yaml
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_root = config.get('data_root', 'data')
    splits = config.get('splits', ['train', 'val', 'test'])
    dirs = config.get('dirs', {})
    
    # Create main data directory if it doesn't exist
    if not os.path.exists(data_root):
        print(f"Creating project structure in '{data_root}/'...")
        for split in splits:
             # Create data/train/videos, etc.
             video_dir = os.path.join(data_root, split, dirs.get('videos', 'videos'))
             os.makedirs(video_dir, exist_ok=True)
        
        print("\n✅ Project structure created!")
        print(f"Please drop your videos into: {data_root}/train/{dirs.get('videos', 'videos')}/")
        sys.exit(0)

    videos_found = False

    # 2️⃣ Process Each Dataset Split
    for split in splits:
        # Define paths for this split
        curr_split_dir = os.path.join(data_root, split)
        videos_dir = os.path.join(curr_split_dir, dirs.get('videos', 'videos'))
        images_dir = os.path.join(curr_split_dir, dirs.get('images', 'images'))
        annotations_dir = os.path.join(curr_split_dir, dirs.get('annotations', 'annotations'))
        
        # skip if video folder doesn't exist or is empty
        if not os.path.exists(videos_dir) or not os.listdir(videos_dir):
            continue

        videos_found = True
        print(f"\n🎥 --- Processing '{split.upper()}' Dataset ---")
        
        # Step 1: Frame Extraction
        print(f"   ► Step 1: Extracting individual frames from videos...")
        extract_cmd = [
            sys.executable, 
            "scripts/extract_frames.py", 
            "--input_dir", videos_dir,
            "--output_dir", images_dir,
            "--frame_skip", str(config['processing']['frame_skip'])
        ]
        subprocess.run(extract_cmd, check=True)

        # Step 2: AI Annotation
        print(f"   ► Step 2: Running AI detection on frames...")
        cmd = [
            sys.executable, 
            "annotate_video.py", 
            "--input", images_dir, 
            "--output", annotations_dir,
            "--split_dir", curr_split_dir  # Pass the split root so annotator can save labels/viz there
        ]
        subprocess.run(cmd, check=True)

    if not videos_found:
        print("\n❌ Help! I couldn't find any videos.")
        print(f"Please put your video files (.mp4, .avi) inside:")
        for split in splits:
            print(f"   - {data_root}/{split}/{dirs.get('videos', 'videos')}/")
        sys.exit(1)

    # 3️⃣ Success!
    print("\n" + "="*60)
    print("✅ PIPELINE FINISHED! Your data is ready.")
    print("="*60)
    for split in splits:
        if os.path.exists(os.path.join(data_root, split, dirs.get('videos', 'videos'))):
            print(f"📂 {split.upper()} Data: {data_root}/{split}/")
    print("="*60)
    print("Next Step: Use these files to train your model!")

if __name__ == "__main__":
    main()
