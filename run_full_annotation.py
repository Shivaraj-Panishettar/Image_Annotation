#!/usr/bin/env python3
"""
ONE-CLICK UGV ANNOTATION PIPELINE
---------------------------------
This script automatically:
1. Finds your video (Collision.mp4)
2. Runs object detection and obstacle tracking
3. Generates JSON, XML, and CSV outputs
4. Saves an annotated video with bounding boxes
"""

import os
import sys
import subprocess
from pathlib import Path

def install_dependencies():
    """Install required packages if missing."""
    print("--- Verifying dependencies ---")
    try:
        import ultralytics
        import cv2
        import pandas
        print("Dependencies already installed.")
    except ImportError:
        print("Installing missing dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def find_video():
    """Find the Collision.mp4 video in the workspace."""
    search_paths = [
        "Collision.mp4",
        "datasets/raw_videos/train/Collision.mp4",
        "datasets/raw_videos/eval/Collision.mp4"
    ]
    
    for path in search_paths:
        if os.path.exists(path):
            return path
    
    # Global search if not in common spots
    print("Video not in standard location, searching workspace...")
    for path in Path(".").rglob("*.mp4"):
        if "Collision" in path.name:
            return str(path)
    
    return None

def main():
    import argparse
    parser = argparse.ArgumentParser(description="One-Click UGV Annotation Pipeline")
    parser.add_argument("--input", help="Path to specific video file (overrides default search)")
    args = parser.parse_args()

    # 1. Setup
    install_dependencies()
    
    # 2. Find Video
    video_path = args.input if args.input else find_video()
    if not video_path:
        print("ERROR: Could not find 'Collision.mp4' in the current folder.")
        print("Please ensure your video is present in the workspace.")
        sys.exit(1)
    
    print(f"--- Found video: {video_path} ---")
    
    # 3. Process Splits (Train & Eval)
    splits = ["train", "eval"]
    output_anno = "datasets/annotations"
    os.makedirs(output_anno, exist_ok=True)

    for split in splits:
        input_videos_dir = os.path.join("datasets/raw_videos", split)
        if not os.path.exists(input_videos_dir) or not os.listdir(input_videos_dir):
            if split == "train":
                print(f"Notice: No videos found in {input_videos_dir}. Skipping...")
            continue

        print(f"\n--- Processing {split.upper()} Data ---")
        
        # Step 1: Extract Frames
        print(f"Step 1: Extracting Frames for {split}...")
        extract_cmd = [
            sys.executable, 
            "scripts/01_extract_frames.py", 
            "--split", split, 
            "--frame_skip", "30"
        ]
        subprocess.run(extract_cmd, check=True)

        # Step 2: Run Auto-Annotation
        frames_dir = f"datasets/frames/{split}"
        print(f"Step 2: Running Auto-Annotation on {split} frames...")
        cmd = [
            sys.executable, 
            "annotate_video.py", 
            "--input", frames_dir, 
            "--output", os.path.join(output_anno, split)
        ]
        subprocess.run(cmd, check=True)

    print("\n" + "="*50)
    print("PIPELINE COMPLETE!")
    print("="*50)
    print(f"1. Training Data:   {output_anno}/train/")
    print(f"2. Evaluation Data: {output_anno}/eval/")
    print("="*50)
        
        # Show a snippet of the CSV result
        video_name = Path(video_path).stem
        csv_file = os.path.join(output_anno, f"{video_name}.csv")
        if os.path.exists(csv_file):
            print(f"\nPeek at generated CSV ({csv_file}):")
            with open(csv_file, 'r') as f:
                for _ in range(5):
                    print(f.readline().strip())
                    
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Pipeline failed with exit code {e.returncode}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
