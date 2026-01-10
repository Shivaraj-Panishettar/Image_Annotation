import argparse
import cv2
import os
import sys
import shutil
from tqdm import tqdm
from pathlib import Path

# Add current directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import ensure_dir, get_frame_filename, get_video_files

def process_videos(input_dir, output_dir, frame_skip=5):
    """Extract frames from all videos in input_dir to output_dir."""
    
    # Clean output directory if it exists to avoid mixing sampling rates
    if os.path.exists(output_dir):
        print(f"Cleaning output directory: {output_dir}")
        shutil.rmtree(output_dir)
    
    ensure_dir(output_dir)
    
    video_files = get_video_files(input_dir)
    
    if not video_files:
        print(f"No video files found in {input_dir}")
        return

    print(f"Found {len(video_files)} videos in {input_dir}")

    for video_path in video_files:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_path}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.basename(video_path)
        print(f"Processing {video_name} ({total_frames} frames)...")

        frame_idx = 0
        saved_count = 0
        
        with tqdm(total=total_frames, desc=video_name, unit="fr") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    output_filename = get_frame_filename(video_name, frame_idx)
                    output_path = os.path.join(output_dir, output_filename)
                    cv2.imwrite(output_path, frame)
                    saved_count += 1
                
                frame_idx += 1
                pbar.update(1)

        cap.release()
        print(f"Extracted {saved_count} frames from {video_name}")

def main():
    parser = argparse.ArgumentParser(description="Extract frames from test videos.")
    parser.add_argument("--input", required=True, help="Input directory containing videos")
    parser.add_argument("--output", required=True, help="Output directory for frames")
    parser.add_argument("--frame_skip", type=int, default=5, help="Frame skip interval (default: 5)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input directory '{args.input}' does not exist.")
        return
        
    process_videos(args.input, args.output, args.frame_skip)

if __name__ == "__main__":
    main()
