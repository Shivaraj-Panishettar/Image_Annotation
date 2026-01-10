import argparse
import cv2
import os
import sys
from tqdm import tqdm
from pathlib import Path
from PIL import Image

# Add current directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_config, setup_logging, get_video_files, ensure_dir, get_frame_filename

logger = setup_logging("extract_frames")

def resize_image(image, max_size):
    """Resize image maintaining aspect ratio so longest side is max_size."""
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    
    if h > w:
        new_h = max_size
        new_w = int(w * (max_size / h))
    else:
        new_w = max_size
        new_h = int(h * (max_size / w))
        
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

def process_videos(input_dir, output_dir, frame_skip, img_size_hint=None):
    """Extract frames from all videos in input_dir to output_dir."""
    ensure_dir(output_dir)
    video_files = get_video_files(input_dir)
    
    if not video_files:
        logger.warning(f"No video files found in {input_dir}")
        return

    logger.info(f"Found {len(video_files)} videos in {input_dir}")

    for video_path in video_files:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.basename(video_path)
        logger.info(f"Processing {video_name} ({total_frames} frames)...")

        frame_idx = 0
        saved_count = 0
        
        # Use tqdm for progress bar
        with tqdm(total=total_frames, desc=video_name, unit="fr") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    output_filename = get_frame_filename(video_name, frame_idx)
                    output_path = os.path.join(output_dir, output_filename)
                    
                    # Resize if needed
                    if img_size_hint:
                        frame = resize_image(frame, img_size_hint)
                    
                    cv2.imwrite(output_path, frame)
                    saved_count += 1
                
                frame_idx += 1
def extract_frames_from_video(video_path, output_dir, frame_skip, img_size_hint=None):
    """Extract frames from a single video to output_dir."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.basename(video_path)
    logger.info(f"Processing {video_name} ({total_frames} frames)...")

    frame_idx = 0
    saved_count = 0
    
    # Use tqdm for progress bar
    with tqdm(total=total_frames, desc=video_name, unit="fr") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                output_filename = get_frame_filename(video_name, frame_idx)
                output_path = os.path.join(output_dir, output_filename)
                
                # Resize if needed
                if img_size_hint:
                    frame = resize_image(frame, img_size_hint)
                
                cv2.imwrite(output_path, frame)
                saved_count += 1
            
            frame_idx += 1
            pbar.update(1)

    cap.release()
    logger.info(f"Extracted {saved_count} frames from {video_name}")

def main():
    parser = argparse.ArgumentParser(description="Extract frames from videos")
    parser.add_argument("--split", type=str, help="Legacy: train or eval")
    parser.add_argument("--input_dir", type=str, help="Path to video directory")
    parser.add_argument("--output_dir", type=str, help="Path to save frames")
    parser.add_argument("--frame_skip", type=int, default=30, help="Process every Nth frame")
    parser.add_argument("--img_size", type=int, default=None, help="Resize max dimension to this")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config()
    
    # Determine input/output paths
    if args.input_dir and args.output_dir:
        input_dir = args.input_dir
        output_dir = args.output_dir
    elif args.split:
        # Legacy support
        # Assuming 'videos' and 'images' keys exist in config for legacy mode
        input_dir = os.path.join(config['dirs']['videos'], args.split)
        output_dir = os.path.join(config['dirs']['images'], args.split)
    else:
        print("Error: Must provide either --input_dir/--output_dir OR --split")
        return

    frame_skip = args.frame_skip
    img_size_hint = args.img_size
    
    if os.path.isdir(input_dir):
        video_files = get_video_files(input_dir)
        
        if not video_files:
            logger.warning(f"No videos found in {input_dir}")
            return
            
        logger.info(f"Found {len(video_files)} videos in {input_dir}")
        
        ensure_dir(output_dir)
        
        for video_path in video_files:
            extract_frames_from_video(video_path, output_dir, frame_skip, img_size_hint)
    else:
        logger.error(f"Input directory not found: {input_dir}")

if __name__ == "__main__":
    main()
