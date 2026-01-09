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
                pbar.update(1)

        cap.release()
        logger.info(f"Extracted {saved_count} frames from {video_name}")

def main():
    parser = argparse.ArgumentParser(description="Extract frames from videos for annotation.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--frame_skip", type=int, help="Override frame skip from config")
    parser.add_argument("--all", action="store_true", help="Process both train and eval splits")
    parser.add_argument("--split", choices=['train', 'eval'], help="Process specific split (default: train)")
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    # Determine settings
    frame_skip = args.frame_skip if args.frame_skip else config.get('frame_skip', 30)
    img_size_hint = config.get('img_size_hint', None)
    
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_videos_base = os.path.join(root_dir, config['dirs']['raw_videos'])
    frames_base = os.path.join(root_dir, config['dirs']['frames'])

    splits_to_process = []
    if args.all:
        splits_to_process = config['splits']
    elif args.split:
        splits_to_process = [args.split]
    else:
        splits_to_process = ['train'] # Default
        
    for split in splits_to_process:
        input_dir = os.path.join(raw_videos_base, split)
        output_dir = os.path.join(frames_base, split)
        
        logger.info(f"Processing split: {split}")
        logger.info(f"Input: {input_dir}")
        logger.info(f"Output: {output_dir}")
        
        process_videos(input_dir, output_dir, frame_skip, img_size_hint)

if __name__ == "__main__":
    main()
