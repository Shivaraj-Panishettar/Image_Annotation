#!/usr/bin/env python3
"""
UGV Collision Avoidance Auto-Annotation Script

This script automatically detects and tracks objects in highway/UGV videos
for collision avoidance training. It outputs annotations in JSON, XML, and CSV formats.

Usage:
    python annotate_video.py --input video.mp4
    python annotate_video.py --input datasets/raw_videos/train --recursive
    python annotate_video.py --input video.mp4 --no-tracking --no-video
"""

import argparse
import os
import sys
import cv2
import time
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Tuple

# Import YOLO from ultralytics
try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)

# Import local utilities
from utils import (
    load_config, ensure_dir, get_video_properties,
    CentroidTracker, save_annotations_json, save_annotations_csv,
    save_annotations_xml, draw_annotations, save_yolo_label
)


class VideoAnnotator:
    """
    🤖 The Brain of the Operation
    This class handles the actual "seeing" part. It loads the AI model (YOLO)
    and processes videos frame-by-frame.
    """
    
    def __init__(self, config: Dict):
        """
        Wake up the AI! 
        This loads the YOLO model into memory so it's ready to detect objects.
        
        Args:
            config: A dictionary containing settings from config.yaml
        """
        self.config = config
        
        # 1. Load the AI Model (YOLO)
        # We download the model weights (like 'yolov8n.pt') if you don't have them.
        model_path = config['detection']['model']
        model_cache = config['paths']['model_cache']
        ensure_dir(model_cache)
        
        print(f"🧠 Loading AI Model: {model_path}...")
        self.model = YOLO(model_path)
        
        # 2. Setup Processing Hardware
        # 'cpu' is slower but works everywhere. 'cuda' needs an NVIDIA GPU (super fast).
        self.device = config['detection']['device']
        
        # 3. Sensitivity Settings
        # Confidence: How sure the AI needs to be (0.25 = 25% sure).
        # IoU: How strictly we separate overlapping boxes.
        self.conf_threshold = config['detection']['confidence_threshold']
        self.iou_threshold = config['detection']['iou_threshold']
        
        # 4. What are we looking for?
        # We only look for the classes listed in your config.yaml
        self.classes_to_detect = list(config['classes'].keys())
        
    def detect_objects(self, frame: cv2.Mat) -> List[Dict]:
        """
        👀 Look at a single picture (frame) and find stuff.
        
        This calls the YOLO model. It gives back a list of everything it found.
        """
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        detections = []
        
        # The model returns a lot of technical data. We simplify it here.
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # 1. Get the box coordinates (Top-Left x/y, Bottom-Right x/y)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 2. What kind of object is it? (car? person?)
                cls_id = int(box.cls[0].cpu().numpy())
                
                # 3. How confident is the AI? (0.0 to 1.0)
                conf = float(box.conf[0].cpu().numpy())
                
                # Get the human-readable name (e.g., "car")
                class_name = self.model.names[cls_id]
                
                detections.append({
                    "class": class_name,
                    "bbox": (float(x1), float(y1), float(x2), float(y2)),
                    "confidence": conf
                })
        
        return detections
    
    def annotate_video(
        self,
        video_path: str,
        output_dir: str,
        enable_tracking: bool = True,
        save_video: bool = True
    ) -> str:
        """
        🎬 The Main Loop: Video -> Frames -> AI -> Annotations
        
        This takes a video file, watches it frame-by-frame, finds objects,
        and saves the results to files.
        """
        is_image = Path(video_path).suffix.lower() in ['.jpg', '.jpeg', '.png']
        video_name = Path(video_path).stem
        
        # Special case: If input is just an image, handle it simply
        if is_image:
            print(f"\n🖼️  Processing Single Image: {video_name}")
            frame = cv2.imread(video_path)
            if frame is None:
                print(f"❌ ERROR: Could not read image {video_path}")
                return None
            
            detections = self.detect_objects(frame)
            
            # Create a simple "1-frame" annotation
            all_annotations = [{
                "frame_id": 0,
                "timestamp": 0.0,
                "objects": detections,
                "filename": Path(video_path).name
            }]
            
            # Save visual result if requested
            if save_video:
                # If we have a split directory, save there. Otherwise save to output_dir/annotated_images
                if hasattr(self, 'split_dir') and self.split_dir:
                    viz_dir = os.path.join(self.split_dir, self.config['dirs']['visualization'])
                else:
                    viz_dir = os.path.join(output_dir, "visualization")
                
                ensure_dir(viz_dir)
                annotated_frame = draw_annotations(frame, detections)
                cv2.imwrite(os.path.join(viz_dir, f"{video_name}_annotated.jpg"), annotated_frame)
            
            # Save data (JSON, CSV, YOLO)
            ensure_dir(output_dir)
            
            # JSON
            save_annotations_json(all_annotations, os.path.join(output_dir, f"{video_name}.json"))
            
            # YOLO (.txt) - This is what we really want for training!
            # We need to map class names back to IDs
            # config['classes'] is {id: name}, so we flip it.
            name_to_id = {v: k for k, v in self.config['classes'].items()}
            
            # Determine labels output dir
            if hasattr(self, 'split_dir') and self.split_dir:
                labels_dir = os.path.join(self.split_dir, self.config['dirs']['labels'])
            else:
                labels_dir = os.path.join(output_dir, "../labels") # Fallback attempt
                
            ensure_dir(labels_dir)
            h, w = frame.shape[:2]
            save_yolo_label(detections, os.path.join(labels_dir, f"{video_name}.txt"), w, h, name_to_id)

            return os.path.join(output_dir, f"{video_name}.json")

        # Standard video processing logic below...
        print(f"\nProcessing Video: {video_name}")
        
        # Get video properties
        props = get_video_properties(video_path)
        fps = props['fps']
        frame_count = props['frame_count']
        width = props['width']
        height = props['height']
        
        print(f"Video: {width}x{height} @ {fps:.1f}fps, {frame_count} frames")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        # Initialize tracker if enabled
        tracker = None
        if enable_tracking:
            max_disappeared = self.config['tracking']['max_disappeared']
            max_distance = self.config['tracking']['max_distance']
            tracker = CentroidTracker(max_disappeared, max_distance)
        
        # Prepare video writer if needed
        video_writer = None
        if save_video:
            output_video_dir = self.config['paths']['output_videos']
            ensure_dir(output_video_dir)
            output_video_path = os.path.join(output_video_dir, f"{video_name}_annotated.mp4")
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_fps = self.config['output'].get('annotated_video_fps', fps)
            video_writer = cv2.VideoWriter(output_video_path, fourcc, output_fps, (width, height))
        
        # Storage for all frame annotations
        all_annotations = []
        
        frame_skip = self.config['processing']['frame_skip']
        frame_idx = 0
        
        # Progress bar
        with tqdm(total=frame_count, desc=video_name, unit="fr") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                timestamp = frame_idx / fps if fps > 0 else 0
                
                # Process every Nth frame
                if frame_idx % frame_skip == 0:
                    # Detect objects
                    detections = self.detect_objects(frame)
                    
                    # Update tracker
                    if tracker and detections:
                        tracked_objects = tracker.update(detections)
                        
                        # Add track IDs to detections
                        for det in detections:
                            # Find matching track ID
                            for track_id, track_info in tracked_objects.items():
                                if track_info['bbox'] == det['bbox']:
                                    det['track_id'] = track_id
                                    break
                    
                    # Build frame annotation
                    frame_annotation = {
                        "frame_id": frame_idx,
                        "timestamp": round(timestamp, 3),
                        "objects": detections
                    }
                    all_annotations.append(frame_annotation)
                    
                    # Draw annotations on frame
                    if video_writer:
                        annotated_frame = draw_annotations(frame, detections)
                        video_writer.write(annotated_frame)
                else:
                    # Skip frame but still write original if saving video
                    if video_writer:
                        video_writer.write(frame)
                    
                    # Add empty annotation
                    all_annotations.append({
                        "frame_id": frame_idx,
                        "timestamp": round(timestamp, 3),
                        "objects": []
                    })
                
                frame_idx += 1
                pbar.update(1)
        
        if video_writer:
            video_writer.release()
            print(f"Saved annotated video: {output_video_path}")
        
        if video_writer:
            video_writer.release()
            print(f"Saved annotated video: {output_video_path}")
        
        # Save annotations in multiple formats
        ensure_dir(output_dir)
        
        output_files = []
        for fmt in self.config['output']['formats']:
            if fmt == 'json':
                output_path = os.path.join(output_dir, f"{video_name}.json")
                save_annotations_json(all_annotations, output_path)
                output_files.append(output_path)
                print(f"Saved JSON: {output_path}")
                
            elif fmt == 'csv':
                output_path = os.path.join(output_dir, f"{video_name}.csv")
                save_annotations_csv(all_annotations, output_path)
                output_files.append(output_path)
                print(f"Saved CSV: {output_path}")
                
            elif fmt == 'xml':
                output_path = os.path.join(output_dir, f"{video_name}.xml")
                save_annotations_xml(all_annotations, output_path, video_name)
                output_files.append(output_path)
                print(f"Saved XML: {output_path}")
        
        return output_files[0] if output_files else None 



def process_single_video(args: Tuple) -> Dict:
    """
    Process a single video (for parallel processing).
    
    Args:
        args: Tuple of (video_path, config, output_dir, enable_tracking, save_video, split_dir)
        
    Returns:
        Dictionary with processing results
    """
    video_path, config, output_dir, enable_tracking, save_video, split_dir = args
    
    try:
        annotator = VideoAnnotator(config)
        if split_dir:
            annotator.split_dir = split_dir
        output_file = annotator.annotate_video(
            video_path, output_dir, enable_tracking, save_video
        )
        return {"success": True, "video": video_path, "output": output_file}
    except Exception as e:
        return {"success": False, "video": video_path, "error": str(e)}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Auto-annotate videos for UGV collision avoidance.",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--input", "-i", required=True,
                       help="Input video file or directory")
    parser.add_argument("--output", "-o", default=None,
                       help="Output directory (default: from config)")
    parser.add_argument("--config", "-c", default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--recursive", "-r", action="store_true",
                       help="Process directory recursively")
    parser.add_argument("--no-tracking", action="store_true",
                       help="Disable object tracking")
    parser.add_argument("--no-video", action="store_true",
                       help="Don't save annotated video")
    parser.add_argument("--parallel", "-p", type=int, default=1,
                       help="Number of parallel workers (default: 1)")
    
    parser.add_argument("--split_dir", help="Root directory for the current split (e.g., data/train) for organizing outputs")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Determine output directory
    output_dir = args.output if args.output else config['paths']['output_annotations']
    ensure_dir(output_dir)
    
    # Collect video files
    input_path = Path(args.input)
    video_files = []
    
    if input_path.is_file():
        video_files = [str(input_path)]
    elif input_path.is_dir():
        # Support both videos and folders of extracted frames
        extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.jpg', '*.jpeg', '*.png']
        for ext in extensions:
            if args.recursive:
                video_files.extend([str(p) for p in input_path.rglob(ext)])
            else:
                video_files.extend([str(p) for p in input_path.glob(ext)])
    else:
        print(f"ERROR: Input path not found: {args.input}")
        return
    
    if not video_files:
        print(f"No video files found in: {args.input}")
        return
    
    print(f"Found {len(video_files)} video(s) to process")
    
    enable_tracking = not args.no_tracking
    save_video = not args.no_video
    split_dir = args.split_dir
    
    # Process videos
    start_time = time.time()
    
    if args.parallel > 1 and len(video_files) > 1:
        # Parallel processing
        print(f"Using {args.parallel} parallel workers")
        
        tasks = [
            (vf, config, output_dir, enable_tracking, save_video, split_dir)
            for vf in video_files
        ]
        
        with ProcessPoolExecutor(max_workers=args.parallel) as executor:
            futures = [executor.submit(process_single_video, task) for task in tasks]
            
            for future in as_completed(futures):
                result = future.result()
                if result['success']:
                    print(f"✓ Completed: {result['video']}")
                else:
                    print(f"✗ Failed: {result['video']} - {result['error']}")
    else:
        # Sequential processing
        annotator = VideoAnnotator(config)
        if split_dir:
            annotator.split_dir = split_dir
            
        for video_file in video_files:
            try:
                annotator.annotate_video(video_file, output_dir, enable_tracking, save_video)
                print(f"✓ Completed: {video_file}")
            except Exception as e:
                print(f"✗ Failed: {video_file} - {str(e)}")
    
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Total processing time: {elapsed:.1f}s")
    print(f"Annotations saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
