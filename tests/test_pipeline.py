import unittest
import os
import cv2
import shutil
import sys
import numpy as np
from pathlib import Path
import yaml

# Add root directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from annotate_video import VideoAnnotator
from utils import load_config, ensure_dir

class TestAnnotationPipeline(unittest.TestCase):
    def setUp(self):
        """Setup temporary test environment with a synthetic video."""
        self.test_dir = "tests/temp_data"
        self.video_dir = os.path.join(self.test_dir, "train", "videos")
        self.config_path = "config.yaml"
        self.video_path = os.path.join(self.video_dir, "test_video.mp4")
        
        # Clean and create directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        ensure_dir(self.video_dir)
        
        # Generate a synthetic video (black background with a moving white square)
        # This is NOT a stub/mock of the code, but real input data for the test.
        width, height, fps, frames = 640, 480, 30, 30
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.video_path, fourcc, fps, (width, height))
        
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Draw a "car" (white rectangle) moving across
            x = int((i / frames) * (width - 50))
            cv2.rectangle(frame, (x, 200), (x + 50, 250), (255, 255, 255), -1)
            out.write(frame)
        out.release()
        
        # Load real config
        self.config = load_config(self.config_path)
        # Override key paths for testing context
        self.config['data_root'] = self.test_dir
        self.config['paths']['output_annotations'] = os.path.join(self.test_dir, "train", "annotations")
        self.config['paths']['output_videos'] = os.path.join(self.test_dir, "train", "visualization")
        # Use nano model for speed
        self.config['detection']['model'] = 'yolov8n.pt' 
        self.config['processing']['frame_skip'] = 5

    def tearDown(self):
        """Clean up test artifacts."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_pipeline_execution(self):
        # Import frame extraction logic
        from scripts.extract_frames import extract_frames_from_video

        annotator = VideoAnnotator(self.config)
        annotator.split_dir = os.path.join(self.test_dir, "train")
        images_dir = os.path.join(annotator.split_dir, "images")
        output_dir = os.path.join(annotator.split_dir, "annotations")
        
        ensure_dir(images_dir)
        ensure_dir(output_dir)

        # 1. Extract Frames
        extract_frames_from_video(self.video_path, images_dir, frame_skip=5)

        # 2. Run Annotation on Images Directory
        # The annotate_video method (via main CLI) supports dir, but the method itself expects a video_path.
        # We need to simulate the loop in main() or use process_single_video logic or just loop here.
        
        # Let's loop like main() does
        image_files = [os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.endswith('.jpg')]
        self.assertTrue(len(image_files) > 0, "No frames extracted")
        
        for img_path in image_files:
            output_file = annotator.annotate_video(
                img_path, 
                output_dir,
                enable_tracking=True, 
                save_video=True
            )
            # Verify basic output for each frame
            self.assertTrue(output_file)
        
        # 3. Verify Outputs
        # Check for at least one JSON/CSV/Labels file matching a frame
        frame_name = os.path.basename(image_files[0]).replace(".jpg", "") # e.g. test_video_frame_000
        
        # JSON
        json_path = os.path.join(output_dir, f"{frame_name}.json")
        self.assertTrue(os.path.exists(json_path), f"JSON not found: {json_path}")
        
        # YOLO Label
        labels_dir = os.path.join(annotator.split_dir, "labels")
        label_file = os.path.join(labels_dir, f"{frame_name}.txt")
        self.assertTrue(os.path.exists(label_file), f"YOLO label not found: {label_file}")


if __name__ == '__main__':
    unittest.main()
