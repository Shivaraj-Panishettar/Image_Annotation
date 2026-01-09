import argparse
import os
import sys
import random
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_config, setup_logging, ensure_dir

logger = setup_logging("validate_dataset")

def validate_split(frames_dir, labels_dir, classes, show_samples=False):
    """Validate that every image has a label file and labels are valid."""
    if not os.path.exists(frames_dir):
        logger.warning(f"Frames dir {frames_dir} does not exist.")
        return

    frame_files = [f for f in os.listdir(frames_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    logger.info(f"Validating {len(frame_files)} images in {frames_dir}...")
    
    missing_labels = 0
    invalid_labels = 0
    valid_count = 0
    
    samples_to_show = []
    
    for frame_file in tqdm(frame_files):
        base_name = os.path.splitext(frame_file)[0]
        txt_file = base_name + ".txt"
        txt_path = os.path.join(labels_dir, txt_file)
        
        if not os.path.exists(txt_path):
            missing_labels += 1
            # logger.warning(f"Missing label for {frame_file}")
            continue
            
        # Validate content
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            
        file_valid = True
        boxes = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                invalid_labels += 1
                file_valid = False
                logger.warning(f"Invalid line format in {txt_file}: {line.strip()}")
                break
                
            class_id, x, y, w, h = parts
            try:
                class_id = int(class_id)
                x, y, w, h = float(x), float(y), float(w), float(h)
                
                if class_id not in classes:
                    logger.warning(f"Invalid class ID {class_id} in {txt_file}")
                    file_valid = False
                    
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    logger.warning(f"Coordinates out of bounds in {txt_file}")
                    file_valid = False
                    
                boxes.append((class_id, x, y, w, h))
                
            except ValueError:
                logger.warning(f"Non-numeric values in {txt_file}")
                file_valid = False
        
        if file_valid:
            valid_count += 1
            if show_samples and len(samples_to_show) < 10 and len(boxes) > 0:
                samples_to_show.append((os.path.join(frames_dir, frame_file), boxes))

    logger.info(f"Results for {frames_dir}:")
    logger.info(f"  Valid: {valid_count}")
    logger.info(f"  Missing Labels: {missing_labels}")
    logger.info(f"  Invalid Labels: {invalid_labels}")
    
    if show_samples and samples_to_show:
        show_visualizations(samples_to_show, classes)

def show_visualizations(samples, class_map):
    """Show samples using matplotlib."""
    cols = 5
    rows = (len(samples) + cols - 1) // cols
    
    plt.figure(figsize=(20, 4 * rows))
    
    for i, (img_path, boxes) in enumerate(samples):
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        
        for cls_id, cx, cy, bw, bh in boxes:
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            
            label = class_map.get(cls_id, str(cls_id))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(img_path))
        
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Validate dataset integrity.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--visualize", action="store_true", help="Show 10 random samples")
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frames_base = os.path.join(root_dir, config['dirs']['frames'])
    labels_base = os.path.join(root_dir, config['dirs']['labels'])
    
    splits = config['splits']
    classes = config['classes'] # Dictionary id -> name
    
    for split in splits:
        frames_dir = os.path.join(frames_base, split)
        labels_dir = os.path.join(labels_base, split)
        
        validate_split(frames_dir, labels_dir, classes, args.visualize)

if __name__ == "__main__":
    main()
