"""
🛠️  UTILITIES TOOLBOX 🛠️ 
-------------------------
Helper functions that do the boring work:
- Creating directories
- Reading config files
- Saving data to JSON/CSV
- Drawing boxes on images
- Simple object tracking logic
"""

import os
import cv2
import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any
from scipy.spatial import distance as dist


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)



def setup_logging(name="root", level="INFO"):
    """Configure logging."""
    import logging
    # Handle if first arg is actually a level name (legacy support or confusion)
    if name in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
        level = name
        name = "root"
        
    try:
        log_level = getattr(logging, level.upper())
    except AttributeError:
        # Fallback if specific level string is invalid (e.g. passed a weird name)
        log_level = logging.INFO
        
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger(name)


def ensure_dir(directory: str) -> None:
    """Create directory if it doesn't exist."""
    Path(directory).mkdir(parents=True, exist_ok=True)


def get_video_files(input_dir: str, extensions: List[str] = None) -> List[str]:
    """Find all video files in directory recursively."""
    if extensions is None:
        extensions = ['.mp4', '.avi', '.mov', '.mkv']
    
    files = []
    for ext in extensions:
        files.extend([str(p) for p in Path(input_dir).rglob(f"*{ext}")])
    return files


def get_frame_filename(video_name: str, frame_idx: int) -> str:
    """Generate standardized frame filename."""
    return f"{video_name}_frame_{frame_idx:06d}.jpg"



def get_video_properties(video_path: str) -> Dict[str, Any]:
    """Extract video properties."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    props = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_sec": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    cap.release()
    return props


class CentroidTracker:
    """
    Simple centroid-based object tracker.
    Tracks objects across frames by matching centroids.
    """
    
    def __init__(self, max_disappeared: int = 30, max_distance: float = 100):
        """
        Args:
            max_disappeared: Maximum frames an object can be missing before removal
            max_distance: Maximum pixel distance to consider same object
        """
        self.next_object_id = 0
        self.objects = {}  # {object_id: centroid}
        self.disappeared = {}  # {object_id: frame_count}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.object_info = {}  # {object_id: {class, bbox, history}}

    def register(self, centroid: np.ndarray, class_name: str, bbox: Tuple) -> int:
        """Register a new object."""
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0
        self.object_info[object_id] = {
            "class": class_name,
            "bbox": bbox,
            "history": [centroid.tolist()]
        }
        self.next_object_id += 1
        return object_id

    def deregister(self, object_id: int) -> None:
        """Remove an object from tracking."""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.object_info[object_id]

    def update(self, detections: List[Dict]) -> Dict[int, Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of {class, bbox, confidence} dicts
            
        Returns:
            Dictionary mapping object_id to object info
        """
        # If no detections, mark all as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.object_info

        # Extract centroids from detections
        input_centroids = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids.append((cx, cy))
        input_centroids = np.array(input_centroids)

        # If no existing objects, register all
        if len(self.objects) == 0:
            for i, centroid in enumerate(input_centroids):
                self.register(centroid, detections[i]["class"], detections[i]["bbox"])
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = np.array(list(self.objects.values()))

            # Compute distance matrix
            D = dist.cdist(object_centroids, input_centroids)

            # Match using minimum distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                if D[row, col] > self.max_distance:
                    continue

                # Update existing object
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.object_info[object_id]["bbox"] = detections[col]["bbox"]
                self.object_info[object_id]["class"] = detections[col]["class"]
                self.object_info[object_id]["history"].append(input_centroids[col].tolist())

                used_rows.add(row)
                used_cols.add(col)

            # Handle disappeared objects
            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # Register new objects
            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(input_centroids[col], detections[col]["class"], detections[col]["bbox"])

        return self.object_info


def save_annotations_json(annotations: List[Dict], output_path: str) -> None:
    """Save annotations to JSON format."""
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=2)


def save_annotations_csv(annotations: List[Dict], output_path: str) -> None:
    """Save annotations to CSV format (flat structure for VLM/VLA training)."""
    rows = []
    for frame_data in annotations:
        frame_id = frame_data["frame_id"]
        timestamp = frame_data["timestamp"]
        
        if len(frame_data["objects"]) == 0:
            # Empty frame
            rows.append({
                "frame_id": frame_id,
                "timestamp_sec": timestamp,
                "object_id": None,
                "class": None,
                "x1": None, "y1": None, "x2": None, "y2": None,
                "center_x": None, "center_y": None,
                "width": None, "height": None,
                "confidence": None
            })
        else:
            for obj in frame_data["objects"]:
                bbox = obj["bbox"]
                rows.append({
                    "frame_id": frame_id,
                    "timestamp_sec": timestamp,
                    "object_id": obj.get("track_id"),
                    "class": obj["class"],
                    "x1": bbox[0], "y1": bbox[1],
                    "x2": bbox[2], "y2": bbox[3],
                    "center_x": (bbox[0] + bbox[2]) / 2,
                    "center_y": (bbox[1] + bbox[3]) / 2,
                    "width": bbox[2] - bbox[0],
                    "height": bbox[3] - bbox[1],
                    "confidence": obj.get("confidence", 1.0)
                })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)


def save_annotations_xml(annotations: List[Dict], output_path: str, video_name: str) -> None:
    """Save annotations to XML format (Pascal VOC style)."""
    from xml.etree.ElementTree import Element, SubElement, ElementTree
    
    root = Element("annotations")
    
    # Add video metadata
    video_elem = SubElement(root, "video")
    SubElement(video_elem, "name").text = video_name
    SubElement(video_elem, "total_frames").text = str(len(annotations))
    
    # Add frame annotations
    for frame_data in annotations:
        frame_elem = SubElement(root, "frame")
        SubElement(frame_elem, "id").text = str(frame_data["frame_id"])
        SubElement(frame_elem, "timestamp").text = str(frame_data["timestamp"])
        
        objects_elem = SubElement(frame_elem, "objects")
        for obj in frame_data["objects"]:
            obj_elem = SubElement(objects_elem, "object")
            SubElement(obj_elem, "track_id").text = str(obj.get("track_id", -1))
            SubElement(obj_elem, "class").text = obj["class"]
            SubElement(obj_elem, "confidence").text = str(obj.get("confidence", 1.0))
            
            bbox_elem = SubElement(obj_elem, "bndbox")
            SubElement(bbox_elem, "xmin").text = str(int(obj["bbox"][0]))
            SubElement(bbox_elem, "ymin").text = str(int(obj["bbox"][1]))
            SubElement(bbox_elem, "xmax").text = str(int(obj["bbox"][2]))
            SubElement(bbox_elem, "ymax").text = str(int(obj["bbox"][3]))
    
    tree = ElementTree(root)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def save_yolo_label(detections: List[Dict], output_path: str, img_width: int, img_height: int, class_map: Dict[str, int]) -> None:
    """
    Save annotations in YOLO format (.txt).
    Format: <class_id> <x_center> <y_center> <width> <height> (all normalized 0-1)
    """
    lines = []
    for det in detections:
        class_name = det["class"]
        if class_name not in class_map:
            continue
            
        class_id = class_map[class_name]
        x1, y1, x2, y2 = det["bbox"]
        
        # Calculate normalized center and size
        # x1, y1, x2, y2 are absolute pixels
        w = x2 - x1
        h = y2 - y1
        cx = x1 + (w / 2)
        cy = y1 + (h / 2)
        
        # Normalize
        norm_cx = cx / img_width
        norm_cy = cy / img_height
        norm_w = w / img_width
        norm_h = h / img_height
        
        # Clamp to [0, 1] just in case
        norm_cx = max(0.0, min(1.0, norm_cx))
        norm_cy = max(0.0, min(1.0, norm_cy))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))
        
        lines.append(f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}")
        
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def draw_annotations(frame: np.ndarray, objects: List[Dict], tracker_info: Dict = None) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    annotated = frame.copy()
    
    for obj in objects:
        x1, y1, x2, y2 = [int(v) for v in obj["bbox"]]
        class_name = obj["class"]
        confidence = obj.get("confidence", 1.0)
        track_id = obj.get("track_id")
        
        # Choose color based on class
        color = (0, 255, 0)  # Green default
        if class_name == "person":
            color = (255, 0, 0)  # Blue for pedestrians
        elif class_name in ["car", "truck", "bus"]:
            color = (0, 255, 255)  # Yellow for vehicles
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Create label
        label = f"{class_name}"
        if track_id is not None:
            label = f"ID:{track_id} {class_name}"
        label += f" {confidence:.2f}"
        
        # Draw label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - 20), (x1 + w, y1), color, -1)
        cv2.putText(annotated, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return annotated
