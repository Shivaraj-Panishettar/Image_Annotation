import os
import glob
import yaml
import logging
from pathlib import Path

def load_config(config_path="config.yaml"):
    """Load the YAML configuration file."""
    if not os.path.exists(config_path):
        # If running from scripts/, config might be one level up
        config_path = os.path.join("..", config_path)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_logging(name):
    """Setup a logger."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(name)

def get_video_files(directory):
    """Get all video files in a directory."""
    extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(files)

def ensure_dir(directory):
    """Ensure a directory exists."""
    os.makedirs(directory, exist_ok=True)

def get_frame_filename(video_name, frame_idx):
    """Generate a consistent frame filename."""
    # Remove extension from video name
    base_name = os.path.splitext(os.path.basename(video_name))[0]
    return f"{base_name}_frame_{frame_idx:06d}.jpg"
