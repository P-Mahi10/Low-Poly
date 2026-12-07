"""Shared paths and supported-image definitions for reconstruction."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT_IMAGE_DIR = ROOT / "data" / "input_images"
RECONSTRUCTION_OUTPUT_DIR = ROOT / "outputs" / "reconstruction"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
COLMAP_EXECUTABLE = os.environ.get("COLMAP_EXECUTABLE")
YOLO_SEGMENTATION_MODEL = Path(os.environ.get("YOLO_SEGMENTATION_MODEL", ROOT / "yolo11n-seg.pt"))
DEFAULT_SEGMENTATION_CONFIDENCE = 0.25
DEFAULT_SEGMENTATION_IMAGE_SIZE = 1280
DEFAULT_MIN_MASK_VIEWS = 2
DEFAULT_MIN_MASK_RATIO = 0.5
DENSE_MAX_IMAGE_SIZE = 1600
DENSE_GPU_INDEX = 0
DENSE_GEOM_CONSISTENCY = True
