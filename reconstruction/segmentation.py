"""Optional YOLO instance segmentation for post-reconstruction filtering."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from config import (DEFAULT_SEGMENTATION_CONFIDENCE, DEFAULT_SEGMENTATION_IMAGE_SIZE,
                    YOLO_SEGMENTATION_MODEL)
from reconstruction.colmap_pipeline import ReconstructionError


@dataclass(frozen=True)
class SegmentationResult:
    masks: Mapping[str, np.ndarray]
    metadata_path: Path
    metadata: Mapping[str, Any]
    target_class: Optional[Union[int, str]]


def load_segmenter(model_path: Optional[Path] = None):
    """Load a local YOLO segmentation model without downloading weights."""
    path = Path(model_path or YOLO_SEGMENTATION_MODEL)
    if not path.is_file():
        raise ReconstructionError(
            f"YOLO segmentation model is missing: {path}. Supply --yolo-model or set "
            "YOLO_SEGMENTATION_MODEL; no model is downloaded automatically."
        )
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ReconstructionError("YOLO segmentation requires ultralytics. Install it with pip install ultralytics.") from error
    return YOLO(str(path))


def _class_id(names: Any, target_class: Optional[Union[int, str]]) -> Optional[int]:
    if target_class is None:
        return None
    if isinstance(target_class, int) or str(target_class).isdigit():
        return int(target_class)
    lookup = names if isinstance(names, dict) else {index: name for index, name in enumerate(names)}
    matches = [index for index, name in lookup.items() if str(name).lower() == str(target_class).lower()]
    if not matches:
        raise ReconstructionError(f"Target class '{target_class}' is not provided by this YOLO model.")
    return int(matches[0])


def segment_registered_images(
    image_paths: Sequence[Path], output_dir: Path, model_path: Optional[Path] = None,
    target_class: Optional[Union[int, str]] = None, detection_index: Optional[int] = None,
    confidence: float = DEFAULT_SEGMENTATION_CONFIDENCE,
    image_size: int = DEFAULT_SEGMENTATION_IMAGE_SIZE, segmenter=None,
) -> SegmentationResult:
    """Segment each registered image and save masks plus explicit missing detections."""
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0, 1].")
    if image_size <= 0:
        raise ValueError("image_size must be positive.")
    segmenter = segmenter or load_segmenter(model_path)
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    names = getattr(segmenter, "names", {})
    selected_class = _class_id(names, target_class)
    records = []
    masks: Dict[str, np.ndarray] = {}
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            records.append({"image": path.name, "status": "unreadable"})
            continue
        result = segmenter.predict(image, conf=confidence, imgsz=image_size,
                                   retina_masks=True, verbose=False)[0]
        if result.masks is None or result.boxes is None:
            records.append({"image": path.name, "status": "missing_detection", "reason": "no_instances"})
            continue
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy().astype(float)
        raw_masks = result.masks.data.cpu().numpy()
        candidates = [index for index, (class_id, score) in enumerate(zip(classes, scores))
                      if score >= confidence and (selected_class is None or class_id == selected_class)]
        class_candidates = len(candidates)
        if detection_index is not None:
            candidates = [index for index in candidates if index == detection_index]
        if not candidates:
            records.append({"image": path.name, "status": "missing_detection",
                            "reason": "no_target_class_at_threshold", "instances": len(classes),
                            "target_class_candidates": class_candidates})
            continue
        chosen = max(candidates, key=lambda index: (scores[index], np.count_nonzero(raw_masks[index])))
        if selected_class is None:
            selected_class = int(classes[chosen])  # lock target identity after first valid view
        mask = cv2.resize((raw_masks[chosen] > 0.5).astype(np.uint8), (image.shape[1], image.shape[0]),
                          interpolation=cv2.INTER_NEAREST) * 255
        if not np.any(mask):
            records.append({"image": path.name, "status": "missing_detection", "reason": "empty_mask"})
            continue
        mask_path = masks_dir / f"{path.stem}.png"
        cv2.imwrite(str(mask_path), mask)
        masks[path.name] = mask
        records.append({"image": path.name, "status": "detected", "mask": str(mask_path),
                        "class_id": int(classes[chosen]), "class_name": str(names.get(int(classes[chosen]), classes[chosen])),
                        "confidence": float(scores[chosen]), "detection_index": int(chosen),
                        "mask_pixels": int(np.count_nonzero(mask)),
                        "mask_coverage": float(np.count_nonzero(mask) / mask.size),
                        "mask_width": int(mask.shape[1]), "mask_height": int(mask.shape[0]),
                        "instances": len(classes), "target_class_candidates": class_candidates})
    metadata = {"target_class": selected_class, "confidence_threshold": confidence,
                "inference_image_size": image_size, "retina_masks": True, "images": records,
                "detected_images": len(masks), "missing_detections": len(image_paths) - len(masks)}
    metadata_path = Path(output_dir) / "detections.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not masks:
        raise ReconstructionError(f"YOLO found no usable target masks. See {metadata_path}.")
    return SegmentationResult(masks, metadata_path, metadata, selected_class)
