import struct
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from reconstruction.colmap_pipeline import ReconstructionError
from reconstruction.object_filter import Camera, Image, filter_sparse_points, project_point
from reconstruction.segmentation import segment_registered_images


class _Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value


class _Segmenter:
    names = {56: "chair"}
    def __init__(self, detected=True): self.detected = detected; self.kwargs = None
    def predict(self, image, **kwargs):
        self.kwargs = kwargs
        if not self.detected: return [SimpleNamespace(masks=None, boxes=None)]
        boxes = SimpleNamespace(cls=_Tensor([56]), conf=_Tensor([0.9]))
        masks = SimpleNamespace(data=_Tensor([np.ones((4, 4), dtype=float)]))
        return [SimpleNamespace(masks=masks, boxes=boxes)]


def _image(path): assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))


def test_segmentation_saves_mask_and_records_missing_detection(tmp_path):
    image = tmp_path / "view.jpg"; _image(image)
    segmenter = _Segmenter()
    result = segment_registered_images([image], tmp_path / "seg", target_class=56, confidence=.4,
                                       image_size=1024, segmenter=segmenter)
    assert result.masks["view.jpg"].shape == (8, 8)
    assert result.metadata["images"][0]["status"] == "detected"
    assert result.metadata["images"][0]["mask_coverage"] == 1.0
    assert result.metadata["inference_image_size"] == 1024
    assert segmenter.kwargs == {"conf": .4, "imgsz": 1024, "retina_masks": True, "verbose": False}
    with pytest.raises(ReconstructionError, match="no usable target masks"):
        segment_registered_images([image], tmp_path / "missing", segmenter=_Segmenter(False))


def test_projection_checks_depth_and_uses_simple_radial_model():
    camera = Camera(1, "SIMPLE_RADIAL", 10, 10, np.array([2.0, 5.0, 5.0, 0.0]))
    image = Image(1, 1, "view.jpg", np.eye(3), np.zeros(3))
    assert project_point(np.array([0., 0., 2.]), image, camera) == (5.0, 5.0)
    assert project_point(np.array([0., 0., -1.]), image, camera) is None


def _binary_model(directory: Path):
    directory.mkdir()
    with (directory / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<QIiQQdddd", 1, 1, 1, 10, 10, 2., 2., 5., 5.))
    with (directory / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        for image_id, name in ((1, b"view.jpg\0"), (2, b"view2.jpg\0")):
            f.write(struct.pack("<IdddddddI", image_id, 1., 0., 0., 0., 0., 0., 0., 1)); f.write(name); f.write(struct.pack("<Q", 0))
    with (directory / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1)); f.write(struct.pack("<QdddBBBdQII", 1, 0., 0., 2., 1, 2, 3, 0., 2, 1, 0)); f.write(struct.pack("<II", 2, 0))


def test_filter_requires_multiview_support_and_preserves_original(tmp_path):
    model = tmp_path / "model"; _binary_model(model)
    original = tmp_path / "sparse_point_cloud.ply"; original.write_text("original", encoding="ascii")
    output = tmp_path / "object_sparse_point_cloud.ply"
    masks = {"view.jpg": np.full((10, 10), 255, dtype=np.uint8), "view2.jpg": np.full((10, 10), 255, dtype=np.uint8)}
    stats = filter_sparse_points(model, masks, output, min_views=2, min_ratio=0.5)
    assert stats["retained_points"] == 1
    assert original.read_text(encoding="ascii") == "original"
    with pytest.raises(ValueError, match="at least 2"):
        filter_sparse_points(model, masks, tmp_path / "bad.ply", min_views=1)
