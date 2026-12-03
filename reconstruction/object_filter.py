"""Distortion-aware filtering of COLMAP sparse points by YOLO masks."""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from config import DEFAULT_MIN_MASK_RATIO, DEFAULT_MIN_MASK_VIEWS
from reconstruction.colmap_pipeline import ReconstructionError, ply_vertex_count


_MODEL_PARAMS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
                 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
                 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


@dataclass(frozen=True)
class Camera: id: int; model: str; width: int; height: int; params: np.ndarray
@dataclass(frozen=True)
class Image: id: int; camera_id: int; name: str; rotation: np.ndarray; translation: np.ndarray
@dataclass(frozen=True)
class Point: xyz: np.ndarray; rgb: np.ndarray; track: Tuple[int, ...]


def _read(handle, fmt):
    size = struct.calcsize(fmt); data = handle.read(size)
    if len(data) != size: raise ReconstructionError("Truncated COLMAP binary model.")
    return struct.unpack(fmt, data)


def read_sparse_binary(model_dir: Path):
    """Read only the COLMAP binary fields needed for exact projection/filtering."""
    model_dir = Path(model_dir); cameras = {}; images = {}; points = []
    with (model_dir / "cameras.bin").open("rb") as handle:
        for _ in range(_read(handle, "<Q")[0]):
            camera_id, model_id, width, height = _read(handle, "<IiQQ")
            if model_id not in _MODEL_PARAMS: raise ReconstructionError(f"Unsupported COLMAP camera model ID {model_id}.")
            name, count = _MODEL_PARAMS[model_id]
            cameras[camera_id] = Camera(camera_id, name, width, height, np.asarray(_read(handle, "<" + "d" * count)))
    with (model_dir / "images.bin").open("rb") as handle:
        for _ in range(_read(handle, "<Q")[0]):
            image_id = _read(handle, "<I")[0]; values = _read(handle, "<" + "d" * 7 + "I")
            name = bytearray()
            while (char := handle.read(1)) != b"\x00":
                if not char: raise ReconstructionError("Truncated COLMAP image name.")
                name.extend(char)
            count = _read(handle, "<Q")[0]; handle.seek(count * struct.calcsize("<ddq"), 1)
            q = np.asarray(values[:4]); q /= np.linalg.norm(q); q0, q1, q2, q3 = q
            rotation = np.array([[1-2*(q2*q2+q3*q3),2*(q1*q2-q0*q3),2*(q1*q3+q0*q2)],
                                 [2*(q1*q2+q0*q3),1-2*(q1*q1+q3*q3),2*(q2*q3-q0*q1)],
                                 [2*(q1*q3-q0*q2),2*(q2*q3+q0*q1),1-2*(q1*q1+q2*q2)]])
            images[image_id] = Image(image_id, values[7], name.decode("utf-8"), rotation, np.asarray(values[4:7]))
    with (model_dir / "points3D.bin").open("rb") as handle:
        for _ in range(_read(handle, "<Q")[0]):
            _read(handle, "<Q"); xyz = np.asarray(_read(handle, "<ddd")); rgb = np.asarray(_read(handle, "<BBB")); _read(handle, "<d")
            count = _read(handle, "<Q")[0]; track = tuple(_read(handle, "<II")[0] for _ in range(count))
            points.append(Point(xyz, rgb, track))
    return cameras, images, points


def project_point(point: np.ndarray, image: Image, camera: Camera):
    """Project using COLMAP's camera model; unsupported models fail explicitly."""
    x, y, z = image.rotation @ point + image.translation
    if z <= 0: return None
    u, v = x / z, y / z; p = camera.params
    if camera.model in {"SIMPLE_PINHOLE", "PINHOLE"}:
        fx, fy, cx, cy = (p[0], p[0], p[1], p[2]) if camera.model == "SIMPLE_PINHOLE" else p[:4]
        return fx*u+cx, fy*v+cy
    if camera.model in {"SIMPLE_RADIAL", "RADIAL"}:
        f, cx, cy = p[:3]; r2 = u*u+v*v; scale = 1+p[3]*r2+(p[4]*r2*r2 if camera.model == "RADIAL" else 0)
        return f*u*scale+cx, f*v*scale+cy
    if camera.model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p; r2=u*u+v*v; radial=1+k1*r2+k2*r2*r2
        return fx*(u*radial+2*p1*u*v+p2*(r2+2*u*u))+cx, fy*(v*radial+p1*(r2+2*v*v)+2*p2*u*v)+cy
    raise ReconstructionError(f"Exact projection for COLMAP camera model {camera.model} is not implemented; refusing approximation.")


def _save_ply(path: Path, points: Sequence[Point]) -> None:
    with Path(path).open("w", encoding="ascii", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(points))
        handle.write("property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point in points: handle.write("%.8f %.8f %.8f %d %d %d\n" % (*point.xyz, *point.rgb))


def filter_sparse_points(model_dir: Path, masks: Mapping[str, np.ndarray], output_path: Path,
                         min_views: int = DEFAULT_MIN_MASK_VIEWS, min_ratio: float = DEFAULT_MIN_MASK_RATIO):
    """Keep tracked points with configurable multi-view object-mask support."""
    if min_views < 2: raise ValueError("min_views must be at least 2; one-view object classification is not allowed.")
    if not 0 < min_ratio <= 1: raise ValueError("min_ratio must be in (0, 1].")
    cameras, images, points = read_sparse_binary(model_dir); kept = []; supports = []
    for point in points:
        visible = support = 0
        for image_id in set(point.track):
            image = images.get(image_id)
            if image is None or image.name not in masks: continue
            uv = project_point(point.xyz, image, cameras[image.camera_id])
            if uv is None: continue
            u, v = round(uv[0]), round(uv[1]); mask = masks[image.name]
            if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]): continue
            visible += 1; support += bool(mask[v, u] > 0)
        required = max(min_views, int(np.ceil(visible * min_ratio)))
        if visible >= min_views and support >= required: kept.append(point); supports.append((visible, support))
    if not kept: raise ReconstructionError("No sparse points met the multi-view object-mask support threshold.")
    _save_ply(output_path, kept); count = ply_vertex_count(output_path)
    return {"original_points": len(points), "retained_points": count, "retained_percent": 100.0*count/len(points),
            "min_mask_views": min_views, "min_mask_ratio": min_ratio, "support": supports}
