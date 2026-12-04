"""Post-fusion YOLO filtering for an existing COLMAP dense workspace.

This module never invokes COLMAP: it consumes an already fused PLY plus the
matching undistorted ``dense/sparse`` model and ``dense/images`` directory.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

from reconstruction.colmap_pipeline import ReconstructionError
from reconstruction.object_filter import project_point, read_sparse_binary
from reconstruction.segmentation import segment_registered_images


def _vertices(path: Path):
    with Path(path).open("rb") as handle:
        header = bytearray()
        while b"end_header" not in header:
            char = handle.read(1)
            if not char or len(header) > 65536:
                raise ReconstructionError(f"Invalid PLY header: {path}")
            header.extend(char)
        while header[-1:] not in (b"\n", b"\r"):
            header.extend(handle.read(1))
        if header[-1:] == b"\r" and handle.peek(1)[:1] == b"\n":
            header.extend(handle.read(1))
        lines = header.decode("ascii", errors="replace").splitlines()
        binary = "format binary_little_endian 1.0" in lines
        ascii_mode = "format ascii 1.0" in lines
        if not (binary or ascii_mode):
            raise ReconstructionError("Only ASCII and binary little-endian dense PLY files are supported.")
        vertex_line = next((i for i, line in enumerate(lines) if line.startswith("element vertex ")), None)
        if vertex_line is None: raise ReconstructionError("Dense PLY has no vertex element.")
        count = int(lines[vertex_line].split()[2]); props = []
        for line in lines[vertex_line + 1:]:
            if line.startswith("element "): break
            words = line.split()
            if words[:1] == ["property"] and len(words) == 3: props.append((words[1], words[2]))
        names = [name for _, name in props]
        if not {"x", "y", "z"}.issubset(names): raise ReconstructionError("Dense PLY lacks x/y/z fields.")
        if not {"nx", "ny", "nz"}.issubset(names):
            raise ReconstructionError("Dense PLY lacks oriented nx/ny/nz normals required for Poisson reconstruction.")
        if ascii_mode:
            rows = [line.split() for line in handle.read().decode("ascii", errors="replace").splitlines() if line]
        else:
            types = {"char":"b", "uchar":"B", "short":"h", "ushort":"H", "int":"i", "uint":"I", "float":"f", "double":"d"}
            try: fmt = "<" + "".join(types[t] for t, _ in props)
            except KeyError as exc: raise ReconstructionError(f"Unsupported PLY scalar type: {exc.args[0]}") from exc
            raw = handle.read(struct.calcsize(fmt) * count)
            if len(raw) != struct.calcsize(fmt) * count: raise ReconstructionError("Truncated dense PLY.")
            rows = list(struct.iter_unpack(fmt, raw))
        xyz = np.asarray([[float(row[names.index(key)]) for key in ("x", "y", "z")] for row in rows])
        normals = np.asarray([[float(row[names.index(key)]) for key in ("nx", "ny", "nz")] for row in rows])
        if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) == 0):
            raise ReconstructionError("Dense PLY contains invalid or zero normals; refusing to create a Poisson input.")
        colors = np.asarray([[int(float(row[names.index(key)])) for key in ("red", "green", "blue")] if {"red","green","blue"}.issubset(names) else [255,255,255] for row in rows], dtype=np.uint8)
        return xyz, normals, colors


def _write(path: Path, xyz, normals, colors):
    with Path(path).open("w", encoding="ascii", newline="\n") as out:
        out.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(xyz))
        for point, normal, color in zip(xyz, normals, colors):
            out.write("%.8f %.8f %.8f %.8f %.8f %.8f %d %d %d\n" % (*point, *normal, *color))


def filter_dense(workspace: Path, yolo_model: Path, target_class="chair", min_views=2, min_ratio=.5,
                 confidence=.25, image_size=1280):
    workspace = Path(workspace); source = workspace / "dense_point_cloud.ply"; model = workspace / "dense" / "sparse"
    if min_views < 2: raise ValueError("min_views must be at least 2.")
    cameras, images, _ = read_sparse_binary(model)
    segmentation = segment_registered_images([workspace / "dense" / "images" / image.name for image in images.values()],
                                             workspace / "object_dense_segmentation", yolo_model, target_class, None,
                                             confidence, image_size)
    xyz, normals, colors = _vertices(source); selected = []; stats = {"behind_camera":0, "outside_image":0, "invalid_projection":0, "no_mask":0, "outside_mask":0, "insufficient_support":0}
    for index, point in enumerate(xyz):
        visible = support = 0
        for image in images.values():
            mask = segmentation.masks.get(image.name)
            if mask is None: stats["no_mask"] += 1; continue
            try: uv = project_point(point, image, cameras[image.camera_id])
            except ReconstructionError: stats["invalid_projection"] += 1; continue
            if uv is None: stats["behind_camera"] += 1; continue
            u, v = round(uv[0]), round(uv[1])
            if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]): stats["outside_image"] += 1; continue
            visible += 1
            if mask[v, u]: support += 1
            else: stats["outside_mask"] += 1
        if visible >= min_views and support >= max(min_views, int(np.ceil(visible * min_ratio))): selected.append(index)
        else: stats["insufficient_support"] += 1
    output = workspace / "object_dense_point_cloud.ply"; indices = np.asarray(selected, dtype=int); _write(output, xyz[indices], normals[indices], colors[indices])
    report = {"baseline":str(source), "filtered":str(output), "original_dense_points":len(xyz), "filtered_dense_points":len(selected), "retained_percent":100*len(selected)/len(xyz) if len(xyz) else 0, "normals": "preserved_from_stereo_fusion", "min_mask_views":min_views, "min_mask_ratio":min_ratio, "segmentation_metadata":str(segmentation.metadata_path), **stats}
    (workspace / "object_dense_filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="YOLO-filter an existing dense COLMAP cloud; does not run COLMAP.")
    parser.add_argument("--workspace", type=Path, required=True, help="Existing output directory containing dense_point_cloud.ply and dense/.")
    parser.add_argument("--yolo-model", type=Path, required=True); parser.add_argument("--target-class", default="chair")
    parser.add_argument("--min-mask-views", type=int, default=2); parser.add_argument("--min-mask-ratio", type=float, default=.5)
    parser.add_argument("--segmentation-confidence", type=float, default=.25); parser.add_argument("--segmentation-image-size", type=int, default=1280)
    args = parser.parse_args(); report = filter_dense(args.workspace, args.yolo_model, args.target_class, args.min_mask_views, args.min_mask_ratio, args.segmentation_confidence, args.segmentation_image_size)
    print(f"Filtered dense cloud: {report['filtered']} ({report['filtered_dense_points']} points)")

if __name__ == "__main__": main()
