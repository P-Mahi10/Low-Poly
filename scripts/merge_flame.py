"""Swap the face of the reconstructed head for the fitted FLAME face (from fit_flame.py).

Head points that sit on the FLAME face region (closest FLAME vertex is a face vertex, within
--radius of the head height, or up to --front-radius when they are in front of the face) are removed; the FLAME face samples (with normals and photo colours)
are added. Everything else (hair, back of the head, body) stays as it is. The input should carry
normals (e.g. complete_head.py's output) so pointcloud_to_mesh.py can mesh it directly.

  python scripts/merge_flame.py -i outputs/human_v1/person_head_completed.ply
      --flame outputs/human_v1/flame_head -o outputs/human_v1/person_flame.ply
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from complete_head import cut_head  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Replace the head's face with the fitted FLAME face.")
    ap.add_argument("--input", "-i", type=Path, required=True, help="cloud with normals (person_head_completed.ply)")
    ap.add_argument("--flame", type=Path, required=True, help="fit_flame.py output stem (uses <stem>.ply and <stem>_face.ply)")
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--radius", type=float, default=0.12,
                    help="remove head points within this fraction of the head height of the FLAME face")
    ap.add_argument("--front-radius", type=float, default=0.35,
                    help="also remove points in front of the FLAME face up to this fraction of the head height")
    args = ap.parse_args()

    cams = json.loads((args.cameras or args.input.parent / "cameras.json").read_text(encoding="utf-8"))
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in cams], axis=0)
    up /= np.linalg.norm(up)

    pcd = o3d.io.read_point_cloud(str(args.input))
    if not pcd.has_normals():
        raise RuntimeError("input has no normals; run complete_head.py first")
    P, C, N = np.asarray(pcd.points), np.asarray(pcd.colors), np.asarray(pcd.normals)
    head, neck_h, _, _ = cut_head(P, up)
    head_h = (P[head] @ up).max() - neck_h

    mesh = o3d.io.read_triangle_mesh(str(args.flame.with_suffix(".ply")))
    fv = np.asarray(mesh.vertices)
    face = o3d.io.read_point_cloud(str(args.flame.parent / (args.flame.name + "_face.ply")))
    fp = np.asarray(face.points)
    # FLAME vertices that belong to the face samples
    d_face, _ = cKDTree(fp).query(fv)
    is_face_v = d_face < 3 * np.median(cKDTree(fp).query(fp, k=2)[0][:, 1])
    mesh.compute_vertex_normals()
    fn = np.asarray(mesh.vertex_normals)
    d, idx = cKDTree(fv).query(P)
    # in front of the FLAME face (old face layers, mirrored/filled points): removed further out
    outside = ((P - fv[idx]) * fn[idx]).sum(1) > 0
    drop = head & is_face_v[idx] & ((d < args.radius * head_h) | (outside & (d < args.front_radius * head_h)))
    print(f"removed {int(drop.sum())} of {int(head.sum())} head points on the face; adding {len(fp)} FLAME face points")

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(np.vstack([P[~drop], fp]))
    out.colors = o3d.utility.Vector3dVector(np.vstack([C[~drop], np.asarray(face.colors)]))
    out.normals = o3d.utility.Vector3dVector(np.vstack([N[~drop], np.asarray(face.normals)]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.output), out)
    print(f"saved {args.output} ({len(out.points)} points)")


if __name__ == "__main__":
    main()
