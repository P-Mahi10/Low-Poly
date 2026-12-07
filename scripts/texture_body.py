"""Colour the fitted SMPL-X body from the photos: subdivide it and blend the photos that see each vertex
(weighted by how squarely), using the DUSt3R cameras plus fit_smplx.py's per-photo corrections. The head
takes its colours from the textured refined head (texture_head.py), which was made from close-up face
crops and is much sharper than the whole-body photos are at head size.

  python scripts/texture_body.py --body outputs/human_v1/body_smplx.ply --params outputs/human_v1/body_smplx_params.json \
      --cameras outputs/human_v1/cameras.json --images data/input_images \
      --head-textured outputs/human_v1/flame_mica_refined_textured.ply -o outputs/human_v1/body_smplx_textured.ply
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

from likeness import ROOT, midpoint_subdivide, texture


class _Photo:
    pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Photo-blended colours on the fitted SMPL-X body.")
    ap.add_argument("--body", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True, help="fit_smplx.py _params.json")
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--head-textured", type=Path, default=None, help="texture_head.py output for the head")
    ap.add_argument("--flame-ids", type=Path, default=ROOT / "models" / "smplx" / "SMPL-X__FLAME_vertex_ids.npy")
    ap.add_argument("--smplx", type=Path, default=None, help="SMPL-X model (default models/smplx/SMPLX_NEUTRAL.npz)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--subdivide", type=int, default=2)
    args = ap.parse_args()

    m = o3d.io.read_triangle_mesh(str(args.body))
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    prm = json.loads(args.params.read_text(encoding="utf-8"))
    cams = {c["image_name"]: c for c in json.loads(args.cameras.read_text(encoding="utf-8"))}
    corr = prm.get("view_corrections", {})
    centre, scale = np.asarray(prm.get("centre", V.mean(0))), prm["scale"]
    photos, poses = [], []
    for name, c in cams.items():
        p = _Photo()
        p.img = np.asarray(Image.open(args.images / name).convert("RGB"))
        p.K = np.asarray(c["K"], float)
        R, t = np.asarray(c["R"], float), np.asarray(c["t"], float)
        if name in corr:  # X' = Rc (X - centre) + centre + dt * scale, then the camera
            Rc = cv2.Rodrigues(np.asarray(corr[name][0]))[0]
            off = centre - Rc @ centre + np.asarray(corr[name][1]) * scale
            R, t = R @ Rc, R @ off + t
        photos.append(p)
        poses.append((R, t))

    Ff, W = midpoint_subdivide(F, len(V), args.subdivide)
    Vf = W @ V
    col, seen = texture(Vf, Ff, photos, poses)
    col /= 255.0
    if (~seen).any():  # unseen (under the arms, soles): nearest seen colour
        idx = cKDTree(Vf[seen]).query(Vf[~seen])[1]
        col[~seen] = col[seen][idx]
    if args.head_textured:
        head = o3d.io.read_triangle_mesh(str(args.head_textured))
        Hv, Hc = np.asarray(head.vertices), np.asarray(head.vertex_colors)
        # front half of the head (face, front hair) from the close-up texture; the back of the head,
        # which no face photo sees, from the body photos (SMPL-X rest frame: z forward)
        tpl = np.load(ROOT / "models" / "smplx" / "SMPLX_NEUTRAL.npz")["v_template"] if args.smplx is None \
            else np.load(args.smplx)["v_template"]
        ids = np.load(args.flame_ids).astype(np.int64)
        z = tpl[ids, 2] - tpl[ids, 2].mean()
        is_head = np.zeros(len(V))
        is_head[ids] = np.clip(0.5 + z / 0.04, 0, 1)
        w = W @ is_head
        d, idx = cKDTree(Hv).query(Vf)
        w *= d < 0.02 * np.ptp(Vf, axis=0).max()
        col = (1 - w[:, None]) * col + w[:, None] * Hc[idx]
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vf), o3d.utility.Vector3iVector(Ff))
    out.vertex_colors = o3d.utility.Vector3dVector(np.clip(col, 0, 1))
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), out)
    print(f"saved {args.output}: {len(Vf)} vertices, {int(seen.sum())} coloured from {len(photos)} photos")


if __name__ == "__main__":
    main()
