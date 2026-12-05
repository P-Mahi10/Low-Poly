"""Colour a FLAME head from the photos: subdivide the mesh (5k -> 80k vertices with 2 passes) and blend the
photos that see each vertex, weighted by how squarely they see it. Vertices no posed photo sees (back of
the head: those photos have no face to pose by) keep the mesh's own colours.

  python scripts/texture_head.py --mesh outputs/human_v1/flame_mica_refined.ply --fit outputs/human_v1/flame_mica_fit.json \
      --crops outputs/head_crops --cameras outputs/human_v1/cameras.json --images data/input_images \
      -o outputs/human_v1/flame_mica_refined_textured.ply

--score also prints the ArcFace likeness (texture from the near-frontal photos, scored on the turned ones).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from likeness import (ROOT, ArcFace, landmark_embedding, landmark_error, load_photos, midpoint_subdivide, pose,
                      score, split_by_angle, texture)


def main() -> None:
    ap = argparse.ArgumentParser(description="Photo-blended per-vertex texture on a subdivided FLAME head.")
    ap.add_argument("--mesh", type=Path, required=True, help="FLAME head (5,023 vertices, FLAME's order)")
    ap.add_argument("--fit", type=Path, required=True, help="fit_flame.py _fit.json (which photos have a face)")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--subdivide", type=int, default=2, help="midpoint passes (each x4 triangles)")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    ap.add_argument("--score", action="store_true", help="also print the ArcFace likeness")
    args = ap.parse_args()

    m = o3d.io.read_triangle_mesh(str(args.mesh))
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    C0 = np.asarray(m.vertex_colors) if m.has_vertex_colors() else np.full((len(V), 3), 0.5)
    emb = landmark_embedding(args.embedding)
    arc = ArcFace()
    photos = load_photos(json.loads(args.fit.read_text(encoding="utf-8"))["photos"], args.crops, args.cameras,
                         args.images, args.landmarker, arc)
    poses = [pose(V, F, p, emb) for p in photos]
    print(f"{len(photos)} photos with a face; landmarks {landmark_error(V, F, photos, poses, emb):.2f}px")

    Ff, W = midpoint_subdivide(F, len(V), args.subdivide)
    Vf = W @ V
    col, seen = texture(Vf, Ff, photos, poses)
    col[~seen] = (W @ C0)[~seen] * 255
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vf), o3d.utility.Vector3iVector(Ff))
    out.vertex_colors = o3d.utility.Vector3dVector(np.clip(col / 255, 0, 1))
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), out)
    print(f"saved {args.output}: {len(Vf)} vertices, {int(seen.sum())} coloured from the photos")

    if args.score:
        fr, mid, sd, _ = split_by_angle(V, F, photos, poses, emb)
        for name, test in (("~20 deg", mid), ("~50 deg", sd)):
            if fr and test:
                s = score(V, F, photos, poses, arc, fr, test, Ff, W)
                print(f"ArcFace likeness, texture from {len(fr)} frontal photos, {name} photos ({len(test)}): {s:.3f}")


if __name__ == "__main__":
    main()
