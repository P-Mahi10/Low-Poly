"""Give the real head its facial relief (nose, lips, eye sockets, chin) from the fitted FLAME head,
without taking FLAME's overall face shape.

The fitted FLAME face is split into a smooth base (heavy Laplacian smoothing of the mesh) and the
relief = how far each FLAME vertex sticks out of that smooth base, along the base's normal, faded to
zero away from the face landmarks (no ears, neck or eye holes). The outline, jaw and size stay those
of the real head: each real vertex takes the relief at the FLAME spot seen at the same pixel of the
front photo (fit_flame.py placed FLAME to line up with that photo) and is moved by it along FLAME's
smooth normal there. Face triangles are subdivided first so the mesh can carry the detail.

  python scripts/relief_transfer.py -i outputs/human_v1/person_mesh_d9.ply
      --flame outputs/human_v1/flame_head.ply -o outputs/human_v1/person_mesh_relief.ply

Input: preferably the Poisson mesh of the completed head (smooth and dense, so the relief comes out
clean; its vertices are moved and the mesh is written back). A point cloud with normals also works,
but the real face has only ~800 noisy points in 2-3 layers, which turns the relief into lumps.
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

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Transfer FLAME's facial relief onto the real head.")
    ap.add_argument("--input", "-i", type=Path, required=True, help="head mesh (or cloud with normals)")
    ap.add_argument("--flame", type=Path, required=True, help="fitted FLAME mesh from fit_flame.py")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--smooth-iters", type=int, default=150, help="Laplacian smoothing steps for FLAME's base")
    ap.add_argument("--strength", type=float, default=1.0, help="multiply the relief (1 = FLAME's own depth)")
    ap.add_argument("--core", type=float, default=0.15,
                    help="full relief within this distance of the face landmarks (fraction of face size)")
    ap.add_argument("--fade", type=float, default=0.45, help="relief reaches zero at this distance")
    ap.add_argument("--max-in", type=float, default=0.05, help="deepest relief into the face (fraction of face size)")
    ap.add_argument("--relief-smooth", type=int, default=3, help="neighbour-averaging passes over the relief")
    ap.add_argument("--subdivide", type=int, default=2, help="midpoint subdivisions of the face triangles (mesh input)")
    ap.add_argument("--save-relief", action="store_true", help="also write the FLAME relief as vertex colours")
    args = ap.parse_args()

    cams = json.loads((args.cameras or args.input.parent / "cameras.json").read_text(encoding="utf-8"))
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in cams], axis=0)
    up /= np.linalg.norm(up)

    # FLAME: smooth base and relief
    fm = o3d.io.read_triangle_mesh(str(args.flame))
    V = np.asarray(fm.vertices).copy()
    F = np.asarray(fm.triangles)
    base = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    base = base.filter_smooth_laplacian(number_of_iterations=args.smooth_iters, lambda_filter=0.5)
    base.compute_vertex_normals()
    Vb, Nb = np.asarray(base.vertices), np.asarray(base.vertex_normals)
    relief = ((V - Vb) * Nb).sum(1)  # >0: sticks out (nose), <0: sunk in (eye sockets)

    emb = np.load(args.embedding)
    tri = V[F[emb["lmk_face_idx"].astype(np.int64)]]
    L = (tri * emb["lmk_b_coords"][:, :, None]).sum(1)  # face landmarks on the fitted FLAME
    face_size = np.linalg.norm(L - L.mean(0), axis=1).max()
    print(f"FLAME relief: nose {relief.max() / face_size:.1%} of face size out, "
          f"deepest {relief.min() / face_size:.1%} in")

    # real head points near the face
    in_mesh = o3d.io.read_triangle_mesh(str(args.input))
    is_mesh = len(in_mesh.triangles) > 0
    if is_mesh:  # preferred: the smooth, dense Poisson mesh of the real head
        # subdivide the triangles around the face so the mesh can carry nose/lip detail
        Vm, Fm = np.asarray(in_mesh.vertices), np.asarray(in_mesh.triangles)
        near = np.linalg.norm(Vm - L.mean(0), axis=1) < 1.5 * face_size
        sel = near[Fm].all(1)
        sub = o3d.geometry.TriangleMesh(in_mesh.vertices, o3d.utility.Vector3iVector(Fm[sel]))
        sub.remove_unreferenced_vertices()
        sub = sub.subdivide_midpoint(number_of_iterations=args.subdivide)
        rest = o3d.geometry.TriangleMesh(in_mesh.vertices, o3d.utility.Vector3iVector(Fm[~sel]))
        rest.remove_unreferenced_vertices()
        in_mesh = rest + sub
        in_mesh.merge_close_vertices(1e-9)
        print(f"subdivided {int(sel.sum())} face triangles into {len(sub.triangles)}")
        in_mesh.compute_vertex_normals()
        P = np.asarray(in_mesh.vertices).copy()
        N = np.asarray(in_mesh.vertex_normals)
    else:
        pcd = o3d.io.read_point_cloud(str(args.input))
        if not pcd.has_normals():
            raise RuntimeError("input has no normals; run complete_head.py first")
        P = np.asarray(pcd.points).copy()
        N = np.asarray(pcd.normals)
    head, _, _, _ = cut_head(P, up)

    # Relief only on FLAME's face (fades out by distance to the face landmarks on FLAME itself),
    # so ears, neck and eye holes never leak in.
    d_l, _ = cKDTree(L).query(V)
    x = np.clip((d_l / face_size - args.core) / (args.fade - args.core), 0, 1)
    relief *= 1 - x * x * (3 - 2 * x)
    # FLAME's open eye holes and eyelid folds give sharp spikes: clamp the depth into the face and
    # average the relief over neighbouring vertices a few times
    relief = np.clip(relief, -args.max_in * face_size, None)
    nbrs = [[] for _ in range(len(V))]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for i, j in zip(F[:, a], F[:, b]):
            nbrs[i].append(j)
            nbrs[j].append(i)
    nbrs = [np.unique(n) for n in nbrs]
    for _ in range(args.relief_smooth):
        relief = 0.5 * relief + 0.5 * np.array([relief[n].mean() if len(n) else 0.0 for n in nbrs])

    # Correspondence through the front photo: FLAME was placed so it lines up with the face in that
    # photo, so a real vertex takes the relief of the FLAME spot seen at the same pixel (the ray from
    # the camera through the vertex). Nearest-point matching instead pulls the wider real face onto
    # FLAME's sides and ears.
    fit = json.loads(args.flame.with_name(args.flame.stem + "_fit.json").read_text(encoding="utf-8"))
    cam = next(c for c in cams if c["image_name"] == fit["front_photo"])
    Cc = -np.asarray(cam["R"]).T @ np.asarray(cam["t"])
    dirs = P[head] - Cc
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(base))
    hit = scene.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(Cc[None], len(dirs), 0), dirs]).astype(np.float32)))
    pid = hit["primitive_ids"].numpy().astype(np.int64)
    ok = np.isfinite(hit["t_hit"].numpy())
    uv = hit["primitive_uvs"].numpy()
    t = F[np.where(ok, pid, 0)]
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    r = np.where(ok, (relief[t] * bary).sum(1), 0.0)
    nb = (Nb[t] * bary[:, :, None]).sum(1)
    nb /= np.linalg.norm(nb, axis=1, keepdims=True)
    # only the side of the real head that faces that camera (not the back of the head behind it)
    facing = -(N[head] * dirs).sum(1)
    w = ok * np.clip((facing - 0.1) / 0.3, 0, 1)
    # push along FLAME's smooth normal, not the point's own: the real points' normals are noisy and
    # there are 2-3 stacked face layers, so per-point normals turn the relief into lumps
    disp = (args.strength * w * r)[:, None] * nb
    P[head] += disp
    moved = w > 0.01
    print(f"moved {int(moved.sum())} of {int(head.sum())} head vertices/points; largest push out "
          f"{(w * r).max() / face_size:.1%}, largest push in "
          f"{(w * r).min() / face_size:.1%} of face size")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if is_mesh:
        in_mesh.vertices = o3d.utility.Vector3dVector(P)
        in_mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(args.output), in_mesh)
    else:
        out = o3d.geometry.PointCloud(pcd)
        out.points = o3d.utility.Vector3dVector(P)
        o3d.io.write_point_cloud(str(args.output), out)
    if args.save_relief:
        c = np.clip(0.5 + relief / (2 * np.abs(relief).max()), 0, 1)
        fm.vertex_colors = o3d.utility.Vector3dVector(np.stack([c, c, c], 1))
        o3d.io.write_triangle_mesh(str(args.output.with_name(args.output.stem + "_flame_relief.ply")), fm)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
