"""Fit the FLAME head model to the face in the photos, colour it from the photos, and place it on the
reconstructed head.

Why per-photo poses: the head turned a little between photos, so triangulating face landmarks with
the body's cameras gives an incoherent face. Instead every photo gets its own head pose (relative
to its camera), while face shape, expression and jaw are shared by all photos:

  1. MediaPipe face landmarks in each head crop (face_landmarks_3d.py's detector), mapped to the
     original photo; 105 of them have a fixed spot on the FLAME mesh (mediapipe_landmark_embedding).
  2. Per photo: initial head pose from solvePnP against the FLAME template.
  3. Joint fit (PyTorch, CPU): shape (100), expression (50), jaw, and one pose per photo, minimising
     the robust 2D landmark error in pixels, with landmarks on the far side of the face weighted
     down. Regularised towards the average face.
  4. Colour: each vertex takes the colour of the photo that sees it most head-on (visibility checked
     by ray casting).
  5. Placement: FLAME posed in the most frontal photo's camera, converted to the body's frame with
     that camera from cameras.json. The only unknown is the size (body units per metre); it is
     scaled about the camera centre, so it still lines up with the face in that photo, and the size
     whose face sits best on the head points of --head-cloud wins. (ICP was tried and rotated the
     face off the photo.)

Outputs: <out>.ply (coloured FLAME mesh in the body's frame), <out>_face.ply (face-region points with
normals and colours, for merging), <out>_fit.json (parameters, per-photo errors).

  python scripts/fit_flame.py --crops outputs/head_crops --cameras outputs/human_v1/cameras.json
      --images data/input_images --head-cloud outputs/human_v1/person_single_layer_v2.ply
      -o outputs/human_v1/flame_head
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_landmarks_3d import MODEL_URL, detect  # noqa: E402
from complete_head import cut_head  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- FLAME
def rodrigues(r: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle -> (..., 3, 3)."""
    theta = torch.linalg.norm(r + 1e-8, dim=-1, keepdim=True)
    k = r / theta
    K = torch.zeros(r.shape[:-1] + (3, 3), dtype=r.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return torch.eye(3, dtype=r.dtype) + s * K + (1 - c) * K @ K


class Flame:
    def __init__(self, pkl: Path, n_shape=100, n_expr=50):
        d = pickle.load(open(pkl, "rb"), encoding="latin1")
        f64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
        self.faces = np.asarray(d["f"], np.int64)
        self.v_template = f64(d["v_template"])
        sd = np.asarray(d["shapedirs"])
        self.shapedirs = f64(sd[:, :, :n_shape])
        self.exprdirs = f64(sd[:, :, 300:300 + n_expr])
        self.posedirs = f64(np.asarray(d["posedirs"]).reshape(-1, 36).T)  # 36 x (V*3)
        self.J_regressor = f64(np.asarray(d["J_regressor"].todense()))
        self.weights = f64(d["weights"])
        self.parents = np.asarray(d["kintree_table"])[0].astype(np.int64)
        self.n_shape, self.n_expr = n_shape, n_expr

    def __call__(self, shape, expr, jaw, neck=None):
        """Vertices in FLAME's canonical frame (metres), head not rotated."""
        v = self.v_template + torch.einsum("vcs,s->vc", self.shapedirs, shape) \
            + torch.einsum("vcs,s->vc", self.exprdirs, expr)
        J = self.J_regressor @ v
        zero = torch.zeros(3, dtype=v.dtype)
        pose = torch.stack([zero, neck if neck is not None else zero, jaw, zero, zero])
        Rs = rodrigues(pose)
        pose_feat = (Rs[1:] - torch.eye(3, dtype=v.dtype)).reshape(-1)
        v = v + (pose_feat @ self.posedirs).reshape(-1, 3)
        # linear blend skinning
        G = []
        for i in range(5):
            T = torch.eye(4, dtype=v.dtype)
            T = T.clone()
            T[:3, :3] = Rs[i]
            T[:3, 3] = J[i] - (J[self.parents[i]] if i > 0 else 0)
            G.append(T if i == 0 else G[self.parents[i]] @ T)
        G = torch.stack(G)
        rest = torch.cat([J, torch.zeros(5, 1, dtype=v.dtype)], 1)[:, :, None]
        G = G - torch.cat([torch.zeros(5, 4, 3, dtype=v.dtype), G @ rest], 2)
        T = torch.einsum("vj,jab->vab", self.weights, G)
        vh = torch.cat([v, torch.ones(len(v), 1, dtype=v.dtype)], 1)
        return torch.einsum("vab,vb->va", T, vh)[:, :3]


# --------------------------------------------------------------------------- helpers
def lmk_points(v, faces, face_idx, bary):
    tri = v[torch.as_tensor(faces[face_idx])]  # L x 3 x 3
    return (tri * torch.as_tensor(bary)[:, :, None]).sum(1)


def vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces))
    m.compute_vertex_normals()
    return np.asarray(m.vertex_normals)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit FLAME to the photos and place it on the reconstructed head.")
    ap.add_argument("--crops", type=Path, required=True, help="crop folder from crop_heads.py")
    ap.add_argument("--cameras", type=Path, required=True, help="cameras.json of the full-photo run")
    ap.add_argument("--images", type=Path, required=True, help="original photos (for colour)")
    ap.add_argument("--head-cloud", type=Path, required=True, help="cloud with the head (for placement)")
    ap.add_argument("--output", "-o", type=Path, required=True, help="output path stem")
    ap.add_argument("--flame", type=Path, default=ROOT / "models" / "flame" / "flame2023_Open.pkl")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--shape-reg", type=float, default=1e-2, help="pull towards the average face shape")
    ap.add_argument("--shape-from", type=Path, default=None,
                    help="mica_shape.py json: start from MICA's identity shape (300 components) and pull towards it "
                         "instead of towards the average face")
    ap.add_argument("--shape-mode", choices=["prior", "fixed"], default="prior",
                    help="with --shape-from: let the landmarks adjust the shape (prior) or keep MICA's as is (fixed)")
    ap.add_argument("--expr-reg", type=float, default=1e-2)
    args = ap.parse_args()
    torch.manual_seed(0)

    if not args.landmarker.is_file():
        import urllib.request
        args.landmarker.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, args.landmarker)

    flame = Flame(args.flame, n_shape=300 if args.shape_from else 100)
    emb = np.load(args.embedding)
    lf, lb, lmi = emb["lmk_face_idx"].astype(np.int64), emb["lmk_b_coords"], emb["landmark_indices"].astype(np.int64)

    crops = json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))
    cams = {c["image_name"]: c for c in json.loads(args.cameras.read_text(encoding="utf-8"))}
    crops = [c for c in crops if c["source_image"] in cams]
    lms = detect(args.crops, crops, args.landmarker, 3)
    views = [(cams[c["source_image"]], p[lmi]) for c, p in zip(crops, lms) if p is not None]
    print(f"[1] face landmarks in {len(views)} of {len(crops)} photos")

    # ---- 2. per-photo initial pose (PnP against the template)
    import cv2
    with torch.no_grad():
        start = torch.tensor(json.loads(args.shape_from.read_text(encoding="utf-8"))["shape"], dtype=torch.float64) \
            if args.shape_from else torch.zeros(flame.n_shape, dtype=torch.float64)
        v0 = flame(start, torch.zeros(flame.n_expr, dtype=torch.float64),
                   torch.zeros(3, dtype=torch.float64))
        L0 = lmk_points(v0, flame.faces, lf, lb).numpy()
    rvecs, tvecs, Ks = [], [], []
    for cam, uv in views:
        K = np.asarray(cam["K"], float)
        ok, rv, tv = cv2.solvePnP(L0, uv.astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
        if not ok or tv[2] <= 0:
            tv = np.array([[0.0], [0.0], [K[0, 0] * 0.15 / np.ptp(uv[:, 0])]])
            rv = np.zeros((3, 1))
        ok, rv, tv = cv2.solvePnP(L0, uv.astype(np.float64), K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
        rvecs.append(rv.ravel())
        tvecs.append(tv.ravel())
        Ks.append(K)
    Ks_t = torch.tensor(np.stack(Ks))
    uv_t = torch.tensor(np.stack([v[1] for v in views]))
    scale_px = torch.tensor([np.ptp(v[1][:, 0]) + 1e-6 for v in views])[:, None]  # face width in px

    # ---- 3. joint fit
    shape0 = torch.tensor(json.loads(args.shape_from.read_text(encoding="utf-8"))["shape"], dtype=torch.float64) \
        if args.shape_from else torch.zeros(flame.n_shape, dtype=torch.float64)
    shape = shape0.clone().requires_grad_(not (args.shape_from and args.shape_mode == "fixed"))
    expr = torch.zeros(flame.n_expr, dtype=torch.float64, requires_grad=True)
    jaw = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    rv_t = torch.tensor(np.stack(rvecs), requires_grad=True)
    tv_t = torch.tensor(np.stack(tvecs), requires_grad=True)

    def project(v):
        L = lmk_points(v, flame.faces, lf, lb)  # L x 3
        R = rodrigues(rv_t)  # N x 3 x 3
        Xc = torch.einsum("nab,lb->nla", R, L) + tv_t[:, None, :]
        x = torch.einsum("nab,nlb->nla", Ks_t, Xc)
        return x[..., :2] / x[..., 2:3], Xc, R

    nrm_idx = flame.faces[lf]

    def landmark_weights(v, R):
        # landmarks whose surface faces away from the camera are guesses: weight them down
        with torch.no_grad():
            tri = v[torch.as_tensor(nrm_idx)]
            n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n = n / torch.linalg.norm(n, dim=-1, keepdim=True)
            L = lmk_points(v, flame.faces, lf, lb)
            nc = torch.einsum("nab,lb->nla", R, n)
            Xc = torch.einsum("nab,lb->nla", R, L) + tv_t[:, None, :]
            facing = -(nc * Xc / torch.linalg.norm(Xc, dim=-1, keepdim=True)).sum(-1)
            return facing.clamp(0.05, 1.0)

    stages = [([rv_t, tv_t], args.iters // 3, 1e-2),
              ([{"params": [rv_t, tv_t], "lr": 5e-3},
                {"params": [p for p in (shape, expr, jaw) if p.requires_grad], "lr": 5e-2}], args.iters, None)]
    for params, iters, lr in stages:
        opt = torch.optim.Adam(params, lr=lr) if lr else torch.optim.Adam(params)
        for it in range(iters):
            opt.zero_grad()
            v = flame(shape, expr, jaw)
            uv_hat, _, R = project(v)
            w = landmark_weights(v, R)
            r = 100 * torch.linalg.norm(uv_hat - uv_t, dim=-1) / scale_px  # % of face width
            data = (w * torch.nn.functional.huber_loss(r, torch.zeros_like(r), delta=2.0, reduction="none")).sum() / w.sum()
            reg = args.shape_reg * ((shape - shape0) ** 2).sum() + args.expr_reg * (expr ** 2).sum() + 10.0 * (jaw ** 2).sum()
            loss = data + reg
            loss.backward()
            with torch.no_grad():  # translation moves in metres; scale its step to the face size
                tv_t.grad *= 0.1
            opt.step()
            with torch.no_grad():
                jaw.data[1:] = 0  # jaw opens about x only
                jaw.data[0] = jaw.data[0].clamp(0.0, 0.3)
    with torch.no_grad():
        v = flame(shape, expr, jaw)
        uv_hat, Xc, R = project(v)
        err_px = torch.linalg.norm(uv_hat - uv_t, dim=-1)
        w = landmark_weights(v, R)
    per_view = [(views[i][0]["image_name"], float(err_px[i][w[i] > 0.3].median()) if (w[i] > 0.3).any() else float("nan"))
                for i in range(len(views))]
    print("[3] FLAME fit: median landmark error per photo (visible landmarks): " +
          ", ".join(f"{n.split(' at ')[-1]} {e:.1f}px" for n, e in per_view))
    print(f"    shape |b|={float(shape.detach().norm()):.2f}, expression |e|={float(expr.detach().norm()):.2f}, jaw {float(jaw[0]):.3f} rad")

    V = v.numpy()
    F = flame.faces
    Nv = vertex_normals(V, F)

    # ---- 4. colour: most head-on photo with a clear line of sight
    mesh_t = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.int32)))
    cols = np.zeros_like(V)
    best = np.full(len(V), -1.0)
    Rn, tn = R.numpy(), tv_t.detach().numpy()
    for i, (cam, _) in enumerate(views):
        img = np.asarray(ImageOps.exif_transpose(Image.open(args.images / cam["image_name"])).convert("RGB")) / 255.0
        # camera centre in FLAME's frame
        C = -Rn[i].T @ tn[i]
        dirs = V - C
        dist = np.linalg.norm(dirs, axis=1)
        dirs /= dist[:, None]
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh_t)
        rays = np.hstack([np.repeat(C[None], len(V), 0), dirs]).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        visible = hit > dist - 1e-3
        facing = -(Nv * dirs).sum(1)
        Xc_i = V @ Rn[i].T + tn[i]
        x = Xc_i @ np.asarray(cam["K"]).T
        u, vv = x[:, 0] / x[:, 2], x[:, 1] / x[:, 2]
        inside = (u >= 0) & (vv >= 0) & (u < img.shape[1] - 1) & (vv < img.shape[0] - 1)
        better = visible & inside & (facing > best)
        cols[better] = img[vv[better].astype(int), u[better].astype(int)]
        best[better] = facing[better]
    print(f"[4] colour: {int((best > 0).sum())} of {len(V)} vertices coloured from a photo")

    # ---- 5. placement on the body's head
    front = int(np.argmax([np.dot(Rn[i][:, 2] * -1, [0, 0, 1]) for i in range(len(views))]))  # face toward camera
    cam = views[front][0]
    Rb, tb = np.asarray(cam["R"]), np.asarray(cam["t"])
    bp = np.asarray(o3d.io.read_point_cloud(str(args.head_cloud)).points)
    allcams = list(cams.values())
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in allcams], axis=0)
    up /= np.linalg.norm(up)
    hm, neck_h, _, _ = cut_head(bp, up)
    head = bp[hm]
    head_h = (head @ up).max() - neck_h
    Vc = V @ Rn[front].T + tn[front]  # front camera frame, metres
    # body units per metre: depth of the body's head in that camera over the depth of the FLAME head
    sigma = float((Rb @ head.mean(0) + tb)[2] / Vc.mean(0)[2])
    Vw = (Rb.T @ (sigma * Vc - tb).T).T
    # face region: vertices near an embedded landmark's area, in front of the head
    L = lmk_points(torch.tensor(V), F, lf, lb).numpy()
    from scipy.spatial import cKDTree
    d_l, _ = cKDTree(L).query(V)
    face = d_l < 0.012  # within 1.2 cm of the landmark set
    # Scale about the camera centre: the FLAME head keeps projecting exactly onto the face in the
    # front photo, only its depth/size changes. Pick the size whose face sits best on the head points.
    tree = cKDTree(head)
    best_s, best_c = sigma, np.inf
    for f in np.linspace(0.6, 1.6, 101):
        Vt = (Rb.T @ (f * sigma * Vc[face] - tb).T).T
        cost = np.median(tree.query(Vt)[0])
        if cost < best_c:
            best_s, best_c = f * sigma, cost
    Vw = (Rb.T @ (best_s * Vc - tb).T).T
    print(f"[5] placed with photo {cam['image_name']}: size x{best_s / sigma:.2f} of the depth estimate, "
          f"face to head points median {best_c / head_h:.1%} of head height")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vw), o3d.utility.Vector3iVector(F))
    mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(args.output.with_suffix(".ply")), mesh)
    # dense face samples for merging (with normals and colours)
    fm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vw), o3d.utility.Vector3iVector(F[face[F].all(1)]))
    fm.vertex_colors = o3d.utility.Vector3dVector(cols)
    fm.remove_unreferenced_vertices()
    fm.compute_vertex_normals()
    spacing = np.median(cKDTree(head).query(head, k=2)[0][:, 1])
    n_pts = int(4 * fm.get_surface_area() / (spacing ** 2))  # twice as dense as the cloud, to keep nose/lip detail
    fp = fm.sample_points_uniformly(number_of_points=max(n_pts, 2000), use_triangle_normal=True)
    o3d.io.write_point_cloud(str(args.output.parent / (args.output.name + "_face.ply")), fp)
    info = {"photos": [v[0]["image_name"] for v in views], "median_err_px": dict(per_view),
            "shape": shape.detach().tolist(), "expr": expr.detach().tolist(), "jaw": jaw.detach().tolist(),
            "front_photo": cam["image_name"], "placement_median": float(best_c / head_h)}
    (args.output.parent / (args.output.name + "_fit.json")).write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved {args.output.with_suffix('.ply')} and {args.output.name}_face.ply ({len(fp.points)} points)")


if __name__ == "__main__":
    main()
