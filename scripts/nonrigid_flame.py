"""Non-rigid fit: bend the fitted FLAME head onto the real head, so it keeps FLAME's facial detail
(nose, lips, eyes) but takes the real head's shape (square jaw, width, hair volume).

Starts from fit_flame.py's mesh (already placed on the head) and moves every vertex freely,
minimising (PyTorch, CPU):
  data       distance from each FLAME vertex to a smooth "squarish circle" head shape: every
             horizontal slice of the real head is fitted with a superellipse (|x/a|^n + |z/c|^n = 1,
             n = 2 is an ellipse, higher is squarer) centred on FLAME's symmetry plane, and the
             parameters are smoothed over height (--target cloud pulls to the raw points instead);
             no pull on the inner face (the real cloud is flat there) or on the ears (FLAME's own
             ears are kept, blending in over 1.5 cm);
  detail     Laplacian term: each vertex keeps its offset from its neighbours' average as in FLAME,
             which keeps the facial relief while the overall shape changes;
  landmarks  the 105 FLAME face landmarks must still project onto MediaPipe's detections in the front
             photo, so the features stay where the photo has them;
  jaw line   FLAME's outline (silhouette vertices) must project onto MediaPipe's jaw contour in the
             front photo, so the jaw takes the photo's shape;
  smooth     a small penalty on the displacement differences between neighbours;
  symmetry   after every step each vertex's displacement is averaged with its mirror partner's.
Where there is no real data (eye holes, inside the mouth, behind the ears) FLAME stays as it was.

  python scripts/nonrigid_flame.py --flame outputs/human_v1/flame_head.ply
      --head-cloud outputs/human_v1/person_head_completed.ply --crops outputs/head_crops
      -o outputs/human_v1/flame_nonrigid.ply --merge-into outputs/human_v1/person_head_completed.ply
  python scripts/pointcloud_to_mesh.py -i outputs/human_v1/flame_nonrigid_merged.ply -o outputs/human_v1/person_mesh_nonrigid.ply -d 9
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from complete_head import cut_head  # noqa: E402
from face_landmarks_3d import MODEL_URL, detect  # noqa: E402
from fit_flame import Flame  # noqa: E402
from merge_head import umeyama  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# MediaPipe face-oval indices, lower half (right temple -> chin -> left temple)
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
JAW = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234]


def uniform_laplacian(n, faces):
    rows, cols = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        rows += [faces[:, a], faces[:, b]]
        cols += [faces[:, b], faces[:, a]]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    key = np.unique(rows * n + cols)
    rows, cols = key // n, key % n
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    vals = -1.0 / deg[rows]
    idx = np.concatenate([np.stack([rows, cols]), np.stack([np.arange(n), np.arange(n)])], 1)
    val = np.concatenate([vals, np.ones(n)])
    edges = np.unique(np.sort(np.stack([rows, cols], 1), 1), axis=0)
    return torch.sparse_coo_tensor(torch.as_tensor(idx), torch.as_tensor(val), (n, n)).coalesce(), edges


def superellipse_r(theta, a, c, n):
    return (np.abs(np.cos(theta) / a) ** n + np.abs(np.sin(theta) / c) ** n) ** (-1.0 / n)


def fit_slices(Q, n_slices=24, min_pts=30):
    """Q: head points in FLAME's frame (x left-right, y up, z forward). Per horizontal slice, fit a
    superellipse |x/a|^n + |(z-z0)/c|^n = 1 centred on the symmetry plane x = 0; then smooth every
    parameter over height with a cubic. Returns (y range, function y -> (z0, a, c, n))."""
    y = Q[:, 1]
    edges = np.linspace(np.percentile(y, 1), np.percentile(y, 99.5), n_slices + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = Q[(y >= lo) & (y < hi)]
        if len(q) < min_pts:
            continue
        x, z = q[:, 0], q[:, 2]
        sectors = np.unique(((np.arctan2(z - z.mean(), x) + np.pi) / (np.pi / 4)).astype(int))
        if len(sectors) < 5:  # need points most of the way round
            continue
        def res(p):
            z0, a, c, n = p
            th = np.arctan2(z - z0, x)
            return np.hypot(x, z - z0) - superellipse_r(th, a, c, n)
        r0 = np.percentile(np.abs(x), 90)
        p0 = [z.mean(), r0, np.ptp(z) / 2, 2.5]
        sol = least_squares(res, p0, loss="soft_l1", f_scale=0.05 * r0,
                            bounds=([z.min(), 0.2 * r0, 0.1 * r0, 2.0], [z.max(), 3 * r0, 3 * r0, 5.0]))
        rows.append([(lo + hi) / 2, *sol.x, len(q)])
    rows = np.asarray(rows)
    if len(rows) < 4:
        raise RuntimeError("too few head slices for the superellipse fit")
    w = np.sqrt(rows[:, 5])
    polys = [np.polyfit(rows[:, 0], rows[:, k], 3, w=w) for k in (1, 2, 3, 4)]

    def params(yq):
        z0, a, c, n = (np.polyval(p, yq) for p in polys)
        return z0, np.maximum(a, 1e-4), np.maximum(c, 1e-4), np.clip(n, 2.0, 5.0)
    return (rows[0, 0], rows[-1, 0]), params, rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-rigid fit of the FLAME head onto the real head.")
    ap.add_argument("--flame", type=Path, required=True, help="fit_flame.py mesh (uses <stem>_fit.json too)")
    ap.add_argument("--head-cloud", type=Path, required=True, help="completed head cloud (person_head_completed.ply)")
    ap.add_argument("--crops", type=Path, required=True, help="crop folder from crop_heads.py")
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to head cloud)")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--merge-into", type=Path, default=None,
                    help="also write this cloud (e.g. person_head_completed.ply) with its head replaced by "
                         "the fitted head, as <output stem>_merged.ply, ready for pointcloud_to_mesh.py")
    ap.add_argument("--outline-size", choices=["flame", "cloud"], default="flame",
                    help="superellipse width/depth from FLAME (photo-fitted, default) or from the cloud")
    ap.add_argument("--target", choices=["superellipse", "cloud"], default="superellipse",
                    help="pull towards a smooth squarish-round shape fitted to the head (default) or the raw points")
    ap.add_argument("--no-symmetry", action="store_true", help="let the left and right side move independently")
    ap.add_argument("--flame-model", type=Path, default=ROOT / "models" / "flame" / "flame2023_Open.pkl")
    ap.add_argument("--rounds", type=int, default=6, help="re-matching rounds")
    ap.add_argument("--iters", type=int, default=150, help="optimiser steps per round")
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--w-inner", type=float, default=0.0, help="data weight on the inner face (relative; 0 = FLAME detail only)")
    ap.add_argument("--w-detail", type=float, default=10.0)
    ap.add_argument("--w-lmk", type=float, default=0.5)
    ap.add_argument("--w-jaw", type=float, default=0.5)
    ap.add_argument("--outline-views", choices=["all", "front"], default="front",
                    help="match FLAME's face outline (eyes down to chin) to MediaPipe's in every photo "
                         "the face was found in, or only the jaw in the front photo (default; 'all' scored lower on ArcFace)")
    ap.add_argument("--w-smooth", type=float, default=0.1)
    ap.add_argument("--max-dist", type=float, default=0.25, help="ignore matches farther than this x head height")
    args = ap.parse_args()
    torch.manual_seed(0)

    cams_list = json.loads((args.cameras or args.head_cloud.parent / "cameras.json").read_text(encoding="utf-8"))
    cams = {c["image_name"]: c for c in cams_list}
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in cams_list], axis=0)
    up /= np.linalg.norm(up)
    fit = json.loads(args.flame.with_name(args.flame.stem + "_fit.json").read_text(encoding="utf-8"))
    cam = cams[fit["front_photo"]]
    K, R, t = (np.asarray(cam[k], float) for k in ("K", "R", "t"))

    mesh = o3d.io.read_triangle_mesh(str(args.flame))
    V0 = np.asarray(mesh.vertices).copy()
    F = np.asarray(mesh.triangles).astype(np.int64)
    cols = np.asarray(mesh.vertex_colors).copy()
    n = len(V0)

    # FLAME's own frame: x left-right, y up, z forward (canonical mesh with the fitted shape)
    flame = Flame(args.flame_model, n_shape=len(fit["shape"]))
    tt = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    with torch.no_grad():
        Vc = flame(tt(fit["shape"]), tt(fit["expr"]), tt(fit["jaw"])).numpy()
    sc, Rc, Tc = umeyama(Vc, V0)  # V0 ~= sc * Rc @ Vc + Tc
    to_canon = lambda X: ((X - Tc) @ Rc) / sc  # noqa: E731
    to_body = lambda Q: sc * Q @ Rc.T + Tc  # noqa: E731
    # mirror partners (FLAME's template is left-right symmetric)
    Tpl = flame.v_template.numpy()
    partner = cKDTree(Tpl).query(Tpl * np.array([-1.0, 1.0, 1.0]))[1]
    S = Rc @ np.diag([-1.0, 1.0, 1.0]) @ Rc.T  # the mirror, in the body's frame
    # ears: FLAME's own ears are kept (no pull), fading in over 1.5 cm around them
    ear = (np.abs(Tpl[:, 0]) > 0.068) & (Tpl[:, 1] > -0.07) & (Tpl[:, 1] < 0.03) & (Tpl[:, 2] > -0.07) & (Tpl[:, 2] < -0.015)
    w_ear = np.clip(cKDTree(Tpl[ear]).query(Tpl)[0] / 0.015, 0, 1)
    w_ear_t = torch.tensor(w_ear)[:, None]
    ring_all = (w_ear >= 1) & (cKDTree(Tpl[ear]).query(Tpl)[0] < 0.025)  # skin just around the ear
    ear_sides = [(torch.as_tensor((w_ear < 1) & (sgn * Tpl[:, 0] > 0)), torch.as_tensor(ring_all & (sgn * Tpl[:, 0] > 0)))
                 for sgn in (1.0, -1.0)]

    # target: real head points (above the neck)
    pcd = o3d.io.read_point_cloud(str(args.head_cloud))
    P = np.asarray(pcd.points)
    hm, neck_h, _, _ = cut_head(P, up)
    T = P[hm]
    head_h = (T @ up).max() - neck_h
    TN = np.asarray(pcd.normals)[hm] if pcd.has_normals() else None
    if TN is None:
        raise RuntimeError("head cloud needs normals (use complete_head.py's output)")
    tree = cKDTree(T)
    if args.target == "superellipse":
        # only from the chin up: below it the slices catch the neck, collar and shoulders
        emb = np.load(args.embedding)
        lf, lb = emb["lmk_face_idx"].astype(np.int64), emb["lmk_b_coords"]
        L0c = to_canon((V0[F[lf]] * lb[:, :, None]).sum(1))
        neck_c = L0c[:, 1].min()
        Tc_ = to_canon(T)
        # leave the ears (and the hair puffing out around them) out of the outline, or the slices
        # at ear height come out too wide and drag the skin under the ears out into flaps
        near_ear = cKDTree(to_canon(V0[ear])).query(Tc_)[0] < 0.025
        (y_lo, y_hi), cloud_params, rows = fit_slices(Tc_[(Tc_[:, 1] > neck_c) & ~near_ear])
        if args.outline_size == "flame":
            # the cloud's front-to-back depth is not reliable (DUSt3R flattens it: the cloud comes out
            # about as deep as it is wide), so only the squareness n comes from the cloud. Width,
            # depth and centre come from FLAME itself, whose face is fitted to the landmarks in all
            # the photos. Fitted on FLAME's skull and cheeks (no ears, no nose or lips).
            L0_ = (V0[F[lf]] * lb[:, :, None]).sum(1)
            fs_ = np.linalg.norm(L0_ - L0_.mean(0), axis=1).max()
            not_inner = cKDTree(L0_).query(V0)[0] > 0.3 * fs_
            Vc0 = to_canon(V0)
            _, flame_params, frows = fit_slices(Vc0[(Vc0[:, 1] > neck_c) & (w_ear >= 1) & not_inner], min_pts=15)

            def se_params(yq):
                z0, a, c, _ = flame_params(yq)
                return z0, a, c, cloud_params(yq)[3]
            print(f"outline size from FLAME: width {2 * frows[:, 2].max() * 100:.1f}, depth "
                  f"{2 * frows[:, 3].max() * 100:.1f} (cloud: {2 * rows[:, 2].max() * 100:.1f}, "
                  f"{2 * rows[:, 3].max() * 100:.1f}), FLAME units x100")
        else:
            se_params = cloud_params
        print(f"superellipse slices: {len(rows)}, roundness n from {rows[:, 4].min():.1f} to {rows[:, 4].max():.1f} "
              f"(2 = ellipse, higher = squarer)")

    # front-photo landmarks
    if not args.landmarker.is_file():
        import urllib.request
        args.landmarker.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, args.landmarker)
    crops = [c for c in json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))
             if c["source_image"] == fit["front_photo"]]
    lm2d = detect(args.crops, crops, args.landmarker, 3)[0]
    if lm2d is None:
        raise RuntimeError("no face found in the front photo crop")
    emb = np.load(args.embedding)
    lf, lb = emb["lmk_face_idx"].astype(np.int64), emb["lmk_b_coords"]
    lmk_uv = torch.tensor(lm2d[emb["landmark_indices"].astype(np.int64)])
    # only the jaw below the mouth corners: higher up, the outline runs past the ears and the
    # nearest mesh edge is the skin under the ear, which then gets dragged out into flaps
    mouth_v = lm2d[[61, 291], 1].mean()
    jaw_uv = lm2d[JAW][lm2d[JAW][:, 1] > mouth_v]
    face_w = float(np.ptp(lm2d[:, 0]))  # face width in pixels, to normalise 2D errors
    # face outline in every photo (eyes down to the chin): the head turned between photos, so each
    # photo gets its own head pose (PnP on the landmarks, redone every round)
    views = []
    if args.outline_views == "all":
        all_crops = {c["source_image"]: c for c in json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))}
        for ph in fit["photos"]:
            l2 = detect(args.crops, [all_crops[ph]], args.landmarker, 3)[0]
            if l2 is None or ph not in cams:
                continue
            eye_v = l2[[33, 263], 1].mean()
            views.append((np.asarray(cams[ph]["K"], float), l2[emb["landmark_indices"].astype(np.int64)],
                          l2[OVAL][l2[OVAL][:, 1] > eye_v], float(np.ptp(l2[:, 0]))))
        print(f"face outline matched in {len(views)} photos")

    # inner face (around the landmarks, minus the jaw rim): weaker data term
    L0 = (V0[F[lf]] * lb[:, :, None]).sum(1)
    face_size = np.linalg.norm(L0 - L0.mean(0), axis=1).max()
    d_l, _ = cKDTree(L0).query(V0)
    inner = np.clip(1 - (d_l / face_size - 0.05) / 0.25, 0, 1)
    w_vert = torch.tensor(1 - (1 - args.w_inner) * inner)

    Lap, edges = uniform_laplacian(n, F)
    V0_t = torch.tensor(V0)
    delta0 = torch.sparse.mm(Lap, V0_t)
    D = torch.zeros(n, 3, dtype=torch.float64, requires_grad=True)
    K_t, R_t, t_t = torch.tensor(K), torch.tensor(R), torch.tensor(t)
    e0, e1 = torch.as_tensor(edges[:, 0]), torch.as_tensor(edges[:, 1])
    edge_len = float(np.linalg.norm(V0[edges[:, 0]] - V0[edges[:, 1]], axis=1).mean())

    def project(X):
        x = (X @ R_t.T + t_t) @ K_t.T
        return x[:, :2] / x[:, 2:3]

    C = -R.T @ t
    opt = torch.optim.Adam([D], lr=2e-3 * head_h)
    for rnd in range(args.rounds):
        with torch.no_grad():
            V = (V0_t + D).numpy()
        m2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        m2.compute_vertex_normals()
        Nv = np.asarray(m2.vertex_normals)
        d, idx = tree.query(V)
        if args.target == "superellipse":
            Q = to_canon(V)
            z0, a, c, nn = se_params(Q[:, 1])
            th = np.arctan2(Q[:, 2] - z0, Q[:, 0])
            r = superellipse_r(th, a, c, nn)
            Qt = np.stack([r * np.cos(th), Q[:, 1], z0 + r * np.sin(th)], 1)
            tgt_np = to_body(Qt)
            # only where the surface faces outward along the slice (not creases behind the ears)
            Nc = Nv @ Rc
            radial = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], 1)
            valid = (Q[:, 1] > max(y_lo, neck_c)) & (Q[:, 1] < y_hi) & ((V @ up) > neck_h) & \
                ((Nc * radial).sum(1) > 0.5) & (np.sin(th) < 0.5)  # sides and back only: the
            # front of the face keeps FLAME's depth, which comes from the landmarks in the photos
        else:
            tgt_np = T[idx]
            # only matches on the same side of the surface (no snapping to inner face layers or to
            # the other side of the head) and above the neck
            valid = (d < args.max_dist * head_h) & ((Nv * TN[idx]).sum(1) > 0.3) & ((V @ up) > neck_h)
        tgt = torch.tensor(tgt_np)
        wv = w_vert * torch.tensor(valid.astype(np.float64) * w_ear)
        # silhouette in the front photo: vertices seen edge-on, below the eyes
        view = V - C
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        edge_on = np.abs((Nv * view).sum(1)) < 0.25
        low = (V @ up) < (L0 @ up).mean()
        cand = np.where(edge_on & low & (d_l < 1.6 * face_size) & (w_ear >= 1))[0]  # never the ears
        uvV = project(torch.tensor(V)).numpy()
        jaw_idx = cand[cKDTree(uvV[cand]).query(jaw_uv)[1]] if len(cand) else np.zeros(0, int)
        jaw_t = torch.tensor(jaw_uv)
        vterms = []
        if views:
            import cv2
            Lc = (V[F[lf]] * lb[:, :, None]).sum(1)
            for Kv, lmk_v, oval_v, fw in views:
                ok, rv, tv = cv2.solvePnP(Lc, lmk_v, Kv, None, flags=cv2.SOLVEPNP_EPNP)
                ok, rv, tv = cv2.solvePnP(Lc, lmk_v, Kv, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
                Rv, tv = cv2.Rodrigues(rv)[0], tv.ravel()
                Cv = -Rv.T @ tv
                vd = V - Cv
                vd /= np.linalg.norm(vd, axis=1, keepdims=True)
                cv_ = np.where((np.abs((Nv * vd).sum(1)) < 0.25) & low & (d_l < 1.6 * face_size) & (w_ear >= 1))[0]
                if len(cv_) == 0:
                    continue
                xc = (V[cv_] @ Rv.T + tv) @ Kv.T
                dd, j = cKDTree(xc[:, :2] / xc[:, 2:3]).query(oval_v)
                keep = dd < 0.15 * fw  # drop outline points with no mesh edge nearby
                if keep.sum():
                    vterms.append((torch.tensor(Kv), torch.tensor(Rv), torch.tensor(tv),
                                   torch.as_tensor(cv_[j[keep]]), torch.tensor(oval_v[keep]), fw))
        for it in range(args.iters):
            opt.zero_grad()
            X = V0_t + D
            r = torch.linalg.norm(X - tgt, dim=1) / head_h
            data = (wv * (r ** 2 / (r ** 2 + 0.03 ** 2))).sum() / wv.sum()  # Geman-McClure
            detail = ((torch.sparse.mm(Lap, X) - delta0) ** 2).sum(1).mean() / edge_len ** 2
            smooth = ((D[e0] - D[e1]) ** 2).sum(1).mean() / edge_len ** 2
            Lx = (X[torch.as_tensor(F[lf])] * torch.as_tensor(lb)[:, :, None]).sum(1)
            lmk = ((project(Lx) - lmk_uv) ** 2).sum(1).mean() / face_w ** 2 * 100
            if vterms:
                jaw = 0
                for Kv, Rv, tv, ji, ot, fw in vterms:
                    xc = (X[ji] @ Rv.T + tv) @ Kv.T
                    jaw = jaw + ((xc[:, :2] / xc[:, 2:3] - ot) ** 2).sum(1).mean() / fw ** 2 * 100
                jaw = jaw / len(vterms)
            else:
                jaw = ((project(X[torch.as_tensor(jaw_idx)]) - jaw_t) ** 2).sum(1).mean() / face_w ** 2 * 100 \
                    if len(jaw_idx) else torch.zeros((), dtype=torch.float64)
            loss = args.w_data * data + args.w_detail * detail + args.w_smooth * smooth \
                + args.w_lmk * lmk + args.w_jaw * jaw
            loss.backward()
            opt.step()
            with torch.no_grad():  # each ear moves as one piece with the skin around it
                for core, ring in ear_sides:
                    m = D.data[ring].mean(0)
                    D.data = w_ear_t * D.data + (1 - w_ear_t) * torch.where(core[:, None], m, D.data)
            if not args.no_symmetry:
                with torch.no_grad():
                    D.data = 0.5 * (D.data + D.data[torch.as_tensor(partner)] @ torch.tensor(S).T)
        with torch.no_grad():
            X = V0_t + D
            dt = np.linalg.norm(X.numpy() - tgt_np, axis=1)
            print(f"round {rnd + 1}: {int(valid.sum())} pulled, median distance to target {np.median(dt[valid]) / head_h:.1%} of head height, "
                  f"landmarks {float(lmk.sqrt()) * face_w / 10:.1f}px, jaw line {float(jaw.sqrt()) * face_w / 10:.1f}px, "
                  f"largest move {float(D.norm(dim=1).max()) / head_h:.1%}")

    V = (V0_t + D).detach().numpy()
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    out.vertex_colors = o3d.utility.Vector3dVector(cols)
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), out)
    (args.output.with_name(args.output.stem + "_fit.json")).write_text(json.dumps(fit, indent=2), encoding="utf-8")
    print(f"saved {args.output}")

    if args.merge_into is not None:
        body = o3d.io.read_point_cloud(str(args.merge_into))
        bp = np.asarray(body.points)
        bh, bneck, _, _ = cut_head(bp, up)
        keep = ~bh
        spacing = np.median(cKDTree(bp[keep][::10]).query(bp[keep][::10], k=2)[0][:, 1])
        sub = o3d.geometry.TriangleMesh(out)
        sub.remove_triangles_by_mask(((V[F] @ up) < bneck).any(1))
        sub.remove_unreferenced_vertices()
        n_pts = int(4 * sub.get_surface_area() / spacing ** 2)
        hs = sub.sample_points_uniformly(number_of_points=n_pts, use_triangle_normal=True)
        merged = o3d.geometry.PointCloud()
        merged.points = o3d.utility.Vector3dVector(np.vstack([bp[keep], np.asarray(hs.points)]))
        merged.colors = o3d.utility.Vector3dVector(np.vstack([np.asarray(body.colors)[keep], np.asarray(hs.colors)]))
        merged.normals = o3d.utility.Vector3dVector(np.vstack([np.asarray(body.normals)[keep], np.asarray(hs.normals)]))
        mp = args.output.with_name(args.output.stem + "_merged.ply")
        o3d.io.write_point_cloud(str(mp), merged)
        print(f"saved {mp}: body below the neck + {len(hs.points)} points of the fitted head")


if __name__ == "__main__":
    main()
