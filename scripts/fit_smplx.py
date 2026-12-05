"""Fit SMPL-X to the person: shape and pose from the photos, then smooth symmetric offsets for clothes and
real proportions, with the refined FLAME head dropped in (SMPL-X's head is FLAME's mesh, so no seam).

Everything happens in the DUSt3R frame, with the DUSt3R cameras (the person stood still in a T-pose while
the photos were taken from all round).

  1. start     MediaPipe body joints triangulated from all photos; SMPL-X's rest pose is a T-pose, so a
               similarity (Umeyama) from its rest joints to the triangulated ones gives scale, rotation, place.
  2. joints    shape (--betas), body pose, scale and place: reprojection of 12 joints + feet/face points in
               every photo (Huber, % of body height in pixels); a photo whose MediaPipe left/right is swapped
               (back views) is detected and flipped. SMPL-X's head is held on the refined FLAME head.
  3. outline   + the person masks: vertices must project inside every mask (distance transform), and every
               mask edge must have a projected vertex near it; optionally the DUSt3R cloud (--w-cloud; off by default,
               as the cloud is flattened front to back).
  4. offsets   bulges along the rest-pose normals (so they move with the skeleton), smoothed over the
               mesh, left-right symmetric, none on the head or hands, at most --max-offset: same terms.
  5. head      SMPL-X's FLAME vertices replaced by the refined head (--head, with its hair); the neck
               below blends into it over a few rings.

Writes <out>.ply (posed body, refined head), <out>_params.json (betas, pose, scale, joints for later use),
<out>_vs_photos.jpg (mesh outline over the photos).

  python scripts/fit_smplx.py --obs outputs/body_obs --cameras outputs/human_v1/cameras.json \
      --cloud outputs/human_v1/person_head_completed.ply --head outputs/human_v1/flame_mica_refined.ply \
      --head-base outputs/human_v1/flame_mica.ply -o outputs/human_v1/body_smplx
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

from merge_head import umeyama

ROOT = Path(__file__).resolve().parents[1]
torch.set_default_dtype(torch.float64)

# MediaPipe Pose (33) -> SMPL-X joints (55): shoulders, elbows, wrists, hips, knees, ankles
MP2J = {11: 16, 12: 17, 13: 18, 14: 19, 15: 20, 16: 21, 23: 1, 24: 2, 25: 4, 26: 5, 27: 7, 28: 8}
# MediaPipe points matched to SMPL-X vertices (SMPL-X's OpenPose extra vertices): nose, eyes, ears, heels, big toes
MP2V = {0: 9120, 2: 9448, 5: 9929, 7: 6, 8: 616, 29: 8846, 30: 8635, 31: 5770, 32: 8463}
MP_SWAP = {1: 4, 2: 5, 3: 6, 7: 8, 9: 10, 11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22, 23: 24, 25: 26, 27: 28,
           29: 30, 31: 32}
MP_SWAP.update({v: k for k, v in MP_SWAP.items()})


def rodrigues(r):
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-8)
    k = r / th
    K = torch.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3) + s * K + (1 - c) * K @ K


class SMPLX:
    def __init__(self, path: Path, n_betas: int):
        d = np.load(path, allow_pickle=True)
        f64 = lambda a: torch.tensor(np.asarray(a, np.float64))  # noqa: E731
        self.v_template = f64(d["v_template"])
        self.shapedirs = f64(d["shapedirs"][:, :, :n_betas])
        self.posedirs = f64(np.asarray(d["posedirs"]).reshape(-1, np.asarray(d["posedirs"]).shape[-1]).T)
        self.J_regressor = f64(d["J_regressor"])
        self.weights = f64(d["weights"])
        self.parents = np.asarray(d["kintree_table"])[0].astype(np.int64)
        self.parents[0] = -1
        self.faces = np.asarray(d["f"], np.int64)
        self.n_joints = self.J_regressor.shape[0]

    def __call__(self, betas, pose, offsets=None):
        """pose: n_joints x 3 axis-angle. Returns posed vertices and joints (model units: metres)."""
        v = self.v_template + torch.einsum("vcs,s->vc", self.shapedirs, betas)
        J = self.J_regressor @ v
        if offsets is not None:
            v = v + offsets
        R = rodrigues(pose)
        pose_feat = (R[1:] - torch.eye(3)).reshape(-1)
        v = v + (pose_feat @ self.posedirs).reshape(-1, 3)
        G = [None] * self.n_joints
        for j in range(self.n_joints):
            T = torch.eye(4)
            T = torch.cat([torch.cat([R[j], (J[j] - (J[self.parents[j]] if j else 0))[:, None]], 1),
                           torch.tensor([[0.0, 0, 0, 1]])], 0)
            G[j] = T if j == 0 else G[self.parents[j]] @ T
        G = torch.stack(G)
        Jp = G[:, :3, 3]
        A = G.clone()
        A[:, :3, 3] = G[:, :3, 3] - torch.einsum("jab,jb->ja", G[:, :3, :3], J)
        Tv = torch.einsum("vj,jab->vab", self.weights, A)
        vp = torch.einsum("vab,vb->va", Tv[:, :3, :3], v) + Tv[:, :3, 3]
        return vp, Jp


def triangulate(Ps, uvs, ws):
    rows = []
    for P, uv, w in zip(Ps, uvs, ws):
        rows += [w * (uv[0] * P[2] - P[0]), w * (uv[1] * P[2] - P[1])]
    X = np.linalg.svd(np.asarray(rows))[2][-1]
    return X[:3] / X[3]


def uniform_laplacian(n, F):
    import scipy.sparse as sp
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    L = sp.identity(n) - sp.diags(1 / np.maximum(deg, 1)) @ A
    L = L.tocoo()
    return torch.sparse_coo_tensor(np.vstack([L.row, L.col]), L.data, (n, n)).coalesce(), e


def main() -> None:
    ap = argparse.ArgumentParser(description="SMPL-X body fit with the refined FLAME head.")
    ap.add_argument("--obs", type=Path, required=True, help="body_observations.py output folder")
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--cloud", type=Path, required=True, help="DUSt3R person cloud")
    ap.add_argument("--head", type=Path, required=True, help="refined FLAME head (with hair) to drop in")
    ap.add_argument("--head-base", type=Path, required=True, help="the same head before hair (holds SMPL-X's head)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output stem")
    ap.add_argument("--smplx", type=Path, default=ROOT / "models" / "smplx" / "SMPLX_NEUTRAL.npz")
    ap.add_argument("--flame-ids", type=Path, default=ROOT / "models" / "smplx" / "SMPL-X__FLAME_vertex_ids.npy")
    ap.add_argument("--betas", type=int, default=16)
    ap.add_argument("--iters", type=int, default=300, help="iterations per stage")
    ap.add_argument("--w-mask", type=float, default=1.0)
    ap.add_argument("--w-cloud", type=float, default=0.0,
                    help="pull to the DUSt3R cloud (off: the cloud is flattened front to back, like the head was)")
    ap.add_argument("--w-head", type=float, default=5.0)
    ap.add_argument("--w-smooth", type=float, default=50.0)
    ap.add_argument("--max-offset", type=float, default=0.06, help="offset cap, metres")
    ap.add_argument("--no-symmetry", action="store_true")
    ap.add_argument("--shirt-smooth", type=int, default=40,
                    help="Taubin passes over the torso after fitting: the shirt hides SMPL-X's chest and navel detail (0 = off)")
    ap.add_argument("--smooth-passes", type=int, default=15, help="smoothing passes over the offset field")
    args = ap.parse_args()

    model = SMPLX(args.smplx, args.betas)
    F = model.faces
    n = model.v_template.shape[0]
    flame_ids = np.load(args.flame_ids).astype(np.int64)
    cams = {c["image_name"]: c for c in json.loads(args.cameras.read_text(encoding="utf-8"))}
    obs = [o for o in json.loads((args.obs / "observations.json").read_text(encoding="utf-8")) if o["image_name"] in cams]
    Ks = [np.asarray(cams[o["image_name"]]["K"], float) for o in obs]
    Rs = [np.asarray(cams[o["image_name"]]["R"], float) for o in obs]
    ts = [np.asarray(cams[o["image_name"]]["t"], float) for o in obs]
    kp = [np.asarray(o["keypoints"]) for o in obs]
    vis = [np.asarray(o["visibility"]) for o in obs]
    masks = [cv2.imread(str(args.obs / o["mask"]), cv2.IMREAD_GRAYSCALE) > 127 for o in obs]
    print(f"{len(obs)} photos with body joints and masks")

    # ---- 1. start: triangulated joints vs SMPL-X's rest (T-pose) joints
    Ps = [K @ np.hstack([R, t[:, None]]) for K, R, t in zip(Ks, Rs, ts)]
    tri = {}
    # MediaPipe swaps left and right in some back views: triangulate from the photos where the face is
    # clearly seen first, then label every photo by which assignment fits those points, and redo
    swapped = [False] * len(obs)
    front = [i for i in range(len(obs)) if min(vis[i][2], vis[i][5]) > 0.8]
    for rnd in range(2):
        use_views = front if rnd == 0 else list(range(len(obs)))
        tri = {}
        for m in MP2J:
            use = [i for i in use_views if vis[i][MP_SWAP[m] if swapped[i] else m] > 0.5]
            if len(use) >= 3:
                tri[m] = triangulate([Ps[i] for i in use], [kp[i][MP_SWAP[m] if swapped[i] else m] for i in use],
                                     [1.0] * len(use))
        for i in range(len(obs)):
            e = [0.0, 0.0]
            for sw in (0, 1):
                for m, X in tri.items():
                    mm = MP_SWAP[m] if sw else m
                    x = Ps[i] @ np.r_[X, 1]
                    e[sw] += min(np.linalg.norm(x[:2] / x[2] - kp[i][mm]), 200) * (vis[i][mm] > 0.5)
            swapped[i] = e[1] < e[0]
    print(f"left/right swapped by MediaPipe in {sum(swapped)} photos")
    with torch.no_grad():
        _, J0 = model(torch.zeros(args.betas), torch.zeros(model.n_joints, 3))
    src = np.array([J0[MP2J[m]].numpy() for m in tri])
    dst = np.array([tri[m] for m in tri])
    s0, R0, T0 = umeyama(src, dst)
    print(f"start: {len(tri)} joints triangulated, scale {s0:.4f} units per metre")

    # head target: the refined FLAME head before hair, in this frame
    head_base = np.asarray(o3d.io.read_triangle_mesh(str(args.head_base)).vertices)
    head_full = o3d.io.read_triangle_mesh(str(args.head))
    hb_t = torch.tensor(head_base)

    # cloud
    pc = o3d.io.read_point_cloud(str(args.cloud)).voxel_down_sample(0.002 * np.ptp(dst[:, 1]) + 1e-9)
    C = np.asarray(pc.points)
    if len(C) > 8000:
        C = C[np.random.default_rng(0).choice(len(C), 8000, replace=False)]
    C_t = torch.tensor(C)

    # mask helpers: distance (px) to the mask for pixels outside it; edge samples
    dts, edges = [], []
    for mk in masks:
        dts.append(torch.tensor(cv2.distanceTransform((~mk).astype(np.uint8), cv2.DIST_L2, 5), dtype=torch.float64))
        cnt, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        e = np.vstack([c[:, 0, :] for c in cnt]).astype(float)
        edges.append(torch.tensor(e[np.linspace(0, len(e) - 1, min(300, len(e))).astype(int)]))
    body_px = [np.ptp(kp[i][vis[i] > 0.5][:, 1]) if (vis[i] > 0.5).sum() > 3 else 500.0 for i in range(len(obs))]

    Ks_t = [torch.tensor(K) for K in Ks]
    Rs_t = [torch.tensor(R) for R in Rs]
    ts_t = [torch.tensor(t) for t in ts]

    # small per-photo correction of the body's place (DUSt3R camera errors, the person shifting a little
    # between photos), kept small by a penalty; rotation about the body centre
    view_r = torch.zeros(len(obs), 3, requires_grad=True)
    view_t = torch.zeros(len(obs), 3, requires_grad=True)
    centre = torch.tensor(dst.mean(0))

    def project(X, i):
        X = (X - centre) @ rodrigues(view_r[i]).T + centre + view_t[i] * torch.exp(log_s)
        x = (X @ Rs_t[i].T + ts_t[i]) @ Ks_t[i].T
        return x[:, :2] / x[:, 2:3]

    # parameters (world = scale * R_g @ smplx + transl, with R_g, transl starting from the Umeyama fit)
    betas = torch.zeros(args.betas, requires_grad=True)
    body_pose = torch.zeros(model.n_joints, 3)
    body_pose = body_pose.requires_grad_(True)
    log_s = torch.tensor(np.log(s0), requires_grad=True)
    rg = torch.tensor(cv2.Rodrigues(R0)[0].ravel(), requires_grad=True)
    tr = torch.tensor(T0, requires_grad=True)
    offsets = torch.zeros(n, requires_grad=True)  # height along the rest-pose normal, before smoothing
    pose_mask = torch.ones(model.n_joints, 1)
    pose_mask[0] = 0  # global orientation is rg
    pose_mask[22:25] = 0  # jaw and eyes: the head comes from FLAME
    pose_mask[25:] = 0  # fingers stay flat

    # left-right partner per vertex (SMPL-X's template is symmetric about x = 0)
    tpl = model.v_template.numpy()
    partner = cKDTree(tpl).query(tpl * [-1, 1, 1])[1]
    hands = model.weights[:, 20:22].sum(1).numpy() + model.weights[:, 25:].sum(1).numpy() > 0.5
    head_v = np.zeros(n, bool)
    head_v[flame_ids] = True
    off_mask = torch.tensor((~(hands | head_v)).astype(float))[:, None]
    Lap, _e = uniform_laplacian(n, F)

    # offsets are bulges along the surface normal, smoothed over the mesh (a free 3D offset per vertex
    # came out spiky): D = normal * (smoothing^k @ h), symmetric left-right
    import scipy.sparse as sps
    A = sps.coo_matrix((np.ones(2 * len(_e)), (np.r_[_e[:, 0], _e[:, 1]], np.r_[_e[:, 1], _e[:, 0]])), shape=(n, n)).tocsr()
    Mavg = (0.5 * sps.identity(n) + 0.5 * sps.diags(1 / np.asarray(A.sum(1)).ravel()) @ A).tocoo()
    Msm = torch.sparse_coo_tensor(np.vstack([Mavg.row, Mavg.col]), Mavg.data, (n, n)).coalesce()

    def offset_field():
        h = offsets * off_mask[:, 0]
        if not args.no_symmetry:
            h = 0.5 * (h + h[torch.as_tensor(partner)])
        for _ in range(args.smooth_passes):
            h = torch.sparse.mm(Msm, h[:, None])[:, 0]
        h = args.max_offset * torch.tanh(h / args.max_offset)
        with torch.no_grad():
            v_rest = model.v_template + torch.einsum("vcs,s->vc", model.shapedirs, betas)
        m_ = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v_rest.numpy()), o3d.utility.Vector3iVector(F))
        m_.compute_vertex_normals()
        return h[:, None] * torch.tensor(np.asarray(m_.vertex_normals))

    def world(with_off):
        v, J = model(betas, body_pose * pose_mask, offset_field() if with_off else None)
        Rg = rodrigues(rg)
        s = torch.exp(log_s)
        return s * v @ Rg.T + tr, s * J @ Rg.T + tr

    def joint_loss(V, J):
        tot = 0
        for i in range(len(obs)):
            idx_mp, pts = [], []
            for m, j in MP2J.items():
                idx_mp.append(m), pts.append(J[j])
            for m, vi in MP2V.items():
                idx_mp.append(m), pts.append(V[vi])
            X = torch.stack(pts)
            src_ = [MP_SWAP.get(m, m) if swapped[i] else m for m in idx_mp]
            target = torch.tensor(kp[i][src_])
            w = torch.tensor(np.clip(vis[i][src_], 0, 1))
            r = 100 * torch.linalg.norm(project(X, i) - target, dim=1) / body_px[i]
            tot = tot + (w * torch.nn.functional.huber_loss(r, torch.zeros_like(r), delta=1.0, reduction="none")).sum() / w.sum()
        return tot / len(obs)

    def mask_loss(V):
        tot = 0
        sub = torch.arange(0, n, 3)
        for i in range(len(obs)):
            uv = project(V, i)
            H, W = dts[i].shape
            g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
            out = torch.nn.functional.grid_sample(dts[i][None, None], g, align_corners=True)[0, 0, 0]
            inside = (out / body_px[i] * 100).pow(2).mean()
            d = torch.cdist(edges[i], uv[sub]).min(1)[0]
            cover = (d / body_px[i] * 100).pow(2).clamp(max=25).mean()
            tot = tot + inside + cover
        return tot / len(obs)

    def cloud_loss(V):
        d = torch.cdist(C_t, V[::2]).min(1)[0] / torch.exp(log_s)  # metres
        return (d ** 2 / (d ** 2 + 0.03 ** 2)).mean() * 100

    def head_loss(V):
        return ((V[flame_ids] - hb_t) ** 2).sum(1).mean() / torch.exp(log_s) ** 2 * 1e4  # cm^2

    def run(params, iters, terms, lr):
        use_off = any(p is offsets for p in params)
        opt = torch.optim.Adam(params, lr=lr)
        for it in range(iters):
            opt.zero_grad()
            V, J = world(use_off)
            parts = {k: f(V, J) for k, f in terms.items()}
            loss = sum(parts.values())
            if use_off:
                D = offset_field()
                parts["smooth"] = args.w_smooth * (torch.sparse.mm(Lap, D) ** 2).sum(1).mean() * 1e4
                parts["small"] = 1.0 * (D ** 2).sum(1).mean() * 1e4
                loss = loss + parts["smooth"] + parts["small"]
            loss = loss + 1e-3 * (betas ** 2).sum() + 1e-2 * ((body_pose * pose_mask) ** 2).sum() \
                + 100 * (view_r ** 2).sum(1).mean() + 1e4 * (view_t ** 2).sum(1).mean()  # rad, metres
            loss.backward()
            opt.step()
        return {k: float(v) for k, v in parts.items()}

    # ---- 2. joints (and which photos have left/right swapped)
    J_terms = {"joints": lambda V, J: joint_loss(V, J), "head": lambda V, J: args.w_head * head_loss(V)}
    print("joints, rigid:", run([log_s, rg, tr], args.iters // 2, J_terms, 1e-2))
    print("joints, shape + pose:", run([betas, body_pose, log_s, rg, tr], args.iters, J_terms, 1e-2))

    # ---- 3. outlines + cloud
    full = dict(J_terms, mask=lambda V, J: args.w_mask * mask_loss(V), cloud=lambda V, J: args.w_cloud * cloud_loss(V))
    print("outline + cloud:", run([betas, body_pose, log_s, rg, tr, view_r, view_t], args.iters, full, 5e-3))
    print(f"per-photo corrections: median {np.degrees(view_r.detach().norm(dim=1).median()):.1f} deg, "
          f"{view_t.detach().norm(dim=1).median() * 100:.1f} cm")
    # ---- 4. offsets
    print("offsets:", run([offsets, body_pose, rg, tr, view_r, view_t], args.iters, full, 5e-4))

    # ---- 5. head swap with a blended neck
    with torch.no_grad():
        V, J = world(True)
    V = V.numpy()
    Vh = np.asarray(head_full.vertices)
    shift = np.zeros_like(V)
    shift[flame_ids] = Vh - V[flame_ids]
    # spread the head's neck-ring correction down the neck (geodesic-ish: rings of the mesh graph)
    adj = [[] for _ in range(n)]
    for a, b, c in F:
        adj[a] += [b, c]; adj[b] += [a, c]; adj[c] += [a, b]
    ring = set(flame_ids.tolist())
    known = {v: shift[v] for v in ring}
    frontier = ring
    for k in range(1, 6):
        nxt = set()
        for v in frontier:
            for u in adj[v]:
                if u not in known and u not in nxt:
                    nxt.add(u)
        for u in nxt:
            nb = [known[w] for w in adj[u] if w in known]
            known[u] = np.mean(nb, 0) * (1 - k / 6)
        frontier = nxt
    for v, d in known.items():
        V[v] = V[v] + d
    # ---- 6. shirt: SMPL-X's template has chest, nipple and navel detail a shirt would hide; smooth the torso
    #         (spine1-3 and collar skinning weights) with volume-keeping Taubin passes
    if args.shirt_smooth > 0:
        wt = np.clip((model.weights[:, [3, 6, 9, 13, 14]].sum(1).numpy() - 0.2) / 0.5, 0, 1)[:, None]
        Aavg = sps.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(args.shirt_smooth):
            for lam in (0.5, -0.53):
                V = V + lam * wt * (Aavg @ V - V)
    Vfinal = V
    cols = np.full((n, 3), 0.7)
    cols[flame_ids] = np.asarray(head_full.vertex_colors) if head_full.has_vertex_colors() else 0.7

    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vfinal), o3d.utility.Vector3iVector(F))
    out.vertex_colors = o3d.utility.Vector3dVector(cols)
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output) + ".ply", out)
    with torch.no_grad():
        _, J = world(True)
    (Path(str(args.output) + "_params.json")).write_text(json.dumps({
        "betas": betas.detach().tolist(), "body_pose": (body_pose * pose_mask).detach().tolist(),
        "global_orient": rg.detach().tolist(), "transl": tr.detach().tolist(), "scale": float(torch.exp(log_s)),
        "joints_world": J.numpy().tolist(), "swapped_photos": [o["image_name"] for o, s in zip(obs, swapped) if s],
        "offsets_max_m": float(offset_field().detach().norm(dim=1).max()), "centre": centre.tolist(),
        "view_corrections": {o["image_name"]: [view_r[i].tolist(), view_t[i].tolist()] for i, o in enumerate(obs)}}, indent=1), encoding="utf-8")

    # outline check sheet: mesh silhouette (red) vs mask (yellow) on every photo
    from PIL import Image
    tiles = []
    for i, o in enumerate(obs):
        H, W = masks[i].shape
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[masks[i]] = (90, 90, 90)
        with torch.no_grad():
            uv = project(torch.tensor(Vfinal), i).numpy().astype(np.int32)
        sil = np.zeros((H, W), np.uint8)
        for tri_ in uv[F]:
            cv2.fillConvexPoly(sil, tri_, 1)
        canvas[(sil > 0) & masks[i]] = (200, 200, 200)
        canvas[(sil > 0) & ~masks[i]] = (255, 60, 60)
        canvas[~(sil > 0) & masks[i]] = (255, 220, 0)
        th = cv2.resize(canvas, (W * 400 // max(H, W), H * 400 // max(H, W)))
        tile = np.full((400, 400, 3), 255, np.uint8)
        tile[:th.shape[0], :th.shape[1]] = th
        tiles.append(tile)
    while len(tiles) % 8:
        tiles.append(np.full((400, 400, 3), 255, np.uint8))
    Image.fromarray(np.vstack([np.hstack(tiles[k:k + 8]) for k in range(0, len(tiles), 8)])).save(
        str(args.output) + "_vs_masks.jpg", quality=85)
    print(f"saved {args.output}.ply, _params.json, _vs_masks.jpg (grey = both, red = mesh only, yellow = mask only)")


if __name__ == "__main__":
    main()
