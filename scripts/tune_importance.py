"""Mix the importance maps by what the low-poly result looks like, not by hand.

Inputs (one value per SMPL-X body vertex, 0-1):
  identity  identity_importance.py (head only, put on the body through the FLAME vertex ids)
  deform    deformation_importance.py
  shape     the importance/ pipeline (scale-free curvature, importance_body.py)
QEM cost multiplier = 1 + boost * (w_id*identity + w_def*deform + w_shape*shape), weights summing to 1.
Each candidate mix is decimated to --faces with the importance build of lowpoly and scored on:
  likeness  the low-poly head (FLAME vertices snapped onto the low-poly surface), texture from the
            near-frontal photos, ArcFace on the ~20 deg photos (the ~50 deg ones are held out and only reported)
  posed     error added by posing (mm): the full body and the low-poly body are skinned with the same SMPL-X
            weights into --test-poses random poses (low-poly vertices take the weights of the closest point
            on the full mesh); per full-body vertex, distance to the posed low-poly surface minus its distance
            in the rest pose, floored at 0, averaged. Plain decimation error is left out, so this is the
            damage done where the body bends (collapsed elbows, pinched shoulders)
Choice (face first): among the mixes whose posed error is no worse than plain QEM at every budget, the one
with the highest likeness (mean over the budgets). The old equal-weight objective,
(likeness / likeness_plain - 1) + (posed_plain / posed - 1), is still written per candidate; it lets the posed
term win, since that moves by 10-15% where likeness moves by 1-3%. Grid over the weight simplex (--step) and --boosts. Writes <out>.json (all candidates, best)
and <out>_importance.npy (the best mix), and the x y z I text file lowpoly --importance reads.
"""
import argparse, json, subprocess, tempfile, time, itertools
from pathlib import Path
import numpy as np, open3d as o3d, torch
from fit_smplx import SMPLX, rodrigues
from likeness import ROOT, ArcFace, landmark_embedding, load_photos, midpoint_subdivide, pose, score, split_by_angle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", type=Path, required=True, help="fit_smplx.py body (SMPL-X vertex order)")
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--identity", type=Path, required=True)
    ap.add_argument("--deform", type=Path, required=True)
    ap.add_argument("--shape", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True, help="refined FLAME head (same frame as the body)")
    ap.add_argument("--fit", type=Path, required=True, help="its .json (photo list)")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--lowpoly", type=Path, required=True, help="lowpoly executable with --importance")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output stem")
    ap.add_argument("--faces", default="2000,5000", help="budgets the objective is averaged over")
    ap.add_argument("--step", type=float, default=0.2)
    ap.add_argument("--boosts", default="5,10,20")
    ap.add_argument("--weights", help="evaluate only this mix, 'identity,deform,shape' (no search)")
    ap.add_argument("--test-poses", type=int, default=20)
    ap.add_argument("--smplx", type=Path, default=ROOT / "models" / "smplx" / "SMPLX_MALE.npz")
    ap.add_argument("--flame-ids", type=Path, default=ROOT / "models" / "smplx" / "SMPL-X__FLAME_vertex_ids.npy")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    args = ap.parse_args()

    body = o3d.io.read_triangle_mesh(str(args.body)); V = np.asarray(body.vertices); F = np.asarray(body.triangles)
    fid = np.load(args.flame_ids)
    ident = np.zeros(len(V)); ident[fid] = np.load(args.identity)
    maps = {"identity": ident, "deform": np.load(args.deform), "shape": np.load(args.shape)}

    # likeness set-up (head in the body frame)
    hm = o3d.io.read_triangle_mesh(str(args.head)); Hv = np.asarray(hm.vertices); Hf = np.asarray(hm.triangles)
    emb = landmark_embedding(args.embedding); arc = ArcFace()
    photos = load_photos(json.loads(args.fit.read_text())["photos"], args.crops, args.cameras, args.images, args.landmarker, arc)
    poses = [pose(Hv, Hf, p, emb) for p in photos]
    fr, mid, sd, _ = split_by_angle(Hv, Hf, photos, poses, emb)
    Ff, W = midpoint_subdivide(Hf, len(Hv), 2)

    # skinning set-up: body back into SMPL-X model space
    p = json.loads(args.params.read_text())
    M = SMPLX(args.smplx, len(p["betas"]))
    Rg = rodrigues(torch.tensor([p["global_orient"]], dtype=torch.float64))[0].numpy()
    to_model = lambda X: ((X - np.array(p["transl"])) @ Rg) / p["scale"]  # noqa: E731
    betas = torch.tensor(p["betas"], dtype=torch.float64)
    J = (M.J_regressor @ (M.v_template + torch.einsum("vcs,s->vc", M.shapedirs, betas))).numpy()
    Wsk = M.weights.numpy()
    rng = np.random.default_rng(1)
    spread = np.full(21, 0.6); spread[[2, 5, 8, 11]] = 0.2
    As = []
    for _ in range(args.test_poses):
        pz = np.zeros((M.n_joints, 3)); pz[1:22] = rng.normal(0, 1, (21, 3)) * spread[:, None]
        R = rodrigues(torch.tensor(pz)).numpy(); G = [None] * M.n_joints
        for j in range(M.n_joints):
            T = np.eye(4); T[:3, :3] = R[j]; T[:3, 3] = J[j] - (J[M.parents[j]] if j else 0)
            G[j] = T if j == 0 else G[M.parents[j]] @ T
        G = np.stack(G); A = G.copy(); A[:, :3, 3] = G[:, :3, 3] - np.einsum("jab,jb->ja", G[:, :3, :3], J)
        As.append(A)
    skin = lambda X, Wv, A: np.einsum("vab,vb->va", np.einsum("vj,jab->vab", Wv, A)[:, :3, :3], X) + \
        np.einsum("vj,ja->va", Wv, A[:, :3, 3])  # noqa: E731
    Vm = to_model(V)
    full_posed = [skin(Vm, Wsk, A) for A in As]
    sc_full = o3d.t.geometry.RaycastingScene(); sc_full.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(body))

    tmp = Path(tempfile.mkdtemp())
    o3d.io.write_triangle_mesh(str(tmp / "in.ply"), o3d.geometry.TriangleMesh(body.vertices, body.triangles))

    budgets = [int(x) for x in args.faces.split(",")]

    def decimate(I, boost, faces):
        cmd = [str(args.lowpoly), str(tmp / "in.ply"), str(tmp / "out.ply"), "--faces", str(faces)]
        if I is not None:
            np.savetxt(tmp / "imp.txt", np.c_[V, I], fmt="%.9g"); cmd += ["--importance", str(tmp / "imp.txt"), "--boost", str(boost)]
        subprocess.run(cmd, check=True, capture_output=True)
        return o3d.io.read_triangle_mesh(str(tmp / "out.ply"))

    def evaluate(m):
        sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
        Hs = sc.compute_closest_points(o3d.core.Tensor(Hv.astype(np.float32)))["points"].numpy().astype(np.float64)
        s20 = score(Hs, Hf, photos, poses, arc, fr, mid, Ff, W)
        s50 = score(Hs, Hf, photos, poses, arc, fr, sd, Ff, W)
        Lv = np.asarray(m.vertices); Lf = np.asarray(m.triangles)
        cp = sc_full.compute_closest_points(o3d.core.Tensor(Lv.astype(np.float32)))
        tri = F[cp["primitive_ids"].numpy().astype(int)]; uv = cp["primitive_uvs"].numpy()
        bw = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
        Wl = (Wsk[tri] * bw[:, :, None]).sum(1)
        Lm = to_model(Lv); err = []
        e0 = sc.compute_distance(o3d.core.Tensor(V.astype(np.float32))).numpy()
        for A, Fp in zip(As, full_posed):
            pm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(skin(Lm, Wl, A)), o3d.utility.Vector3iVector(Lf))
            s2 = o3d.t.geometry.RaycastingScene(); s2.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(pm))
            ep = s2.compute_distance(o3d.core.Tensor(Fp.astype(np.float32))).numpy()
            err.append(np.maximum(ep - e0 / p["scale"], 0).mean() * 1000)  # model space is metres; e0 is in body units
        return {"likeness_20": s20, "likeness_50_heldout": s50, "posed_mm": float(np.mean(err)),
                "rest_mm": float(e0.mean() / p["scale"] * 1000)}

    t0 = time.time()
    full = evaluate(body)
    plain = {b: evaluate(decimate(None, 0, b)) for b in budgets}
    print(f"full mesh: likeness {full['likeness_20']:.4f}; plain QEM: {plain} ({time.time() - t0:.0f}s)", flush=True)
    n = round(1 / args.step)
    cands = []
    grid = [np.array([a, b, n - a - b]) / n for a, b in itertools.product(range(n + 1), repeat=2) if a + b <= n]
    if args.weights:
        grid = [np.array([float(x) for x in args.weights.split(",")])]
    for w in grid:
        I = w[0] * maps["identity"] + w[1] * maps["deform"] + w[2] * maps["shape"]
        for boost in [float(x) for x in args.boosts.split(",")]:
            per = {f: evaluate(decimate(I, boost, f)) for f in budgets}
            obj = float(np.mean([per[f]["likeness_20"] / plain[f]["likeness_20"] - 1 + plain[f]["posed_mm"] / per[f]["posed_mm"] - 1
                                 for f in budgets]))
            cands.append({"weights": dict(zip(maps, w.tolist())), "boost": boost, "objective": obj, "per_budget": per})
            print(f"w id/def/shape {w.round(2)} boost {boost:g}: " + "; ".join(
                f"{f}: likeness {per[f]['likeness_20']:.4f} posed {per[f]['posed_mm']:.3f}mm" for f in budgets) +
                f" -> {obj:+.4f} ({time.time() - t0:.0f}s)", flush=True)
    ok = [r for r in cands if all(r["per_budget"][f]["posed_mm"] <= plain[f]["posed_mm"] for f in budgets)] or cands
    best = max(ok, key=lambda r: np.mean([r["per_budget"][f]["likeness_20"] for f in budgets]))
    w = np.array(list(best["weights"].values()))
    I = w[0] * maps["identity"] + w[1] * maps["deform"] + w[2] * maps["shape"]
    np.save(str(args.output) + "_importance.npy", I)
    np.savetxt(str(args.output) + "_importance.txt", np.c_[V, I], fmt="%.9g")
    Path(str(args.output) + ".json").write_text(json.dumps({"faces": budgets, "full": full, "plain": plain,
                                                            "best": best, "candidates": cands}, indent=1))
    print(f"best: weights {best['weights']}, boost {best['boost']}, objective {best['objective']:+.4f}")


if __name__ == "__main__":
    main()
