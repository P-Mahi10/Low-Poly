"""Per-vertex identity importance of a FLAME head, measured with the ArcFace likeness score.

The head is cut into patches (k-means; --patches on the front of the face, --other-patches on the rest). Each patch in turn loses its detail
(--passes Laplacian smoothing passes on that patch only, the rest fixed) and its colour is flattened to the
patch's mean, which is what decimation does to a low-poly mesh coloured per vertex or face; then the
likeness score is measured again: texture from the near-frontal photos, scored on the ~20 and ~50
degree photos (likeness.py's metric). The drop in score is the patch's importance, so the face parts that
make the head recognisable come out on top without anyone naming them. Spread to vertices and smoothed a
little across patch borders, square-rooted and scaled to 0-1. Output: <out>.npy (one value per head vertex) and
<out>.json (patch scores, baseline).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, open3d as o3d, scipy.sparse as sps
from scipy.cluster.vq import kmeans2
from likeness import (ROOT, ArcFace, landmark_embedding, load_photos, midpoint_subdivide, pose, render_aligned, score,
                      split_by_angle, texture)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path, required=True, help="refined FLAME head (refine_identity.py output)")
    ap.add_argument("--fit", type=Path, required=True, help="its .json (photo list)")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True, help="output stem")
    ap.add_argument("--patches", type=int, default=250, help="patches on the front of the face")
    ap.add_argument("--other-patches", type=int, default=40, help="patches on the rest of the head")
    ap.add_argument("--front-margin", type=float, default=0.0,
                    help="front of the face: FLAME template z above median + this (metres)")
    ap.add_argument("--geometry-only", action="store_true", help="smooth the shape but keep the photo colours")
    ap.add_argument("--flame-ids", type=Path, default=ROOT / "models" / "smplx" / "SMPL-X__FLAME_vertex_ids.npy")
    ap.add_argument("--smplx", type=Path, default=ROOT / "models" / "smplx" / "SMPLX_MALE.npz",
                    help="its template says which head vertices are the front of the face")
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    args = ap.parse_args()

    m = o3d.io.read_triangle_mesh(str(args.mesh)); V0 = np.asarray(m.vertices); F = np.asarray(m.triangles); n = len(V0)
    fit = json.loads(args.fit.read_text())
    emb = landmark_embedding(args.embedding); arc = ArcFace()
    photos = load_photos(fit["photos"], args.crops, args.cameras, args.images, args.landmarker, arc)
    poses = [pose(V0, F, p, emb) for p in photos]
    fr, mid, sd, _ = split_by_angle(V0, F, photos, poses, emb)
    test = mid + sd
    Ff, W = midpoint_subdivide(F, n, 2)
    s0 = score(V0, F, photos, poses, arc, fr, test, Ff, W)
    print(f"{len(fr)} texture photos, {len(test)} scored; baseline likeness {s0:.4f}")

    owner = np.asarray(W.argmax(1)).ravel()  # each subdivided vertex belongs to its nearest original vertex

    def flat_score(V, sel):
        Vf = W @ V
        col, _ = texture(Vf, Ff, [photos[i] for i in fr], [poses[i] for i in fr])
        if not args.geometry_only:
            fs = sel[owner]
            col[fs] = col[fs].mean(0)
        e_ = arc([render_aligned(Vf, Ff, col, photos[i], *poses[i]) for i in test])
        return float(np.mean([e_[j] @ photos[i].e for j, i in enumerate(test)]))

    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sps.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    Avg = sps.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    np.random.seed(0)
    z = np.load(args.smplx)["v_template"][np.load(args.flame_ids), 2]
    front = z > np.median(z) + args.front_margin
    lab = np.zeros(n, int)
    _, lf = kmeans2(V0[front], args.patches, minit="++", seed=0)
    _, lo = kmeans2(V0[~front], args.other_patches, minit="++", seed=0)
    lab[front] = lf; lab[~front] = lo + args.patches
    npatch = args.patches + args.other_patches
    drops = np.zeros(npatch); t0 = time.time()
    for k in range(npatch):
        sel = lab == k
        if not sel.any():
            continue
        V = V0.copy()
        for _ in range(args.passes):
            V[sel] = (Avg @ V)[sel]
        drops[k] = s0 - flat_score(V, sel)
        if k % 20 == 0:
            print(f"patch {k}/{npatch}: drop {drops[k]:+.4f} ({time.time() - t0:.0f}s)", flush=True)
    # square root: one patch (the lips) drops the score far more than the rest; this keeps the order but
    # stops it flattening eyes, nose and brow to near zero
    imp = np.sqrt(np.maximum(drops[lab], 0))
    for _ in range(3):
        imp = Avg @ imp
    imp = imp / max(np.percentile(imp, 99), 1e-9)
    imp = np.clip(imp, 0, 1)
    np.save(str(args.output) + ".npy", imp)
    Path(str(args.output) + ".json").write_text(json.dumps({"baseline": s0, "patch_labels": lab.tolist(),
                                                            "patch_drop": drops.tolist()}))
    print(f"saved {args.output}.npy; largest drop {drops.max():.4f}")


if __name__ == "__main__":
    main()
