"""Nudge the FLAME face shape towards what a face recogniser sees in the photos.

Starting from a fitted FLAME head (best: MICA shape, fit_flame.py --shape-from, plus hair_volume.py),
search the first --components shape coefficients with CMA-ES (no gradients needed, so no differentiable
renderer and no GPU) to maximise the ArcFace likeness between renders and photos:

  texture   from the near-frontal photos (< 10 deg), redone for every candidate shape;
  tuned on  the ~20 degree photos; a wrong shape smears the frontal texture when seen from the side;
  checked   on the ~50 degree photos, which the search never sees (printed before and after);
  kept      near the start (coefficients are unit variance: 0.002 * |delta|^2) and on the landmarks
            (penalty once the median landmark error grows by more than 0.2 px).

The hair stays as it was (the offset hair_volume.py added is carried over). Output: the refined
5,023-vertex head (colours of --mesh), <out>_nohair.ply (the same head without the hair offset, which
fit_smplx.py --head-base needs) and <out>.json with the coefficients and scores. Then run
texture_head.py on it. About 3 s per candidate on 4 CPU cores: 25 generations x 12 is ~15 minutes.

  python scripts/refine_identity.py --mesh outputs/human_v1/flame_mica_hair.ply --base outputs/human_v1/flame_mica.ply \
      --crops outputs/head_crops --cameras outputs/human_v1/cameras.json --images data/input_images \
      -o outputs/human_v1/flame_mica_refined.ply
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from fit_flame import Flame
from likeness import (ROOT, ArcFace, landmark_embedding, landmark_error, load_photos, midpoint_subdivide, pose,
                      score, split_by_angle)
from merge_head import umeyama


def main() -> None:
    ap = argparse.ArgumentParser(description="CMA-ES search of FLAME shape for ArcFace likeness.")
    ap.add_argument("--mesh", type=Path, required=True, help="head to refine (e.g. with hair)")
    ap.add_argument("--base", type=Path, required=True,
                    help="the fit_flame.py head it was made from (its _fit.json gives shape, expression, photos)")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--components", type=int, default=30, help="shape coefficients searched")
    ap.add_argument("--sigma", type=float, default=0.5, help="CMA-ES start step (shape coefficient units)")
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--flame-model", type=Path, default=ROOT / "models" / "flame" / "flame2023_Open.pkl")
    ap.add_argument("--embedding", type=Path, default=ROOT / "models" / "flame" / "mediapipe_landmark_embedding.npz")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    args = ap.parse_args()
    import cma

    fit = json.loads(args.base.with_name(args.base.stem + "_fit.json").read_text(encoding="utf-8"))
    mb = o3d.io.read_triangle_mesh(str(args.base))
    mh = o3d.io.read_triangle_mesh(str(args.mesh))
    Vb, F = np.asarray(mb.vertices), np.asarray(mb.triangles)
    hair = np.asarray(mh.vertices) - Vb  # whatever was added on top of the fit (hair)

    fl = Flame(args.flame_model, n_shape=len(fit["shape"]))
    tt = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    shape0 = np.array(fit["shape"])
    expr, jaw = tt(fit["expr"]), tt(fit["jaw"])
    with torch.no_grad():
        Vc = fl(tt(shape0), expr, jaw).numpy()
    s, R, T = umeyama(Vc, Vb)  # placement of the fit in the body frame
    k = min(args.components, len(shape0))

    def make(delta):
        sh = shape0.copy()
        sh[:k] += delta
        with torch.no_grad():
            v = fl(tt(sh), expr, jaw).numpy()
        return s * v @ R.T + T + hair

    emb = landmark_embedding(args.embedding)
    arc = ArcFace()
    photos = load_photos(fit["photos"], args.crops, args.cameras, args.images, args.landmarker, arc)
    V0 = make(np.zeros(k))
    poses0 = [pose(V0, F, p, emb) for p in photos]
    fr, mid, sd, ang = split_by_angle(V0, F, photos, poses0, emb)
    if not fr or not mid:
        raise RuntimeError(f"need near-frontal and ~20 degree photos (angles: {np.round(ang)})")
    print(f"{len(photos)} photos: {len(fr)} frontal (texture), {len(mid)} at ~20 deg (tuned), {len(sd)} at ~50 deg (check)")
    Ff, W = midpoint_subdivide(F, len(V0), 2)

    def evaluate(delta, groups):
        V = make(delta)
        poses = [pose(V, F, p, emb) for p in photos]
        return [score(V, F, photos, poses, arc, fr, g, Ff, W) if g else float("nan") for g in groups], \
            landmark_error(V, F, photos, poses, emb)

    t0 = time.time()
    (s_mid0, s_side0), lmk0 = evaluate(np.zeros(k), (mid, sd))
    print(f"start: ~20 deg {s_mid0:.3f}, ~50 deg {s_side0:.3f}, landmarks {lmk0:.2f}px ({time.time() - t0:.1f}s per candidate)")

    def objective(delta):
        (sm,), le = evaluate(delta, (mid,))
        return -(sm - 0.002 * float(np.sum(delta ** 2)) - 0.05 * max(0.0, le - lmk0 - 0.2))

    es = cma.CMAEvolutionStrategy(np.zeros(k), args.sigma, {"popsize": args.popsize, "maxiter": args.generations,
                                                            "verbose": -9, "seed": args.seed})
    while not es.stop():
        X = es.ask()
        es.tell(X, [objective(x) for x in X])
        print(f"generation {es.countiter}: best {-es.result.fbest:.4f}, |change| {np.linalg.norm(es.result.xbest):.2f}", flush=True)
    xb = np.asarray(es.result.xbest)
    (s_mid, s_side), lmk = evaluate(xb, (mid, sd))
    print(f"refined: ~20 deg {s_mid:.3f} (was {s_mid0:.3f}), ~50 deg {s_side:.3f} (was {s_side0:.3f}, not used "
          f"in the search), landmarks {lmk:.2f}px (was {lmk0:.2f})")

    nohair = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(make(xb) - hair), o3d.utility.Vector3iVector(F))
    nohair.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output.with_name(args.output.stem + "_nohair.ply")), nohair)
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(make(xb)), o3d.utility.Vector3iVector(F))
    out.vertex_colors = mh.vertex_colors
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), out)
    sh = shape0.copy()
    sh[:k] += xb
    args.output.with_suffix(".json").write_text(json.dumps(
        {"shape": sh.tolist(), "delta": xb.tolist(), "components": k, "photos": fit["photos"],
         "score_20deg": [s_mid0, s_mid], "score_50deg_heldout": [s_side0, s_side], "landmarks_px": [lmk0, lmk]},
        indent=1), encoding="utf-8")
    print(f"saved {args.output} and {args.output.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
