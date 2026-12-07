"""Shape importance for the SMPL-X body: runs the importance/ pipeline with one change (scale-free curvature).

1. Curvature is scale-free: importance/cues_3d.py measures |n . mean(v_j - v_i)|, a length, so large triangles
   (SMPL-X legs) score higher than small ones (the face). Here it is divided by the mean squared edge length of
   the same neighbourhood (2|n.d|/l^2 ~ mean curvature), measured over 2 and 4 rings instead of 1 and 3, and
   log-scaled against its median so fingers and ears don't flatten everything else to zero.
2. Nothing else: face and joint importance come from identity_importance.py and deformation_importance.py,
   and tune_importance.py chooses how to mix the three.
Output: <out>/guidance/... as the pipeline writes it (vertex_importance.npy is the shape map) and
<out>/importance_body.ply (turbo colours).
"""
import argparse, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import importance.cues_3d as c3
from importance.config import ImportanceConfig, Cues3DConfig
from importance.pipeline import run_importance_pipeline
from importance.viz import export_colored_mesh



def scale_free_curvature(vertices, vertex_normals, one_ring, rings=(2, 4)):
    out, cur = {}, one_ring
    for r in range(1, max(rings) + 1):
        if r > 1:
            nxt = [set(s) for s in cur]
            for v in range(len(vertices)):
                for nb in cur[v]:
                    nxt[v].update(one_ring[nb])
                nxt[v].discard(v)
            cur = nxt
        if r in rings:
            k = np.zeros(len(vertices))
            for v in range(len(vertices)):
                if cur[v]:
                    d = vertices[list(cur[v])] - vertices[v]
                    k[v] = 2 * abs(vertex_normals[v] @ d.mean(0)) / max((d ** 2).sum(1).mean(), 1e-20)
            out[r] = np.log1p(k / max(np.median(k), 1e-20))  # curvature spans decades (fingers vs back)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--cameras", type=Path)
    ap.add_argument("--masks", type=Path, help="<stem>_mask.png per photo")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--original-curvature", action="store_true", help="keep importance/'s curvature as is")
    args = ap.parse_args()

    cfg = ImportanceConfig(cues_3d=Cues3DConfig(curvature_rings=(2, 4) if not args.original_curvature else (1, 2, 3)))
    if not args.original_curvature:
        c3.compute_multiscale_curvature = scale_free_curvature
    res = run_importance_pipeline(args.mesh, args.images, args.cameras, args.masks, args.output, cfg)
    I = np.load(args.output / "guidance" / "vertex_importance.npy")
    from importance.io_utils import load_mesh
    from importance.mesh_prep import validate_and_repair_mesh
    V, F, _ = validate_and_repair_mesh(*load_mesh(args.mesh))
    export_colored_mesh(args.output / "importance_body.ply", V, F, I, cmap_name="turbo")
    print(f"saved {args.output / 'guidance' / 'vertex_importance.npy'} ({len(I)} vertices, mean {I.mean():.3f})")


if __name__ == "__main__":
    main()
