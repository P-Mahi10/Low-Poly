"""Importance for an object mesh: where a low-poly version needs its triangles.

Three cues, each 0-1 per vertex:
  shape   the importance/ package (curvature made scale-free, sharp edges, feature curves; photo edges when
          --images/--cameras are given), via importance_body.py
  thin    shape diameter: rays cast inwards against the normal (a small cone); a short distance to the opposite
          side means a thin part (chair legs, frames, handles), which decimation erases first
  ends    tips and rims: how far the surface turns within a small neighbourhood relative to its size, high at
          leg ends and around holes

Mixed as --mix "shape,thin,ends" (default 0.3, 0.5, 0.2), written as <out>.npy and a heatmap mesh <out>.ply.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def shape_diameter(mesh, rays=9, cone_deg=30):
    """Median distance to the opposite surface along inward rays (shape diameter function)."""
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices); N = np.asarray(mesh.vertex_normals)
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    a = np.cross(N, [1, 0, 0]); bad = np.linalg.norm(a, axis=1) < 0.1; a[bad] = np.cross(N[bad], [0, 1, 0])
    a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(N, a)
    t = np.tan(np.radians(cone_deg))
    offs = [(0, 0)] + [(np.cos(k), np.sin(k)) for k in np.linspace(0, 2 * np.pi, rays - 1, endpoint=False)]
    D = []
    for x, y in offs:
        d = -N + t * (x * a + y * b); d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = V + d * 1e-6 * np.linalg.norm(np.ptp(V, 0))
        h = s.cast_rays(o3d.core.Tensor(np.hstack([o, d]).astype(np.float32)))["t_hit"].numpy()
        D.append(h)
    D = np.array(D)
    D[~np.isfinite(D)] = np.nan
    return np.nanmedian(D, 0)


def smooth(values, mesh, passes=3):
    F = np.asarray(mesh.triangles); n = len(mesh.vertices)
    import scipy.sparse as sps
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sps.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    M = sps.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(passes):
        values = 0.5 * values + 0.5 * (M @ values)
    return values


def thin_cue(mesh):
    sdf = shape_diameter(mesh)
    diag = np.linalg.norm(np.ptp(np.asarray(mesh.vertices), 0))
    sdf = np.where(np.isfinite(sdf), sdf, np.nanmax(sdf))
    # log scale between the 5th and 95th percentile: thin -> 1, thick -> 0
    l = np.log(np.maximum(sdf, 1e-6 * diag))
    lo, hi = np.percentile(l, [5, 95])
    return smooth(np.clip((hi - l) / max(hi - lo, 1e-9), 0, 1), mesh), sdf


def ends_cue(mesh, k_ring=3):
    """Spread of normals in a k-ring: tips of legs, rims and corners turn a lot within a short distance."""
    mesh.compute_vertex_normals()
    N = np.asarray(mesh.vertex_normals); F = np.asarray(mesh.triangles); n = len(N)
    import scipy.sparse as sps
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sps.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1; A = A + sps.identity(n, format="csr")
    R = A
    for _ in range(k_ring - 1):
        R = R @ A
    R.data[:] = 1
    mean_n = R @ N / np.asarray(R.sum(1))
    spread = 1 - np.linalg.norm(mean_n, axis=1)  # 0 flat, -> 1 normals point every way
    lo, hi = np.percentile(spread, [50, 99])
    return np.clip((spread - lo) / max(hi - lo, 1e-9), 0, 1)


def main():
    ap = argparse.ArgumentParser(description="Importance for an object mesh (shape, thin parts, tips and rims).")
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--cameras", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True, help="output stem")
    ap.add_argument("--mix", default="0.3,0.5,0.2", help="weights of shape, thin, ends")
    args = ap.parse_args()
    import importance.cues_3d as c3
    from importance.config import Cues3DConfig, ImportanceConfig
    from importance.pipeline import run_importance_pipeline
    from importance_body import scale_free_curvature
    from importance.viz import export_colored_mesh
    c3.compute_multiscale_curvature = scale_free_curvature
    gdir = Path(str(args.output) + "_shape")
    run_importance_pipeline(args.mesh, args.images, args.cameras, None, gdir,
                            ImportanceConfig(cues_3d=Cues3DConfig(curvature_rings=(2, 4))))
    # the package cleans the mesh (drops degenerate faces, which opens holes), so move its values back onto
    # the input mesh by nearest vertex and compute everything else on the input mesh itself
    gmesh = o3d.io.read_triangle_mesh(str(gdir / "visualizations" / "guidance_colored_mesh.ply"))
    gval = np.load(gdir / "guidance" / "vertex_importance.npy")
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    from scipy.spatial import cKDTree
    shape = gval[cKDTree(np.asarray(gmesh.vertices)).query(np.asarray(mesh.vertices))[1]]
    thin, sdf = thin_cue(mesh)
    ends = ends_cue(mesh)
    w = np.array([float(x) for x in args.mix.split(",")])
    I = np.clip(w[0] * shape + w[1] * thin + w[2] * ends, 0, 1)
    np.save(str(args.output) + ".npy", I)
    np.savez(str(args.output) + "_cues.npz", shape=shape, thin=thin, ends=ends, sdf=sdf)
    export_colored_mesh(Path(str(args.output) + ".ply"), np.asarray(mesh.vertices), np.asarray(mesh.triangles), I, cmap_name="turbo")
    print(f"saved {args.output}.npy ({len(I)} vertices of {args.mesh.name}), cues in {args.output}_cues.npz")


if __name__ == "__main__":
    main()
