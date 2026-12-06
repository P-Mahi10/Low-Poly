"""Closed surface for an object's point cloud, ready for decimation.

Screened Poisson needs normals that point outwards, which thin parts (chair legs, a backrest frame) do not get
from a DUSt3R cloud; it then closes the space between them into a box, and its density trimming leaves holes
that QEM cannot collapse across. This builds the surface from occupancy instead:

  1. voxels of --voxel x the median point spacing; a voxel is solid if a point falls in it
  2. morphological closing (--close voxels) bridges gaps between points; enclosed cavities are filled
  3. the largest solid piece is kept
  4. marching cubes on the lightly blurred occupancy, then Taubin smoothing (keeps volume)
  5. bilateral normal filtering: bumps left by cloud noise are evened out, creases kept (QEM otherwise spends
     triangles on the bumps and the low-poly mesh comes out spiky)

The result is one closed, manifold surface with the object's real holes (a backrest gap stays a hole) and no
normals needed. Thin parts come out about one voxel thicker than the points. Colours: the 4 nearest cloud points.

  python scripts/object_mesh.py -i work/object_clean.ply -o work/object_mesh.ply
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree


def occupancy_mesh(points, voxel=2.5, close=2, blur=1.0, smooth=30):
    P = np.asarray(points)
    sp = float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))
    h = sp * voxel
    pad = h * (close + 4)
    lo = P.min(0) - pad
    dims = np.ceil((P.max(0) + pad - lo) / h).astype(int) + 1
    occ = np.zeros(dims, bool)
    occ[tuple(np.floor((P - lo) / h).astype(int).T)] = True
    if close:
        occ = ndimage.binary_closing(occ, ndimage.generate_binary_structure(3, 1), iterations=close)
    occ = ndimage.binary_fill_holes(occ)
    lab, n = ndimage.label(occ)
    if n > 1:
        occ = lab == (np.argmax(ndimage.sum(occ, lab, range(1, n + 1))) + 1)
    from skimage.measure import marching_cubes
    V, F, _, _ = marching_cubes(ndimage.gaussian_filter(occ.astype(np.float32), blur), 0.5)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V * h + lo), o3d.utility.Vector3iVector(F[:, ::-1].copy()))
    if smooth:
        m = m.filter_smooth_taubin(smooth)
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    return m, h


def bilateral_normal_smooth(m, iters=10, sigma_r=0.35, vertex_iters=10):
    """Feature-preserving smoothing (bilateral normal filtering, Zheng et al. 2011): each face normal is averaged with
    its neighbours', weighted by distance and by how similar the normals already are, so bumps on flat parts are
    evened out while creases (where neighbouring normals differ a lot) are left alone; then the vertices are moved
    to fit the filtered normals. Vertex count and connectivity do not change."""
    import scipy.sparse as sps
    V = np.asarray(m.vertices).copy(); F = np.asarray(m.triangles); nf = len(F)
    A = sps.coo_matrix((np.ones(3 * nf), (np.repeat(np.arange(nf), 3), F.ravel())), shape=(nf, len(V))).tocsr()
    FF = (A @ A.T).tocoo(); keep = FF.row != FF.col; fi, fj = FF.row[keep], FF.col[keep]  # faces sharing a vertex

    def faces(V):
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(a, 1e-12), a[:, 0] / 2, V[F].mean(1)

    n, a, c = faces(V)
    sigma_s = np.linalg.norm(c[fi] - c[fj], axis=1).mean()
    for _ in range(iters):
        w = a[fj] * np.exp(-((c[fi] - c[fj]) ** 2).sum(1) / (2 * sigma_s ** 2)) * np.exp(-((n[fi] - n[fj]) ** 2).sum(1) / (2 * sigma_r ** 2))
        nn = n * a[:, None]; np.add.at(nn, fi, w[:, None] * n[fj])
        n = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    cnt = np.bincount(F.ravel(), minlength=len(V))[:, None]
    for _ in range(vertex_iters):
        c = V[F].mean(1); d = np.zeros_like(V)
        for k in range(3):
            np.add.at(d, F[:, k], ((c - V[F[:, k]]) * n).sum(1, keepdims=True) * n)
        V = V + d / np.maximum(cnt, 1)
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), m.triangles)
    out.compute_vertex_normals()
    return out


def main():
    ap = argparse.ArgumentParser(description="Closed manifold surface from an object point cloud (occupancy + marching cubes).")
    ap.add_argument("-i", "--input", type=Path, required=True, help="cleaned object cloud (coloured)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--voxel", type=float, default=2.5, help="voxel size in median point spacings")
    ap.add_argument("--close", type=int, default=2, help="closing iterations (voxels) to bridge gaps")
    ap.add_argument("--blur", type=float, default=1.0, help="Gaussian blur of the occupancy before marching cubes (voxels)")
    ap.add_argument("--smooth", type=int, default=30, help="Taubin smoothing passes")
    ap.add_argument("--feature-smooth", type=int, default=10,
                    help="bilateral normal filtering passes: evens out bumps from cloud noise, keeps creases (0 = off)")
    args = ap.parse_args()
    pc = o3d.io.read_point_cloud(str(args.input))
    m, h = occupancy_mesh(np.asarray(pc.points), args.voxel, args.close, args.blur, args.smooth)
    if args.feature_smooth:
        m = bilateral_normal_smooth(m, args.feature_smooth)
    if pc.has_colors():
        P, C = np.asarray(pc.points), np.asarray(pc.colors)
        d, i = cKDTree(P).query(np.asarray(m.vertices), k=4)
        w = 1 / np.maximum(d, 1e-12)
        m.vertex_colors = o3d.utility.Vector3dVector((C[i] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), m)
    print(f"saved {args.output}: {len(m.triangles)} triangles, voxel {h:.5f}, watertight {m.is_watertight()}, "
          f"manifold {m.is_edge_manifold() and m.is_vertex_manifold()}")


if __name__ == "__main__":
    main()
