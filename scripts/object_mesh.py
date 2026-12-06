"""Closed surface for an object's point cloud, ready for decimation.

Screened Poisson needs normals that point outwards, which thin parts (chair legs, a backrest frame) do not get
from a DUSt3R cloud; it then closes the space between them into a box, and its density trimming leaves holes
that QEM cannot collapse across. This builds the surface from occupancy instead:

  1. voxels of --voxel x the median point spacing, but never more than --max-res voxels across the object (a dense
     cloud otherwise gives voxels so small that the cloud's noise becomes lumps QEM spends triangles on); a voxel
     is solid if a point falls in it
  2. morphological closing (--close voxels) bridges gaps between points; enclosed cavities are filled
  3. the largest solid piece is kept
  4. marching cubes on the lightly blurred occupancy (no Taubin smoothing by default: on a seat or backrest only
     a few voxels thick it pulls the two sides through each other, and the folds end up in the low poly)
  5. bilateral normal filtering: bumps left by cloud noise are evened out, creases kept (QEM otherwise spends
     triangles on the bumps and the low-poly mesh comes out spiky)
  6. flat parts (seat, backrest) are found from their smoothed normals and moved onto their planes, so QEM can cover
     each with a few large triangles (--flatten)

The result is one closed, manifold surface with the object's real holes (a backrest gap stays a hole) and no
normals needed. Thin parts come out about one voxel thicker than the points. Colours: the 4 nearest cloud points.

  python scripts/object_mesh.py -i work/object_clean.ply -o work/object_mesh.ply

--surface poisson builds the earlier surface instead, for comparison: screened Poisson (pointcloud_to_mesh.py) on
normals estimated at the cloud's own scale and turned towards the photo cameras, then the largest piece. It boxes in
thin legs and its density trimming leaves holes, so QEM may stop above the triangle budget.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree


def occupancy_mesh(points, voxel=2.5, close=2, blur=1.0, smooth=0, max_res=72):
    P = np.asarray(points)
    sp = float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))
    h = sp * voxel
    if max_res:  # object diagonal from the 1st-99th percentiles, so stray points do not count
        h = max(h, float(np.linalg.norm(np.percentile(P, 99, 0) - np.percentile(P, 1, 0))) / max_res)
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


def flatten_planes(m, angle=15.0, min_frac=0.03, passes=20):
    """Make the object's flat parts (a seat, a backrest, a table top) really flat, so QEM can cover each with a few
    large triangles instead of spending them on the bumps the cloud's noise leaves there.

    The face normals are averaged over their neighbours `passes` times (a wide low-pass, so noise no longer splits a
    flat part); faces whose smoothed normals agree within `angle` are grown into regions; a region covering at least
    `min_frac` of the area, whose faces all face within 2 x `angle` of its mean and lie within 3 edge lengths of one
    plane, is a flat part. Its vertices are moved onto that plane, fading out over a few rings at its border so curved
    parts nearby (legs, rims) are left alone. Vertices more than ~4 edge lengths off the plane (the other side of a
    seat) are never pulled onto it. Connectivity does not change."""
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(m.vertices).copy(); F = np.asarray(m.triangles); nf, nv = len(F), len(V)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a); area = np.linalg.norm(n, axis=1) / 2; n /= np.maximum(2 * area, 1e-30)[:, None]
    ctr = (a + b + c) / 3
    el = np.linalg.norm(b - a, axis=1).mean()
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); fi = np.tile(np.arange(nf), 3)
    o = np.lexsort(e.T[::-1]); e, fi = e[o], fi[o]
    same = (e[1:] == e[:-1]).all(1); f1, f2 = fi[:-1][same], fi[1:][same]  # faces sharing an edge
    A = sps.coo_matrix((np.ones(2 * len(f1)), (np.r_[f1, f2], np.r_[f2, f1])), shape=(nf, nf)).tocsr()
    ns = n.copy()
    for _ in range(passes):
        ns = ns * area[:, None] + A @ (ns * area[:, None])
        ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-30)
    ok = (ns[f1] * ns[f2]).sum(1) > np.cos(np.radians(angle / 2))
    k, lab = connected_components(sps.coo_matrix((np.ones(ok.sum()), (f1[ok], f2[ok])), shape=(nf, nf)), directed=False)
    ra = np.bincount(lab, area, k)
    VF = sps.coo_matrix((np.ones(3 * nf), (F.ravel(), np.repeat(np.arange(nf), 3))), shape=(nv, nf)).tocsr()
    deg = np.asarray(VF.sum(1)).ravel()
    ev = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    L = sps.coo_matrix((np.ones(2 * len(ev)), (np.r_[ev[:, 0], ev[:, 1]], np.r_[ev[:, 1], ev[:, 0]])), shape=(nv, nv)).tocsr()
    L.data[:] = 1; L = sps.diags(1 / np.maximum(np.asarray(L.sum(1)).ravel(), 1)) @ L
    disp = np.zeros_like(V); wsum = np.zeros(nv); found = 0
    for r in np.argsort(-ra):
        if ra[r] < min_frac * area.sum():
            break
        sel = lab == r
        mn = (n[sel] * area[sel, None]).sum(0); mn /= np.linalg.norm(mn)
        sel &= n @ mn > np.cos(np.radians(2 * angle))  # no slow drift round a curved part
        w = area[sel]; p = (ctr[sel] * w[:, None]).sum(0) / w.sum()
        C = ((ctr[sel] - p) * w[:, None]).T @ (ctr[sel] - p); pn = np.linalg.eigh(C)[1][:, 0]
        if np.percentile(np.abs((ctr[sel] - p) @ pn), 90) > 3 * el:
            continue  # curved after all
        found += 1
        wv = (VF @ sel.astype(float)) / np.maximum(deg, 1)
        wv = np.where(wv > 0.99, 1.0, wv)
        for _ in range(5):  # fade out over a few rings past the border
            wv = np.maximum(wv * (wv >= 1), L @ wv)
        dist = (V - p) @ pn
        wv *= np.exp(-(dist / (4 * el)) ** 2)
        disp -= (wv * dist)[:, None] * pn; wsum += wv
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V + disp / np.maximum(wsum, 1)[:, None]), m.triangles)
    out.compute_vertex_normals()
    return out, found


def poisson_mesh(points, cameras=None, depth=8, trim=5.0):
    """Screened Poisson, as the pipeline did before the voxel surface (see the module notes)."""
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
    from pointcloud_to_mesh import reconstruct_with_open3d_given_normals
    P = np.asarray(points)
    sp = float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=10 * sp, max_nn=30))  # radius in point spacings
    pc.orient_normals_consistent_tangent_plane(15)
    if cameras is not None and Path(cameras).is_file():
        import json
        C = np.array([-np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in json.loads(Path(cameras).read_text())])
        N = np.asarray(pc.normals)
        to_cam = C[cKDTree(C).query(P)[1]] - P  # towards the nearest camera
        if np.mean(np.sum(N * to_cam, 1) > 0) < 0.5:
            pc.normals = o3d.utility.Vector3dVector(-N)  # most normals should face a camera
    V, F = reconstruct_with_open3d_given_normals(pc, depth=depth, density_trim_percentile=trim)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    return m


def main():
    ap = argparse.ArgumentParser(description="Closed manifold surface from an object point cloud (occupancy + marching cubes).")
    ap.add_argument("-i", "--input", type=Path, required=True, help="cleaned object cloud (coloured)")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--voxel", type=float, default=2.5, help="voxel size in median point spacings")
    ap.add_argument("--close", type=int, default=2, help="closing iterations (voxels) to bridge gaps")
    ap.add_argument("--blur", type=float, default=1.0, help="Gaussian blur of the occupancy before marching cubes (voxels)")
    ap.add_argument("--max-res", type=float, default=72,
                    help="at most this many voxels across the object's diagonal (0 = no limit)")
    ap.add_argument("--smooth", type=int, default=0,
                    help="Taubin smoothing passes (folds thin sheets such as a seat; off by default)")
    ap.add_argument("--feature-smooth", type=int, default=10,
                    help="bilateral normal filtering passes: evens out bumps from cloud noise, keeps creases (0 = off)")
    ap.add_argument("--surface", choices=["mc", "poisson"], default="mc",
                    help="mc: voxels + marching cubes (default); poisson: screened Poisson, the earlier method")
    ap.add_argument("--cameras", type=Path, help="poisson: cameras.json, to turn normals towards the photos")
    ap.add_argument("--depth", type=int, default=8, help="poisson: octree depth")
    ap.add_argument("--flatten", type=float, default=15,
                    help="flatten flat parts (seat, backrest): normals within this many degrees count as one flat "
                         "part (0 = off)")
    args = ap.parse_args()
    pc = o3d.io.read_point_cloud(str(args.input))
    if args.surface == "poisson":
        m, h = poisson_mesh(pc.points, args.cameras, args.depth), 0.0
    else:
        m, h = occupancy_mesh(np.asarray(pc.points), args.voxel, args.close, args.blur, args.smooth, args.max_res)
    if args.feature_smooth and args.surface == "mc":
        m = bilateral_normal_smooth(m, args.feature_smooth)
    if args.flatten and args.surface == "mc":
        m, k = flatten_planes(m, args.flatten)
        print(f"flattened {k} flat parts")
    if pc.has_colors():
        P, C = np.asarray(pc.points), np.asarray(pc.colors)
        d, i = cKDTree(P).query(np.asarray(m.vertices), k=4)
        w = 1 / np.maximum(d, 1e-12)
        m.vertex_colors = o3d.utility.Vector3dVector((C[i] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), m)
    print(f"saved {args.output}: {len(m.triangles)} triangles, " + (f"voxel {h:.5f}, " if h else "") + f"watertight {m.is_watertight()}, "
          f"manifold {m.is_edge_manifold() and m.is_vertex_manifold()}")


if __name__ == "__main__":
    main()
