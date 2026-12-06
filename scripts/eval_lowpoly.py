"""How far a low-poly mesh is from the full mesh, for comparing decimations fairly.

Metrics (all from the full mesh's vertices, so dense regions are not favoured over sparse ones only by sampling):
  dist_mean, dist_p95   distance to the low-poly surface, both ways averaged, in % of the bounding-box diagonal
  normal_deg            mean angle between each full-mesh vertex normal and the low-poly face it lands on
  silhouette_iou        mean IoU of orthographic silhouettes from 14 directions (sides, top, bottom, diagonals)
  region_<name>         dist_mean restricted to a set of vertices (e.g. face, thin parts), if regions are given

  python scripts/eval_lowpoly.py --full mesh.ply --low a.ply b.ply
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def _scene(m):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    return s


def _dirs():
    d = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    d += [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    d = np.array(d, float)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def silhouettes(m, centre, ext, res=200):
    s = _scene(m)
    out = []
    for d in _dirs():
        a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0]); a /= np.linalg.norm(a)
        b = np.cross(d, a)
        u, v = np.meshgrid(np.linspace(-ext, ext, res), np.linspace(-ext, ext, res))
        o = centre - d * ext * 4 + u.reshape(-1, 1) * a + v.reshape(-1, 1) * b
        r = s.cast_rays(o3d.core.Tensor(np.hstack([o, np.repeat(d[None], len(o), 0)]).astype(np.float32)))
        out.append(np.isfinite(r["t_hit"].numpy()))
    return out


def evaluate(full, low, regions=None):
    Vf = np.asarray(full.vertices); full.compute_vertex_normals(); Nf = np.asarray(full.vertex_normals)
    diag = np.linalg.norm(np.ptp(Vf, 0))
    sl, sf = _scene(low), _scene(full)
    q = o3d.core.Tensor(Vf.astype(np.float32))
    d1 = sl.compute_distance(q).numpy()
    d2 = sf.compute_distance(o3d.core.Tensor(np.asarray(low.vertices).astype(np.float32))).numpy()
    low.compute_triangle_normals()
    pid = sl.compute_closest_points(q)["primitive_ids"].numpy().astype(int)
    cosang = np.abs((Nf * np.asarray(low.triangle_normals)[pid]).sum(1)).clip(0, 1)
    c = Vf.mean(0); ext = np.abs(Vf - c).max() * 1.05
    ious = [(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(silhouettes(full, c, ext), silhouettes(low, c, ext))]
    r = {"triangles": len(low.triangles),
         "dist_mean": float((d1.mean() + d2.mean()) / 2 / diag * 100),
         "dist_p95": float(np.percentile(d1, 95) / diag * 100),
         "normal_deg": float(np.degrees(np.arccos(cosang)).mean()),
         "silhouette_iou": float(np.mean(ious))}
    for k, idx in (regions or {}).items():
        r[f"region_{k}"] = float(d1[idx].mean() / diag * 100)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--low", type=Path, nargs="+", required=True)
    a = ap.parse_args()
    full = o3d.io.read_triangle_mesh(str(a.full))
    for p in a.low:
        print(p.name, json.dumps(evaluate(full, o3d.io.read_triangle_mesh(str(p)))))


if __name__ == "__main__":
    main()
