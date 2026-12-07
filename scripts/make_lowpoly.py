"""Decimate a mesh to a triangle budget with importance-weighted QEM and give every face one colour.

The QEM itself is the C++ `lowpoly` tool in qem/ (build it first, see docs/pipeline.md). With --importance,
each vertex's collapse cost is multiplied by 1 + boost * importance (0-1), so important parts keep more
triangles. Face colours come from --colour-from (a mesh with vertex colours, or a coloured point cloud):
each face takes the mean colour of the source points that lie closest to it, or the colour under its centre
when none do. The result is written flat-shaded (each face its own three vertices), as .ply and .glb.

  python scripts/make_lowpoly.py --mesh body_smplx.ply --colour-from body_smplx_textured.ply \
      --importance importance.npy --faces 2000 -o body_lowpoly_2000.ply
"""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]


def find_lowpoly(explicit=None) -> Path:
    """The built qem/ executable: --qem-exe, $LOWPOLY_EXE, or the usual CMake build locations."""
    cands = [explicit, os.environ.get("LOWPOLY_EXE"),
             ROOT / "qem" / "build" / "Release" / "lowpoly.exe", ROOT / "qem" / "build" / "lowpoly.exe",
             ROOT / "qem" / "build" / "lowpoly", shutil.which("lowpoly")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("QEM executable not found: build qem/ (docs/pipeline.md, 'Build the QEM tool') "
                            "or pass --qem-exe / set LOWPOLY_EXE")


def source_points(path: Path):
    """Points and colours (0-1) of a coloured mesh or point cloud."""
    has_faces = True
    if str(path).lower().endswith(".ply"):
        with open(path, "rb") as f:
            header = f.read(4096).split(b"end_header")[0]
        has_faces = b"element face" in header and b"element face 0" not in header
    if has_faces:
        m = o3d.io.read_triangle_mesh(str(path))
        if len(m.triangles) and m.has_vertex_colors():
            return np.asarray(m.vertices), np.asarray(m.vertex_colors), m
    pc = o3d.io.read_point_cloud(str(path))
    if not pc.has_colors():
        raise ValueError(f"{path} has no colours")
    return np.asarray(pc.points), np.asarray(pc.colors), None


def face_colours(mesh: o3d.geometry.TriangleMesh, src_pts, src_col, src_mesh=None) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    pid = scene.compute_closest_points(o3d.core.Tensor(src_pts.astype(np.float32)))["primitive_ids"].numpy().astype(int)
    nf = len(mesh.triangles)
    s = np.zeros((nf, 3)); c = np.zeros(nf)
    np.add.at(s, pid, src_col); np.add.at(c, pid, 1)
    col = s / np.maximum(c, 1)[:, None]
    empty = np.where(c == 0)[0]
    if len(empty):  # colour under the face centre
        V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        ctr = V[F[empty]].mean(1)
        if src_mesh is not None:
            sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(src_mesh))
            r = sc.compute_closest_points(o3d.core.Tensor(ctr.astype(np.float32)))
            tri = np.asarray(src_mesh.triangles)[r["primitive_ids"].numpy().astype(int)]
            uv = r["primitive_uvs"].numpy()
            bw = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
            col[empty] = (src_col[tri] * bw[:, :, None]).sum(1)
        else:
            from scipy.spatial import cKDTree
            col[empty] = src_col[cKDTree(src_pts).query(ctr)[1]]
    return np.clip(col, 0, 1)


def vertex_colours_from(mesh: o3d.geometry.TriangleMesh, src: Path, k: int = 4) -> o3d.geometry.TriangleMesh:
    """Colour a mesh's vertices from the k nearest points of a coloured cloud (Poisson meshes have none)."""
    from scipy.spatial import cKDTree
    pts, col, _ = source_points(src)
    d, i = cKDTree(pts).query(np.asarray(mesh.vertices), k=k)
    w = 1 / np.maximum(d, 1e-12)
    mesh.vertex_colors = o3d.utility.Vector3dVector((col[i] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True))
    return mesh


def write_flat(V, F, fcol, out: Path) -> list:
    """Flat-shaded export: every face gets its own three vertices in its colour. Writes .ply and .glb."""
    import trimesh
    Vu = V[F].reshape(-1, 3)
    Fu = np.arange(len(Vu)).reshape(-1, 3)
    vc = (np.repeat(fcol, 3, axis=0) * 255).astype(np.uint8)
    tm = trimesh.Trimesh(Vu, Fu, vertex_colors=np.c_[vc, np.full(len(vc), 255, np.uint8)], process=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    tm.export(out.with_suffix(".ply"))
    tm.export(out.with_suffix(".glb"))
    return [out.with_suffix(".ply"), out.with_suffix(".glb")]


def make_lowpoly(mesh: Path, colour_from: Path, out: Path, faces: int, importance=None, boost: float = 10.0,
                 qem_exe=None, log=None) -> list:
    exe = find_lowpoly(qem_exe)
    base = o3d.io.read_triangle_mesh(str(mesh))
    V = np.asarray(base.vertices)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # CGAL only reads clean manifold meshes (Poisson output may not be); importance goes by position, so the
        # clean-up may renumber vertices
        plain = o3d.geometry.TriangleMesh(base.vertices, base.triangles)
        plain.remove_duplicated_vertices(); plain.remove_degenerate_triangles(); plain.remove_duplicated_triangles()
        plain.remove_non_manifold_edges(); plain.remove_unreferenced_vertices()
        cl, n, _ = plain.cluster_connected_triangles()  # drop loose bits under 1% of the triangles
        cl, n = np.asarray(cl), np.asarray(n)
        plain.remove_triangles_by_mask(n[cl] < 0.01 * len(cl)); plain.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(tmp / "in.ply"), plain)
        cmd = [str(exe), str(tmp / "in.ply"), str(tmp / "out.ply"), "--faces", str(faces)]
        if importance is not None:
            I = np.load(importance) if isinstance(importance, (str, Path)) else np.asarray(importance)
            if len(I) != len(V):
                raise ValueError(f"importance has {len(I)} values, mesh has {len(V)} vertices")
            np.savetxt(tmp / "imp.txt", np.c_[V, I], fmt="%.9g")
            cmd += ["--importance", str(tmp / "imp.txt"), "--boost", str(boost)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if log:
            Path(log).write_text(r.stdout + r.stderr, encoding="utf-8")
        if r.returncode:
            raise RuntimeError(f"lowpoly failed:\n{r.stdout}\n{r.stderr}")
        low = o3d.io.read_triangle_mesh(str(tmp / "out.ply"))
        if len(low.triangles) > 1.05 * faces:
            print(f"warning: QEM stopped at {len(low.triangles)} triangles, above the {faces} asked for: the mesh has "
                  "holes or pinched spots it cannot collapse across (log: lowpoly_qem.log)")
    pts, col, src_mesh = source_points(colour_from)
    fcol = face_colours(low, pts, col, src_mesh)
    paths = write_flat(np.asarray(low.vertices), np.asarray(low.triangles), fcol, out)
    print(f"low poly: {len(low.triangles)} triangles -> {paths[0]}")
    return paths


def main():
    ap = argparse.ArgumentParser(description="Importance-weighted QEM to a triangle budget, one colour per face.")
    ap.add_argument("--mesh", type=Path, required=True, help="mesh to decimate")
    ap.add_argument("--colour-from", type=Path, required=True, help="coloured mesh or point cloud")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output .ply (a .glb is written beside it)")
    ap.add_argument("--faces", type=int, default=2000)
    ap.add_argument("--importance", type=Path, help=".npy, one 0-1 value per vertex of --mesh")
    ap.add_argument("--boost", type=float, default=10.0, help="cost multiplier = 1 + boost * importance")
    ap.add_argument("--qem-exe", type=Path)
    args = ap.parse_args()
    make_lowpoly(args.mesh, args.colour_from, args.output, args.faces, args.importance, args.boost, args.qem_exe)


if __name__ == "__main__":
    main()
