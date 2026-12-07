"""make_lowpoly.py: face colours, flat export, and (when the qem/ tool is built) importance-weighted decimation."""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_lowpoly as ml  # noqa: E402


def _sphere(colour_top=(1, 0, 0), colour_bottom=(0, 0, 1)):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=30)
    V = np.asarray(m.vertices)
    m.vertex_colors = o3d.utility.Vector3dVector(np.where(V[:, 2:3] > 0, colour_top, colour_bottom))
    return m


def test_face_colours_follow_the_source():
    src = _sphere()
    low = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=6)
    col = ml.face_colours(low, np.asarray(src.vertices), np.asarray(src.vertex_colors), src)
    ctr = np.asarray(low.vertices)[np.asarray(low.triangles)].mean(1)
    top, bottom = ctr[:, 2] > 0.3, ctr[:, 2] < -0.3
    assert np.all(col[top, 0] > 0.9) and np.all(col[bottom, 2] > 0.9)


def test_write_flat_gives_one_colour_per_face(tmp_path):
    import trimesh
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    F = np.array([[0, 1, 2], [1, 3, 2]])
    paths = ml.write_flat(V, F, np.array([[1, 0, 0], [0, 1, 0.0]]), tmp_path / "x.ply")
    assert all(p.exists() for p in paths)
    m = trimesh.load(paths[0], process=False)
    assert len(m.vertices) == 6 and len(m.faces) == 2
    vc = m.visual.vertex_colors[:, :3]
    assert (vc[:3] == [255, 0, 0]).all() and (vc[3:] == [0, 255, 0]).all()


def test_importance_keeps_triangles_where_it_is_high(tmp_path):
    try:
        exe = ml.find_lowpoly()
    except FileNotFoundError:
        pytest.skip("qem/ lowpoly tool not built")
    src = _sphere()
    o3d.io.write_triangle_mesh(str(tmp_path / "s.ply"), src)
    I = (np.asarray(src.vertices)[:, 2] > 0.5).astype(float)  # the top cap matters
    paths = ml.make_lowpoly(tmp_path / "s.ply", tmp_path / "s.ply", tmp_path / "low", 200, I, 50.0, exe)
    low = o3d.io.read_triangle_mesh(str(paths[0]))
    ctr = np.asarray(low.vertices)[np.asarray(low.triangles)].mean(1)
    assert (ctr[:, 2] > 0.5).sum() > (ctr[:, 2] < -0.5).sum()
