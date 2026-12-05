"""Pictures for the report folder: importance heatmaps (turbo colours, labelled scale) and colour renders.

Views are orthographic, around the subject's vertical axis; "up" is taken from the photo cameras (the mean
of their image-up directions); the first view faces --front if given (a person's facing direction from the
SMPL-X fit), otherwise the first photo's camera.
"""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont


def camera_frame(cameras: Path):
    """Up vector and the direction of the first photo's camera, from cameras.json (OpenCV convention)."""
    cams = json.loads(Path(cameras).read_text(encoding="utf-8"))
    R = np.array([c["R"] for c in cams])
    up = -R[:, 1, :].mean(0)
    up /= np.linalg.norm(up)
    fwd = R[0, 2, :] - up * (R[0, 2, :] @ up)
    return up, -fwd / np.linalg.norm(fwd)


def _render(mesh, colour_fn, centre, ext, up, front, ang, H=560, W=None):
    W = W or H
    side = np.cross(up, front)
    th = np.radians(ang)
    d = -(np.cos(th) * front + np.sin(th) * side)  # ray direction (towards the subject)
    right = np.cross(up, -d)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    ys, xs = np.mgrid[0:H, 0:W]
    u = (xs - W / 2) / (H / 2) * ext
    v = (H / 2 - ys) / (H / 2) * ext
    o = centre - d * ext * 20 + np.outer(u.ravel(), right) + np.outer(v.ravel(), up)
    r = sc.cast_rays(o3d.core.Tensor(np.hstack([o, np.repeat(d[None], len(o), 0)]).astype(np.float32)))
    hit = np.isfinite(r["t_hit"].numpy())
    pid = r["primitive_ids"].numpy().astype(np.int64); pid[~hit] = 0
    uv = r["primitive_uvs"].numpy()
    bw = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    shade = np.abs(r["primitive_normals"].numpy() @ d)
    col = colour_fn(pid, bw) * (0.65 + 0.35 * shade[:, None])
    return (np.where(hit[:, None], col, 1.0).reshape(H, W, 3) * 255).astype(np.uint8)


def _font(size=18):
    for f in ("DejaVuSans.ttf", "arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def views(mesh, colour_fn, cameras, focus=None, focus_radius=None, front=None):
    V = np.asarray(mesh.vertices)
    up, front0 = camera_frame(cameras)
    if front is None:
        front = front0
    else:
        front = np.asarray(front, float) - up * (np.asarray(front, float) @ up); front /= np.linalg.norm(front)
    c = V.mean(0)
    ext = np.ptp(V @ up) * 0.55
    tiles = [_render(mesh, colour_fn, c, ext, up, front, a) for a in (0, 90, 180, 270)]
    if focus is not None:
        tiles.append(_render(mesh, colour_fn, np.asarray(focus), focus_radius, up, front, 0))
    return np.hstack(tiles)


def heatmap(mesh_path, values, cameras, out, title="", focus=None, focus_radius=None, front=None):
    import matplotlib
    cm = matplotlib.colormaps["turbo"]
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    F = np.asarray(mesh.triangles)
    I = np.clip(np.asarray(values, float), 0, 1)
    img = views(mesh, lambda pid, bw: cm((I[F[pid]] * bw).sum(1))[:, :3], cameras, focus, focus_radius, front)
    H = img.shape[0]
    bar = np.full((H, 150, 3), 255, np.uint8)
    for y in range(60, H - 60):
        bar[y, 20:50] = (np.array(cm(1 - (y - 60) / (H - 121))[:3]) * 255).astype(np.uint8)
    im = Image.fromarray(np.hstack([img, bar]))
    d = ImageDraw.Draw(im); f = _font()
    x0 = img.shape[1]
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        d.text((x0 + 58, 60 + (1 - t) * (H - 121) - 10), f"{t:.1f}", fill=(0, 0, 0), font=f)
    d.text((x0 + 10, 20), "importance", fill=(0, 0, 0), font=f)
    d.text((10, 10), title, fill=(0, 0, 0), font=f)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)


def colour_views(mesh_path, cameras, out, title="", focus=None, focus_radius=None, front=None):
    """Vertex-coloured mesh from four sides (and a close-up)."""
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    F = np.asarray(mesh.triangles)
    C = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full((len(mesh.vertices), 3), 0.7)
    img = views(mesh, lambda pid, bw: (C[F[pid]] * bw[:, :, None]).sum(1), cameras, focus, focus_radius, front)
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((10, 10), title, fill=(0, 0, 0), font=_font())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
