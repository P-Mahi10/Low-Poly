"""Shared helpers for texturing a FLAME head from the photos and scoring how much it looks like the person.

  photos     each photo where MediaPipe finds the face: its camera K, 478 landmarks (photo pixels) and the
             ArcFace-aligned 112x112 face with its identity embedding;
  pose       the head turned between photos, so the mesh gets a pose per photo (PnP of FLAME's 105
             MediaPipe landmarks onto that photo's landmarks);
  texture    per-vertex colour on a midpoint-subdivided mesh, blended from the photos that see each vertex
             (ray-cast visibility) weighted by facing^4;
  score      the mesh rendered straight into a photo's ArcFace-aligned frame and compared with the photo
             (cosine of ArcFace embeddings; same person in two photos is ~0.8 here). For a fair score the
             texture comes from other photos than the ones scored: near-frontal ones texture, the turned
             ones (20 and 50 degrees) are scored, which also tests the shape, since a wrong shape smears
             the frontal texture when seen from the side.

ArcFace: InsightFace's buffalo_l recogniser (w600k_r50.onnx), downloaded to models/arcface/ on first use.
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import scipy.sparse as sp
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_landmarks_3d import detect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARC_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ARC_T = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
FIVE = [468, 473, 1, 61, 291]  # irises, nose tip, mouth corners among MediaPipe's 478


class ArcFace:
    def __init__(self, path: Path = ROOT / "models" / "arcface" / "w600k_r50.onnx"):
        import onnxruntime as ort
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading ArcFace (InsightFace buffalo_l, ~280 MB) to {path.parent}")
            data = urllib.request.urlopen(ARC_URL).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                name = next(n for n in z.namelist() if n.endswith("w600k_r50.onnx"))
                path.write_bytes(z.read(name))
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, imgs):  # N x 112 x 112 x 3 RGB -> N x 512 unit vectors
        x = ((np.asarray(imgs, np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
        e = np.concatenate([self.sess.run(None, {self.sess.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(len(x))])
        return e / np.linalg.norm(e, axis=1, keepdims=True)


class Photo:
    pass


def load_photos(names, crops_dir: Path, cameras: Path, images: Path, landmarker: Path, arc: ArcFace):
    cams = {c["image_name"]: c for c in json.loads(cameras.read_text(encoding="utf-8"))}
    crops = {c["source_image"]: c for c in json.loads((crops_dir / "crops.json").read_text(encoding="utf-8"))}
    out = []
    for n in names:
        if n not in cams or n not in crops:
            continue
        lm = detect(crops_dir, [crops[n]], landmarker, 3)[0]
        if lm is None:
            continue
        p = Photo()
        p.name, p.lm = n, lm
        p.img = np.asarray(Image.open(images / n).convert("RGB"))
        p.K = np.asarray(cams[n]["K"], float)
        p.M = cv2.estimateAffinePartial2D(lm[FIVE], ARC_T)[0]
        p.Minv = cv2.invertAffineTransform(p.M)
        p.e = arc([cv2.warpAffine(p.img, p.M, (112, 112))])[0]
        out.append(p)
    return out


def midpoint_subdivide(F, n, times=1):
    """Fine faces and a sparse W (n_fine x n) with V_fine = W @ V (each pass splits every triangle in 4)."""
    W = sp.identity(n, format="csr")
    for _ in range(times):
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        m = n + np.arange(len(ue))
        m01, m12, m20 = m[inv.ravel()].reshape(3, -1)
        a, b, c = F.T
        F = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1),
                            np.stack([m20, m12, c], 1), np.stack([m01, m12, m20], 1)])
        rows = np.concatenate([np.arange(n), np.repeat(m, 2)])
        cols = np.concatenate([np.arange(n), ue.ravel()])
        vals = np.concatenate([np.ones(n), np.full(2 * len(ue), 0.5)])
        W = sp.csr_matrix((vals, (rows, cols)), shape=(n + len(ue), n)) @ W
        n += len(ue)
    return F, W.tocsr()


def landmark_embedding(path: Path):
    emb = np.load(path)
    return emb["lmk_face_idx"].astype(int), emb["lmk_b_coords"], emb["landmark_indices"].astype(int)


def pose(V, F, photo, emb):
    lf, lb, li = emb
    L3 = (V[F[lf]] * lb[:, :, None]).sum(1)
    ok, rv, tv = cv2.solvePnP(L3, photo.lm[li], photo.K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rv, tv = cv2.solvePnP(L3, photo.lm[li], photo.K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rv)[0], tv.ravel()


def landmark_error(V, F, photos, poses, emb):
    """median over photos of the median landmark reprojection error (pixels)"""
    lf, lb, li = emb
    L3 = (V[F[lf]] * lb[:, :, None]).sum(1)
    errs = []
    for p, (R, t) in zip(photos, poses):
        x = (L3 @ R.T + t) @ p.K.T
        errs.append(np.median(np.linalg.norm(x[:, :2] / x[:, 2:3] - p.lm[li], axis=1)))
    return float(np.median(errs))


def view_angle(V, F, photo, R, t, emb):
    """degrees between the face's forward direction and the direction to the camera"""
    lf, lb, _ = emb
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    fwd = np.asarray(m.vertex_normals)[F[lf]].mean((0, 1))
    L = (V[F[lf]] * lb[:, :, None]).sum(1).mean(0)
    f = R @ (fwd / np.linalg.norm(fwd))
    c = -(R @ L + t)
    return float(np.degrees(np.arccos(np.clip(f @ c / np.linalg.norm(c), -1, 1))))


def _normals(V, F):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    return np.asarray(m.vertex_normals)


def _scene(Vc, F):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc


def _bilinear(img, uv):
    x, y = uv[:, 0], uv[:, 1]
    x0 = np.clip(np.floor(x).astype(int), 0, img.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, img.shape[0] - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    i = img.astype(np.float64)
    return (i[y0, x0] * (1 - fx) * (1 - fy) + i[y0, x0 + 1] * fx * (1 - fy)
            + i[y0 + 1, x0] * (1 - fx) * fy + i[y0 + 1, x0 + 1] * fx * fy)


def texture(Vf, Ff, photos, poses, power=4):
    """Per-vertex colour (0-255) blended from the photos that see each vertex; also returns 'seen'."""
    Nf = _normals(Vf, Ff)
    acc = np.zeros((len(Vf), 3))
    wsum = np.zeros(len(Vf))
    for p, (R, t) in zip(photos, poses):
        Xc = Vf @ R.T + t
        d = np.linalg.norm(Xc, axis=1)
        dirs = Xc / d[:, None]
        facing = -((Nf @ R.T) * dirs).sum(1)
        r = _scene(Xc, Ff).cast_rays(o3d.core.Tensor(np.hstack([np.zeros_like(dirs), dirs]).astype(np.float32)))
        vis = np.abs(r["t_hit"].numpy() - d) < 2e-3 * d
        uv = Xc[:, :2] / Xc[:, 2:3] * [p.K[0, 0], p.K[1, 1]] + p.K[:2, 2]
        inside = (uv[:, 0] > 0) & (uv[:, 1] > 0) & (uv[:, 0] < p.img.shape[1] - 1) & (uv[:, 1] < p.img.shape[0] - 1)
        w = np.where(vis & inside & (facing > 0.2), facing ** power, 0)
        k = w > 0
        acc[k] += w[k, None] * _bilinear(p.img, uv[k])
        wsum += w
    return acc / np.maximum(wsum, 1e-9)[:, None], wsum > 0


def render_aligned(Vf, Ff, col, photo, R, t, S=2, bg=128):
    """The posed, coloured mesh rendered straight into the photo's 112x112 ArcFace-aligned frame."""
    g = (np.arange(112 * S) + 0.5) / S - 0.5
    u, v = np.meshgrid(g, g)
    P = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1) @ photo.Minv.T
    K = photo.K
    d = np.stack([(P[:, 0] - K[0, 2]) / K[0, 0], (P[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(P))], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = _scene(Vf @ R.T + t, Ff).cast_rays(o3d.core.Tensor(np.hstack([np.zeros_like(d), d]).astype(np.float32)))
    hit = np.isfinite(r["t_hit"].numpy())
    pid = r["primitive_ids"].numpy().astype(np.int64)
    pid[~hit] = 0
    uvb = r["primitive_uvs"].numpy()
    b = np.stack([1 - uvb[:, 0] - uvb[:, 1], uvb[:, 0], uvb[:, 1]], 1)
    c = (col[Ff[pid]] * b[:, :, None]).sum(1)
    c[~hit] = bg
    im = c.reshape(112 * S, 112 * S, 3).astype(np.float32)
    return cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)


def split_by_angle(V, F, photos, poses, emb, front=10.0, side=35.0):
    a = [view_angle(V, F, p, R, t, emb) for p, (R, t) in zip(photos, poses)]
    fr = [i for i, x in enumerate(a) if x < front]
    mid = [i for i, x in enumerate(a) if front <= x < side]
    sd = [i for i, x in enumerate(a) if x >= side]
    return fr, mid, sd, a


def score(V, F, photos, poses, arc, train, test, Ff=None, W=None, sub=2):
    """ArcFace likeness of renders on `test` photos, texture from `train` photos (mean cosine)."""
    if Ff is None:
        Ff, W = midpoint_subdivide(F, len(V), sub)
    Vf = W @ V
    col, _ = texture(Vf, Ff, [photos[i] for i in train], [poses[i] for i in train])
    ims = [render_aligned(Vf, Ff, col, photos[i], *poses[i]) for i in test]
    e = arc(ims)
    return float(np.mean([e[j] @ photos[i].e for j, i in enumerate(test)]))
