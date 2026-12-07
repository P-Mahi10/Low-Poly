"""Give the FLAME head the hair volume seen in the photos.

FLAME is bald: its scalp lies on the skull, while in the photos the hair stands well out from it, and
the head outline is a big part of how a person looks. For every scalp vertex we push it out along its
normal as far as it still lands inside the head (hair, face skin, neck skin or glasses) in every photo
where the face was found: the visual hull of the head silhouettes, measured along the normals.

  masks    MediaPipe's selfie_multiclass segmenter on each head crop (hair / skin / clothes ...);
  poses    the head turned between photos, so each photo gets its own head pose (PnP of the 105
           FLAME landmarks onto MediaPipe's face landmarks in that photo);
  scalp    where the photos show hair: each vertex facing a camera votes hair / not hair from the
           segmentation; the back of the head (no photo of it has a face to pose by) is taken as
           hair from the crown down to the nape; never the face or the ears;
  offset   largest push (up to --max-push of head height) that stays inside every silhouette, then
           smoothed over the mesh so the hair is one smooth shell, not spikes.

Only the outline is constrained, so the hair is as big as the photos allow (a visual hull is always a
little too big where no photo sees the head edge-on); --shrink takes back a share of the push.

  python scripts/hair_volume.py --flame outputs/human_v1/flame_nonrigid_v3.ply --fit outputs/human_v1/flame_head_fit.json \
      --crops outputs/head_crops --cameras outputs/human_v1/cameras.json --images data/input_images \
      -o outputs/human_v1/flame_hair.ply
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_landmarks_3d import MODEL_URL, detect  # noqa: E402
from fit_flame import Flame  # noqa: E402
from merge_head import umeyama  # noqa: E402

SEG_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/"
           "float32/latest/selfie_multiclass_256x256.tflite")
HEAD_CLASSES = (1, 2, 3, 5)  # hair, body skin, face skin, others (glasses); not background or clothes


def head_masks(images, crops, model, scale=3, dilate=2):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(model)), output_category_mask=True))
    out = {}
    for cr in crops:
        full = np.asarray(Image.open(images / cr["source_image"]).convert("RGB"))
        l, t, w, h = cr["left"], cr["top"], cr["width"], cr["height"]
        crop = np.ascontiguousarray(cv2.resize(full[t:t + h, l:l + w], (w * scale, h * scale),
                                               interpolation=cv2.INTER_CUBIC))
        cat = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view().squeeze()
        m = np.isin(cat, HEAD_CLASSES).astype(np.uint8)
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
        out[cr["source_image"]] = (m.astype(bool), cat == 1, l, t, scale)
    seg.close()
    return out


def smooth_on_mesh(val, F, n, iters):
    nb = [[] for _ in range(n)]
    for a, b, c in F:
        nb[a] += [b, c]; nb[b] += [a, c]; nb[c] += [a, b]
    nb = [np.unique(x) for x in nb]
    for _ in range(iters):
        val = np.array([0.5 * val[i] + 0.5 * val[nb[i]].mean() if len(nb[i]) else val[i] for i in range(n)])
    return val


def main() -> None:
    ap = argparse.ArgumentParser(description="Push FLAME's scalp out to the hair outline in the photos.")
    ap.add_argument("--flame", type=Path, required=True, help="FLAME head mesh (fit_flame.py / nonrigid_flame.py)")
    ap.add_argument("--fit", type=Path, required=True, help="fit_flame.py _fit.json (photos, shape)")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--flame-model", type=Path, default=Path("models/flame/flame2023_Open.pkl"))
    ap.add_argument("--embedding", type=Path, default=Path("models/flame/mediapipe_landmark_embedding.npz"))
    ap.add_argument("--landmarker", type=Path, default=Path("models/face_landmarker.task"))
    ap.add_argument("--segmenter", type=Path, default=Path("models/selfie_multiclass_256x256.tflite"))
    ap.add_argument("--max-push", type=float, default=0.06, help="largest push, in FLAME metres (default 6 cm)")
    ap.add_argument("--shrink", type=float, default=0.1, help="share of the push taken back (visual hulls run big)")
    ap.add_argument("--smooth", type=int, default=15, help="smoothing passes over the push")
    args = ap.parse_args()

    for path, url in ((args.landmarker, MODEL_URL), (args.segmenter, SEG_URL)):
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)

    mesh = o3d.io.read_triangle_mesh(str(args.flame))
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices).copy()
    N = np.asarray(mesh.vertex_normals).copy()
    F = np.asarray(mesh.triangles)
    n = len(V)
    fit = json.loads(args.fit.read_text(encoding="utf-8"))

    # FLAME's frame, for the scalp region (template is in metres: x left-right, y up, z forward)
    Tpl = Flame(args.flame_model).v_template.numpy()
    s, _, _ = umeyama(Tpl, V)  # body units per FLAME metre
    emb = np.load(args.embedding)
    lf, lb, li = emb["lmk_face_idx"].astype(int), emb["lmk_b_coords"], emb["landmark_indices"].astype(int)
    Lt = (Tpl[F[lf]] * lb[:, :, None]).sum(1)
    # never the face (around the landmarks, below the brows) or the ears
    brow_y = Lt[:, 1].max()
    ear = (np.abs(Tpl[:, 0]) > 0.068) & (Tpl[:, 1] > -0.07) & (Tpl[:, 1] < 0.03) & (Tpl[:, 2] > -0.07) & (Tpl[:, 2] < -0.015)
    allowed = np.clip(cKDTree(Tpl[ear]).query(Tpl)[0] / 0.015, 0, 1)
    allowed *= np.maximum(np.clip((cKDTree(Lt).query(Tpl)[0] - 0.015) / 0.02, 0, 1), (Tpl[:, 1] > brow_y + 0.01))
    # back of the head, crown to nape: hair unless a photo says otherwise
    back_prior = np.clip((-0.03 - Tpl[:, 2]) / 0.03, 0, 1) * np.clip((Tpl[:, 1] + 0.05) / 0.03, 0, 1)

    cams = {c["image_name"]: c for c in json.loads(args.cameras.read_text(encoding="utf-8"))}
    all_crops = {c["source_image"]: c for c in json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))}
    photos = [p for p in fit["photos"] if p in cams and p in all_crops]
    masks = head_masks(args.images, [all_crops[p] for p in photos], args.segmenter)

    L3 = (V[F[lf]] * lb[:, :, None]).sum(1)
    steps = np.linspace(0, args.max_push * s, 61)
    inside_upto = np.full(n, len(steps) - 1)
    hair_votes, seen = np.zeros(n), np.zeros(n)
    used = 0
    for ph in photos:
        l2 = detect(args.crops, [all_crops[ph]], args.landmarker, 3)[0]
        if l2 is None:
            continue
        K = np.asarray(cams[ph]["K"], float)
        ok, rv, tv = cv2.solvePnP(L3, l2[li], K, None, flags=cv2.SOLVEPNP_EPNP)
        ok, rv, tv = cv2.solvePnP(L3, l2[li], K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
        R = cv2.Rodrigues(rv)[0]
        m, hair, l, t, sc = masks[ph]
        H, W = m.shape
        Xc = V @ R.T + tv.ravel()
        facing = ((N @ R.T) * -Xc / np.linalg.norm(Xc, axis=1, keepdims=True)).sum(1) > 0.3
        uv0 = Xc[:, :2] / Xc[:, 2:3] @ np.diag([K[0, 0], K[1, 1]]) + K[:2, 2]
        p0 = np.round((uv0 - [l, t]) * sc).astype(int)
        ok0 = facing & (p0[:, 0] >= 0) & (p0[:, 0] < W) & (p0[:, 1] >= 0) & (p0[:, 1] < H)
        seen[ok0] += 1
        hair_votes[ok0] += hair[p0[ok0, 1], p0[ok0, 0]]
        for k, step in enumerate(steps):
            X = (V + step * N) @ R.T + tv.ravel()
            uv = X[:, :2] / X[:, 2:3] @ np.diag([K[0, 0], K[1, 1]]) + K[:2, 2]
            px = np.round((uv - [l, t]) * sc).astype(int)
            inframe = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
            ins = np.ones(n, bool)
            ins[inframe] = m[px[inframe, 1], px[inframe, 0]]
            out = ~ins & (inside_upto >= k)
            inside_upto[out] = k - 1
        used += 1
    push = steps[np.clip(inside_upto, 0, None)] * (1 - args.shrink)
    # hair if at least ~half the photos that see the vertex show hair there (hair often lets the
    # background or skin through at its edges, so the raw share is rarely near 1)
    frac = np.clip((np.where(seen > 0, hair_votes / np.maximum(seen, 1), 0) - 0.2) / 0.3, 0, 1)
    scalp = np.where(seen >= 2, frac, np.maximum(frac, back_prior))
    scalp = np.clip(smooth_on_mesh(scalp, F, n, 5) * allowed, 0, 1)
    raw = push.copy()
    push = smooth_on_mesh(push * scalp, F, n, args.smooth)
    print(f"hair: {used} photos, scalp push median {np.median(push[scalp > 0.5]) / s * 100:.1f} cm, "
          f"max {push.max() / s * 100:.1f} cm (FLAME metres)")

    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V + push[:, None] * N), mesh.triangles)
    out.vertex_colors = mesh.vertex_colors
    out.compute_vertex_normals()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), out)
    np.save(args.output.with_suffix(".push.npy"), np.stack([push, raw, scalp]))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
