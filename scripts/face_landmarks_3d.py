"""3D face landmarks from the photos: MediaPipe Face Mesh in each head crop, then triangulation
with the cameras of the reconstruction (cameras.json), so the landmarks land in the body's frame.

MediaPipe also guesses landmarks it cannot see (the far side of a face in profile). Those guesses
do not agree between photos, so each landmark is triangulated robustly: every pair of photos
proposes a 3D point, the one that most photos agree with (reprojection error below --max-px in the
original photo) wins, and it is re-solved from the agreeing photos only.

  python scripts/face_landmarks_3d.py --crops outputs/head_crops --cameras outputs/human_v1/cameras.json
      -o outputs/human_v1/face_landmarks.npz

Needs `pip install mediapipe` and the face_landmarker.task model (downloaded to models/ on first
use from Google's MediaPipe model storage).
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
             "float16/latest/face_landmarker.task")


def detect(crop_dir: Path, crops: list, model_path: Path, upscale: int):
    """Per photo: 478x2 landmark pixels in the ORIGINAL photo, or None when no face is found."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

    opts = FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                 running_mode=RunningMode.IMAGE, num_faces=1,
                                 min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    out = []
    with FaceLandmarker.create_from_options(opts) as lm:
        for c in crops:
            img = Image.open(crop_dir / c["image_name"]).convert("RGB")
            big = img.resize((img.width * upscale, img.height * upscale), Image.LANCZOS)
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(big)))
            if not res.face_landmarks:
                out.append(None)
                continue
            p = np.array([[q.x, q.y] for q in res.face_landmarks[0]], float)
            # normalised crop coords -> original photo pixels
            p[:, 0] = c["left"] + p[:, 0] * c["width"]
            p[:, 1] = c["top"] + p[:, 1] * c["height"]
            out.append(p)
    return out


def projection(cam: dict) -> np.ndarray:
    K, R, t = (np.asarray(cam[k], float) for k in ("K", "R", "t"))
    return K @ np.hstack([R, t[:, None]])


def dlt(Ps, uv):
    A = []
    for P, (u, v) in zip(Ps, uv):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    X = np.linalg.svd(np.asarray(A))[2][-1]
    return X[:3] / X[3]


def reproj(P, X, uv):
    x = P @ np.append(X, 1.0)
    return np.hypot(x[0] / x[2] - uv[0], x[1] / x[2] - uv[1]) if x[2] > 0 else np.inf


def robust_point(Ps, uv, max_px):
    n = len(Ps)
    best_in = None
    for i in range(n):
        for j in range(i + 1, n):
            X = dlt([Ps[i], Ps[j]], [uv[i], uv[j]])
            inl = [k for k in range(n) if reproj(Ps[k], X, uv[k]) < max_px]
            if best_in is None or len(inl) > len(best_in):
                best_in = inl
    if best_in is None or len(best_in) < 2:
        return None, []
    X = dlt([Ps[k] for k in best_in], [uv[k] for k in best_in])
    inl = [k for k in range(n) if reproj(Ps[k], X, uv[k]) < max_px]
    if len(inl) >= 2:
        X = dlt([Ps[k] for k in inl], [uv[k] for k in inl])
    return X, inl


def main() -> None:
    ap = argparse.ArgumentParser(description="Triangulate MediaPipe face landmarks with known cameras.")
    ap.add_argument("--crops", type=Path, required=True, help="crop folder from crop_heads.py (with crops.json)")
    ap.add_argument("--cameras", type=Path, required=True, help="cameras.json of the full-photo run")
    ap.add_argument("--output", "-o", type=Path, required=True, help=".npz with the 3D landmarks")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "face_landmarker.task")
    ap.add_argument("--upscale", type=int, default=3, help="enlarge crops before detection")
    ap.add_argument("--max-px", type=float, default=4.0, help="agreement threshold, original photo pixels")
    ap.add_argument("--min-views", type=int, default=3, help="keep landmarks seen consistently in this many photos")
    args = ap.parse_args()

    if not args.model.is_file():
        args.model.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, args.model)

    crops = json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))
    cams = {c["image_name"]: c for c in json.loads(args.cameras.read_text(encoding="utf-8"))}
    crops = [c for c in crops if c["source_image"] in cams]
    lms = detect(args.crops, crops, args.model, args.upscale)
    views = [(projection(cams[c["source_image"]]), p, c["source_image"]) for c, p in zip(crops, lms) if p is not None]
    print(f"face found in {len(views)} of {len(crops)} photos: " + ", ".join(v[2] for v in views))
    if len(views) < 2:
        raise RuntimeError("need the face in at least 2 photos")

    Ps = [v[0] for v in views]
    pts = np.full((478, 3), np.nan)
    nviews = np.zeros(478, int)
    errs = np.full(478, np.nan)
    for k in range(478):
        X, inl = robust_point(Ps, [v[1][k] for v in views], args.max_px)
        if X is None or len(inl) < args.min_views:
            continue
        pts[k] = X
        nviews[k] = len(inl)
        errs[k] = np.median([reproj(Ps[i], X, views[i][1][k]) for i in inl])
    ok = ~np.isnan(pts[:, 0])
    print(f"triangulated {int(ok.sum())} of 478 landmarks (seen consistently in >= {args.min_views} photos); "
          f"median views {np.median(nviews[ok]):.0f}, median reprojection error {np.nanmedian(errs):.2f} px")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, points=pts, valid=ok, n_views=nviews, reproj_px=errs,
             photos=np.array([v[2] for v in views]),
             landmarks_2d=np.stack([v[1] for v in views]))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
