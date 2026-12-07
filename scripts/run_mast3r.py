"""Dense reconstruction with MASt3R (same outputs as run_dust3r.py, so the rest of the pipeline works).

MASt3R is DUSt3R plus a feature-matching head. Instead of DUSt3R's dense global alignment it uses
sparse global alignment: it matches pixels between photo pairs, solves poses and intrinsics from
those matches (coarse 3D step, then a 2D reprojection refinement), and then densifies every photo's
depth map. Usually sharper and better aligned than DUSt3R on the same photos.

Setup (once):
  git clone --recursive https://github.com/naver/mast3r third_party/mast3r
  pip install roma einops huggingface-hub   # most of its requirements come with dust3r already
The checkpoint (naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric, ~2.7 GB) downloads from
Hugging Face on first use.

  python scripts/run_mast3r.py -i data/input_images -o outputs/human_mast3r --max-views 32 --scene-graph swin-3

Outputs (same names and formats as run_dust3r.py):
  dust3r_dense.ply   confidence-filtered cloud (kept under this name so clean_dense_cloud.py,
                     consistency_filter.py etc. need no change); also copied to mast3r_dense.ply
  cameras.json       K, R, t (world-to-camera) per photo at original image resolution

Every point is unprojected from an integer pixel of its photo, so recover_source_views() in
consistency_filter.py works on these clouds too.

4 GB GPUs: the network runs one pair at a time. --ga-device cpu moves the alignment and
densification to the CPU after the network is unloaded.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MAST3R = ROOT / "third_party" / "mast3r"
# MASt3R ships its own copy of dust3r; put it first so it is not mixed with third_party/dust3r.
sys.path.insert(0, str(MAST3R / "dust3r"))
sys.path.insert(0, str(MAST3R))

from mast3r.cloud_opt.sparse_ga import convert_dust3r_pairs_naming, forward_mast3r, sparse_global_alignment  # noqa: E402

# MASt3R calls scipy.cluster.hierarchy.distance.squareform, which newer SciPy no longer re-exports.
import scipy.cluster.hierarchy as _sch  # noqa: E402
import scipy.spatial.distance as _ssd  # noqa: E402
if not hasattr(_sch, "distance"):
    _sch.distance = _ssd
from mast3r.model import AsymmetricMASt3R  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def sample_image_paths(input_dir: Path, max_views: int) -> list:
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {input_dir}")
    if len(files) > max_views:
        idx = np.linspace(0, len(files) - 1, max_views, dtype=int)
        files = [files[i] for i in idx]
    return [str(p) for p in files]


def resize_and_crop(w1: int, h1: int, size: int, patch_size: int = 16):
    """What dust3r.utils.image.load_images does to a photo: (resized W, H) and crop (left, top)."""
    long_edge = round(size * max(w1 / h1, h1 / w1)) if size == 224 else size
    s = max(w1, h1)
    w, h = (int(round(x * long_edge / s)) for x in (w1, h1))
    cx, cy = w // 2, h // 2
    if size == 224:
        half = min(cx, cy)
        return (w, h), (cx - half, cy - half)
    hw = ((2 * cx) // patch_size) * patch_size / 2
    hh = ((2 * cy) // patch_size) * patch_size / 2
    if w == h:
        hh = 3 * hw / 4
    return (w, h), (cx - hw, cy - hh)


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MASt3R dense reconstruction (sparse global alignment).")
    ap.add_argument("--input", "-i", type=Path, default=ROOT / "data" / "input_images")
    ap.add_argument("--output", "-o", type=Path, default=ROOT / "outputs" / "mast3r_run")
    ap.add_argument("--max-views", type=int, default=32, help="Number of evenly sampled photos")
    ap.add_argument("--image-size", type=int, default=512, choices=[224, 512])
    ap.add_argument("--model-name", type=str, default="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric")
    ap.add_argument("--scene-graph", type=str, default="swin-3",
                    help="Pair graph, as in run_dust3r.py (swin-N wraps around a full orbit)")
    ap.add_argument("--min-conf-thr", type=float, default=1.5,
                    help="Confidence threshold for dense points (MASt3R demo default 1.5)")
    ap.add_argument("--lr1", type=float, default=0.07, help="coarse alignment learning rate")
    ap.add_argument("--niter1", type=int, default=300, help="coarse alignment iterations")
    ap.add_argument("--lr2", type=float, default=0.01, help="refinement learning rate")
    ap.add_argument("--niter2", type=int, default=300, help="refinement iterations (0 = coarse only)")
    ap.add_argument("--optim-level", choices=["coarse", "refine", "refine+depth"], default="refine+depth")
    ap.add_argument("--matching-conf-thr", type=float, default=0.0)
    ap.add_argument("--shared-intrinsics", action="store_true",
                    help="one focal length for all photos (only if all were taken with the same zoom/crop)")
    ap.add_argument("--no-clean-depth", action="store_true", help="skip MASt3R's depth-map cleanup")
    ap.add_argument("--ga-device", type=str, default=None,
                    help="device for alignment + densification (e.g. cpu if a 4 GB GPU runs out of memory)")
    ap.add_argument("--keep-cache", action="store_true", help="keep the per-pair cache folder")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ga_device = args.ga_device or device
    print(f"Using device: {device} (alignment on {ga_device})")

    filelist = sample_image_paths(args.input, args.max_views)
    paths = [Path(f) for f in filelist]
    print(f"Sampled {len(filelist)} views from {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / "cache"
    cache_dir.mkdir(exist_ok=True)

    images = load_images(filelist, size=args.image_size)
    pairs = make_pairs(images, scene_graph=args.scene_graph, prefilter=None, symmetrize=True)
    print(f"{len(pairs)} pairs")

    # 1. network + matching, one pair at a time, results cached on disk
    model = AsymmetricMASt3R.from_pretrained(args.model_name).to(device)
    model.eval()
    with torch.no_grad():
        forward_mast3r(convert_dust3r_pairs_naming(filelist, [tuple(p) for p in pairs]), model,
                       cache_path=str(cache_dir), subsample=8, desc_conf="desc_conf", device=device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. sparse global alignment from the cached matches (model=None: nothing is recomputed)
    print("Running sparse global alignment...")
    niter2 = 0 if args.optim_level == "coarse" else args.niter2
    scene = sparse_global_alignment(filelist, pairs, str(cache_dir), None,
                                    lr1=args.lr1, niter1=args.niter1, lr2=args.lr2, niter2=niter2,
                                    device=ga_device, opt_depth="depth" in args.optim_level,
                                    shared_intrinsics=args.shared_intrinsics,
                                    matching_conf_thr=args.matching_conf_thr)

    # 3. dense points
    pts3d, _, confs = scene.get_dense_pts3d(clean_depth=not args.no_clean_depth)
    imgs = scene.imgs
    pts_all, cols_all = [], []
    for p, c, im in zip(pts3d, confs, imgs):
        m = to_np(c).ravel() > args.min_conf_thr
        pts_all.append(to_np(p).reshape(-1, 3)[m])
        cols_all.append(np.asarray(im).reshape(-1, 3)[m])
    pts = np.concatenate(pts_all).astype(np.float64)
    cols = np.clip(np.concatenate(cols_all), 0, 1).astype(np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    out_ply = args.output / "dust3r_dense.ply"
    o3d.io.write_point_cloud(str(out_ply), pcd)
    shutil.copyfile(out_ply, args.output / "mast3r_dense.ply")
    print(f"Saved MASt3R point cloud: {out_ply} ({len(pts)} points)")

    # 4. cameras.json at original resolution (same format as run_dust3r.py)
    c2w = to_np(scene.get_im_poses()).astype(np.float64)
    w2c = np.linalg.inv(c2w)
    K = np.stack([to_np(k) for k in scene.intrinsics]).astype(np.float64)
    cams = []
    for v, p in enumerate(paths):
        w1, h1 = ImageOps.exif_transpose(Image.open(p)).size
        (w, h), (l, t) = resize_and_crop(w1, h1, args.image_size)
        sx, sy = w / w1, h / h1
        Ko = np.array([[K[v, 0, 0] / sx, 0, (K[v, 0, 2] + l) / sx],
                       [0, K[v, 1, 1] / sy, (K[v, 1, 2] + t) / sy],
                       [0, 0, 1]])
        cams.append({"image_name": p.name, "width": w1, "height": h1, "K": Ko.tolist(),
                     "R": w2c[v, :3, :3].tolist(), "t": w2c[v, :3, 3].tolist(),
                     "camera_center": c2w[v, :3, 3].tolist()})
    (args.output / "cameras.json").write_text(json.dumps(cams, indent=2), encoding="utf-8")
    print(f"Saved cameras: {args.output / 'cameras.json'}")

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
