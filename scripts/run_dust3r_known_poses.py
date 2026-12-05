"""DUSt3R on head crops with the camera poses and intrinsics locked to a previous full-photo run.

Run directly on head crops, DUSt3R/MASt3R rebuild the head but cannot work out where each crop's
camera was (each crop sees too little). Here the poses come from the full-photo run instead: every
crop was taken by the same camera as its photo, so its pose is known, and its intrinsics are the
photo's shifted by the crop offset (crops.json from crop_heads.py has both). The global alignment
then only solves depth, and the result is already in the body's frame (no merge alignment needed).

  python scripts/run_dust3r_known_poses.py -i outputs/head_crops -o outputs/head_dust3r_posed

Writes dust3r_dense.ply (in the body's frame), cameras.json (one entry per crop, for the 384x512
copies in _inputs/). Use merge_head.py --same-frame to swap it in for the body's head.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "dust3r"))

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.device import to_numpy  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402


def resize_and_crop(w1: int, h1: int, size: int = 512, patch_size: int = 16):
    """What load_images does at size 512: scale factors and crop offset."""
    s = max(w1, h1)
    w, h = (int(round(x * size / s)) for x in (w1, h1))
    cx, cy = w // 2, h // 2
    hw = ((2 * cx) // patch_size) * patch_size / 2
    hh = ((2 * cy) // patch_size) * patch_size / 2
    if w == h:
        hh = 3 * hw / 4
    return w / w1, h / h1, cx - hw, cy - hh


def main() -> None:
    ap = argparse.ArgumentParser(description="DUSt3R on head crops with poses locked to the full-photo run.")
    ap.add_argument("--input", "-i", type=Path, required=True, help="crop folder (with crops.json)")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--crops", type=Path, default=None, help="default: crops.json in the crop folder")
    ap.add_argument("--model-name", type=str, default="naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt")
    ap.add_argument("--scene-graph", type=str, default="swin-3")
    ap.add_argument("--niter", type=int, default=200, help="alignment iterations (poses fixed, so fewer are needed)")
    ap.add_argument("--min-conf-thr", type=float, default=1.5)
    ap.add_argument("--ga-device", type=str, default=None, help="e.g. cpu if alignment runs out of GPU memory")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ga_device = args.ga_device or device
    crops = json.loads((args.crops or args.input / "crops.json").read_text(encoding="utf-8"))
    crops = [c for c in crops if (args.input / c["image_name"]).is_file()]
    # Crops differ slightly in aspect ratio, so DUSt3R would load some at 368x512 and some at 384x512,
    # which its known-pose initialisation cannot handle. Resize every crop to exactly 384x512 first
    # and scale its intrinsics to match.
    from PIL import Image
    tmp = args.output / "_inputs"
    tmp.mkdir(parents=True, exist_ok=True)
    filelist = []
    for c in crops:
        img = Image.open(args.input / c["image_name"]).convert("RGB")
        fx, fy = 384 / img.width, 512 / img.height
        img.resize((384, 512), Image.LANCZOS).save(tmp / c["image_name"])
        K = np.asarray(c["K"], float)
        K[0] *= fx
        K[1] *= fy
        c.update(K=K.tolist(), width=384, height=512)
        filelist.append(str(tmp / c["image_name"]))
    print(f"{len(filelist)} crops with known cameras; device {device} (alignment on {ga_device})")

    model = AsymmetricCroCo3DStereo.from_pretrained(args.model_name).to(device)
    model.eval()
    images = load_images(filelist, size=512)
    pairs = make_pairs(images, scene_graph=args.scene_graph, prefilter=None, symmetrize=True)
    print(f"Running inference on {len(pairs)} pairs...")
    output = inference(pairs, model, device, batch_size=1, verbose=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # known cameras at DUSt3R resolution
    poses, focals, pps = [], [], []
    for c in crops:
        sx, sy, left, top = resize_and_crop(int(c["width"]), int(c["height"]))
        K = np.asarray(c["K"], float)
        focals.append(float((K[0, 0] * sx + K[1, 1] * sy) / 2))
        pps.append(np.array([K[0, 2] * sx - left, K[1, 2] * sy - top], np.float32))
        w2c = np.eye(4)
        w2c[:3, :3] = np.asarray(c["R"], float)
        w2c[:3, 3] = np.asarray(c["t"], float)
        poses.append(np.linalg.inv(w2c).astype(np.float32))
        # note: a crop's principal point can lie outside the crop (the photo centre is elsewhere)

    scene = global_aligner(output, device=ga_device, mode=GlobalAlignerMode.PointCloudOptimizer,
                           optimize_pp=True)  # pp must be optimisable to be presettable; preset then freezes it
    scene.preset_pose([torch.tensor(p) for p in poses])
    scene.preset_focal(focals)
    scene.preset_principal_point([torch.tensor(p) for p in pps])
    print("Running global alignment (poses, focals and principal points fixed)...")
    loss = scene.compute_global_alignment(init="known_poses", niter=args.niter, schedule="cosine", lr=0.01)
    print(f"Final alignment loss: {float(loss):.6f}")

    scene = scene.clean_pointcloud()
    imgs = to_numpy(scene.imgs)
    pts3d = to_numpy(scene.get_pts3d())
    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(args.min_conf_thr)))
    masks = to_numpy(scene.get_masks())
    pts = np.concatenate([p[m] for p, m in zip(pts3d, masks)]).reshape(-1, 3)
    cols = np.concatenate([i[m] for i, m in zip(imgs, masks)]).reshape(-1, 3)

    args.output.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1).astype(np.float64))
    o3d.io.write_point_cloud(str(args.output / "dust3r_dense.ply"), pcd)
    cams = [{"image_name": c["image_name"], "width": c["width"], "height": c["height"], "K": c["K"],
             "R": c["R"], "t": c["t"], "camera_center": c.get("camera_center")} for c in crops]
    (args.output / "cameras.json").write_text(json.dumps(cams, indent=2), encoding="utf-8")
    # how far the solved poses moved from the fixed ones (should be ~0)
    drift = max(float(np.abs(to_numpy(scene.get_im_poses())[k] - poses[k]).max()) for k in range(len(poses)))
    print(f"Saved {args.output / 'dust3r_dense.ply'} ({len(pts)} points, body frame); max pose drift {drift:.2e}")


if __name__ == "__main__":
    main()
