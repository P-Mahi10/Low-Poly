"""Run DUSt3R multi-view dense reconstruction on a directory of images.

Designed to fit within 4 GB VRAM (e.g. GTX 1650 Ti) by sampling keyframes,
using batch_size=1, and a sliding-window pair graph.

Object isolation (optional, works for any subject including people):
  * --mask-dir DIR   use existing foreground masks (e.g. CO3D ``masks/``), matched by file stem.
  * --auto-mask      segment every view with the local YOLO-seg model (models/yolo11n-seg.pt).
                     Use --mask-class person / chair / ... to pick the class; otherwise the
                     largest, most central instance is used.
Every DUSt3R point comes from one pixel of one view, so points whose pixel falls outside that
view's mask are dropped. Views whose mask is missing or near-empty (--min-mask-coverage) still
help alignment but contribute no points. Masks are opt-in: without --mask-dir/--auto-mask the
script behaves as before (use clean_dense_cloud.py on dust3r_dense.ply). With --mask-vote > 0, a
point must also project inside that fraction of the other views' masks (off by default).

Outputs in --output:
  dust3r_dense.ply      confidence-filtered cloud (unchanged behaviour)
  dust3r_object.ply     mask-filtered cloud (only when masks are used)
  cameras.json          K, R, t (world-to-camera, OpenCV) per view at ORIGINAL image resolution
  masks/                the per-view masks actually used, at DUSt3R resolution
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "dust3r"))
sys.path.insert(0, str(ROOT))

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.device import to_numpy  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}  # what dust3r's load_images accepts
MASK_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def sample_image_paths(input_dir: Path, max_views: int) -> list[str]:
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {input_dir}")
    if len(files) > max_views:
        idx = np.linspace(0, len(files) - 1, max_views, dtype=int)
        files = [files[i] for i in idx]
    return [str(p) for p in files]


# --------------------------------------------------------------------------- geometry helpers
def dust3r_resize_and_crop(w1: int, h1: int, size: int, patch_size: int = 16) -> Tuple[Tuple[int, int], Tuple[float, float, float, float]]:
    """Replicate dust3r.utils.image.load_images: returns (resized W,H) and crop box (l, t, r, b)."""
    long_edge = round(size * max(w1 / h1, h1 / w1)) if size == 224 else size
    s = max(w1, h1)
    w, h = (int(round(x * long_edge / s)) for x in (w1, h1))
    cx, cy = w // 2, h // 2
    if size == 224:
        half = min(cx, cy)
        return (w, h), (cx - half, cy - half, cx + half, cy + half)
    halfw = ((2 * cx) // patch_size) * patch_size / 2
    halfh = ((2 * cy) // patch_size) * patch_size / 2
    if w == h:
        halfh = 3 * halfw / 4
    return (w, h), (cx - halfw, cy - halfh, cx + halfw, cy + halfh)


def mask_to_dust3r(mask: np.ndarray, size: int, expected_hw: Tuple[int, int]) -> np.ndarray:
    """Resize + crop a full-resolution boolean mask exactly like the RGB image was."""
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    (w, h), box = dust3r_resize_and_crop(img.width, img.height, size)
    img = img.resize((w, h), Image.BILINEAR).crop(box)
    out = np.asarray(img) >= 128
    if out.shape != tuple(expected_hw):
        raise ValueError(f"Mask shape {out.shape} does not match DUSt3R view {expected_hw}")
    return out


def erode(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    import cv2
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel) > 0


# --------------------------------------------------------------------------- mask sources
def load_mask_file(mask_dir: Path, image_path: Path) -> Optional[np.ndarray]:
    stem = image_path.stem
    for cand in [mask_dir / f"{stem}{e}" for e in MASK_EXTS] + [mask_dir / f"{stem}_mask{e}" for e in MASK_EXTS]:
        if cand.is_file():
            m = ImageOps.exif_transpose(Image.open(cand)).convert("L")
            return np.asarray(m) >= 128
    return None


def yolo_masks(image_paths: List[Path], model_path: Path, mask_class: Optional[str], conf: float) -> Dict[str, Optional[np.ndarray]]:
    """Pick one instance per view: requested class, else largest*most-central instance."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    class_id = None
    if mask_class is not None:
        hits = [k for k, v in names.items() if str(v).lower() == mask_class.lower()]
        if not hits:
            raise ValueError(f"Class '{mask_class}' not in YOLO model. Available: {sorted(names.values())}")
        class_id = hits[0]

    out: Dict[str, Optional[np.ndarray]] = {}
    locked = class_id
    for p in image_paths:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        res = model.predict(rgb[..., ::-1], conf=conf, retina_masks=True, verbose=False)[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            out[p.name] = None
            continue
        cls = res.boxes.cls.cpu().numpy().astype(int)
        raw = res.masks.data.cpu().numpy() > 0.5
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:raw.shape[1], 0:raw.shape[2]]
        best, best_score = None, -1.0
        for i in range(len(cls)):
            if locked is not None and cls[i] != locked:
                continue
            area = raw[i].sum()
            if area == 0:
                continue
            cy, cx = yy[raw[i]].mean() / raw.shape[1], xx[raw[i]].mean() / raw.shape[2]
            centrality = 1.0 - min(1.0, 2.0 * np.hypot(cx - 0.5, cy - 0.5))
            score = area * (0.25 + centrality)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            out[p.name] = None
            continue
        if locked is None:
            locked = int(cls[best])  # keep the same class across views once chosen
            print(f"Auto-mask locked onto class '{names[locked]}'")
        m = raw[best]
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) >= 128
        out[p.name] = m
    return out


# --------------------------------------------------------------------------- mask voting
def multiview_vote(pts: np.ndarray, src_view: np.ndarray, K: np.ndarray, w2c: np.ndarray,
                   masks: List[Optional[np.ndarray]], min_frac: float, chunk: int = 400_000) -> np.ndarray:
    """Keep points that land inside >= min_frac of the masks of other views that see them."""
    inside = np.zeros(len(pts), np.int32)
    seen = np.zeros(len(pts), np.int32)
    for v, m in enumerate(masks):
        if m is None:
            continue
        H, W = m.shape
        for s in range(0, len(pts), chunk):
            p = pts[s:s + chunk]
            pc = p @ w2c[v, :3, :3].T + w2c[v, :3, 3]
            z = pc[:, 2]
            ok = z > 1e-6
            u = np.full(len(p), -1, np.int64)
            r = np.full(len(p), -1, np.int64)
            u[ok] = np.round(K[v, 0, 0] * pc[ok, 0] / z[ok] + K[v, 0, 2]).astype(np.int64)
            r[ok] = np.round(K[v, 1, 1] * pc[ok, 1] / z[ok] + K[v, 1, 2]).astype(np.int64)
            ok &= (u >= 0) & (u < W) & (r >= 0) & (r < H)
            ok &= src_view[s:s + chunk] != v
            idx = np.nonzero(ok)[0]
            seen[s + idx] += 1
            inside[s + idx] += m[r[idx], u[idx]]
    frac = np.where(seen > 0, inside / np.maximum(seen, 1), 1.0)
    return frac >= min_frac


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0).astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DUSt3R dense reconstruction.")
    parser.add_argument("--input", "-i", type=Path, default=ROOT / "data" / "input_images")
    parser.add_argument("--output", "-o", type=Path, default=ROOT / "outputs" / "dust3r_chair")
    parser.add_argument("--max-views", type=int, default=16, help="Number of evenly sampled keyframes")
    parser.add_argument("--image-size", type=int, default=512, choices=[224, 512])
    parser.add_argument("--niter", type=int, default=200, help="Global alignment iterations")
    parser.add_argument("--min-conf-thr", type=float, default=2.5, help="Confidence threshold")
    parser.add_argument("--model-name", type=str, default="naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt")
    parser.add_argument("--scene-graph", type=str, default="swin-4",
                        help="Pair graph. swin-N links each view to N neighbours and wraps around (full orbit). "
                             "Use swin-N-noncyclic for captures that do not circle the subject; lower N (swin-3) "
                             "if global alignment runs out of GPU memory with many views.")
    parser.add_argument("--ga-device", type=str, default=None,
                        help="Device for global alignment only (e.g. 'cpu' if 24+ views OOM on a 4 GB GPU).")
    # --- masking
    parser.add_argument("--mask-dir", type=Path, default=None, help="Folder of foreground masks named like the images")
    parser.add_argument("--auto-mask", action="store_true", help="Segment the subject in every view with YOLO-seg")
    parser.add_argument("--mask-class", type=str, default=None, help="YOLO class to keep, e.g. person or chair")
    parser.add_argument("--yolo-model", type=Path, default=ROOT / "models" / "yolo11n-seg.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--mask-erode", type=int, default=2, help="Erode masks by N pixels (DUSt3R res) to drop edge bleeding")
    parser.add_argument("--mask-vote", type=float, default=0.0,
                        help="Optional cross-view check: fraction of other views whose mask must contain a "
                             "point (0 = off, the default). Try 0.5 only with reliable masks.")
    parser.add_argument("--min-mask-coverage", type=float, default=0.03,
                        help="Masks covering less of the image than this are treated as broken and ignored")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ga_device = args.ga_device or device
    print(f"Using device: {device} (global alignment on {ga_device})")

    filelist = sample_image_paths(args.input, args.max_views)
    paths = [Path(f) for f in filelist]
    print(f"Sampled {len(filelist)} views from {args.input}")

    # Masks are computed before the model loads so YOLO and DUSt3R never share VRAM.
    full_masks: Optional[Dict[str, Optional[np.ndarray]]] = None
    if args.mask_dir is not None:
        full_masks = {p.name: load_mask_file(args.mask_dir, p) for p in paths}
    elif args.auto_mask:
        print(f"Segmenting {len(paths)} views with {args.yolo_model.name} ...")
        full_masks = yolo_masks(paths, args.yolo_model, args.mask_class, args.yolo_conf)
        if device == "cuda":
            torch.cuda.empty_cache()
    if full_masks is not None:
        broken = [k for k, v in full_masks.items() if v is not None and v.mean() < args.min_mask_coverage]
        for k in broken:
            full_masks[k] = None  # e.g. blank CO3D masks: never let them vote points away
        if broken:
            print(f"Ignoring {len(broken)} near-empty masks (< {args.min_mask_coverage:.0%} of the image): {', '.join(broken)}")
        missing = [k for k, v in full_masks.items() if v is None]
        print(f"Masks: {len(full_masks) - len(missing)}/{len(full_masks)} views" +
              (f" (no usable mask for: {', '.join(missing)}; these views help alignment but add no points)" if missing else ""))
        if len(missing) == len(full_masks):
            raise RuntimeError("No masks found or detected; check --mask-dir / --mask-class.")

    model = AsymmetricCroCo3DStereo.from_pretrained(args.model_name).to(device)
    model.eval()

    images = load_images(filelist, size=args.image_size)
    pairs = make_pairs(images, scene_graph=args.scene_graph, prefilter=None, symmetrize=True)
    print(f"Running inference on {len(pairs)} pairs...")

    # NOTE: dust3r's inference() disables autocast internally, so this runs in fp32.
    output = inference(pairs, model, device, batch_size=1, verbose=True)

    # Free model weights before global alignment to save VRAM on 4 GB GPUs
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Running global alignment...")
    scene = global_aligner(output, device=ga_device, mode=GlobalAlignerMode.PointCloudOptimizer)
    loss = scene.compute_global_alignment(init="mst", niter=args.niter, schedule="cosine", lr=0.01)
    print(f"Final alignment loss: {float(loss):.6f}")

    scene = scene.clean_pointcloud()
    imgs = to_numpy(scene.imgs)
    pts3d = to_numpy(scene.get_pts3d())
    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(args.min_conf_thr)))
    conf_masks = to_numpy(scene.get_masks())
    c2w = to_numpy(scene.get_im_poses()).astype(np.float64)
    w2c = np.linalg.inv(c2w)
    K = to_numpy(scene.get_intrinsics()).astype(np.float64)

    args.output.mkdir(parents=True, exist_ok=True)

    pts = np.concatenate([p[m] for p, m in zip(pts3d, conf_masks)], axis=0).reshape(-1, 3)
    cols = np.concatenate([im[m] for im, m in zip(imgs, conf_masks)], axis=0).reshape(-1, 3)
    out_ply = args.output / "dust3r_dense.ply"
    write_ply(out_ply, pts, cols)
    print(f"Saved DUSt3R point cloud: {out_ply} ({len(pts)} points)")

    # ---- cameras.json at original resolution (importance/io_utils.load_cameras_from_json format)
    cams = []
    for v, p in enumerate(paths):
        w1, h1 = ImageOps.exif_transpose(Image.open(p)).size
        (w, h), (l, t, _, _) = dust3r_resize_and_crop(w1, h1, args.image_size)
        sx, sy = w / w1, h / h1
        Ko = np.array([[K[v, 0, 0] / sx, 0, (K[v, 0, 2] + l) / sx],
                       [0, K[v, 1, 1] / sy, (K[v, 1, 2] + t) / sy],
                       [0, 0, 1]])
        cams.append({"image_name": p.name, "width": w1, "height": h1, "K": Ko.tolist(),
                     "R": w2c[v, :3, :3].tolist(), "t": w2c[v, :3, 3].tolist(),
                     "camera_center": c2w[v, :3, 3].tolist()})
    (args.output / "cameras.json").write_text(json.dumps(cams, indent=2), encoding="utf-8")
    print(f"Saved cameras: {args.output / 'cameras.json'}")

    if full_masks is None:
        return

    # ---- mask filtering
    mask_dir_out = args.output / "masks"
    mask_dir_out.mkdir(exist_ok=True)
    view_masks: List[Optional[np.ndarray]] = []
    for v, p in enumerate(paths):
        fm = full_masks.get(p.name)
        if fm is None:
            view_masks.append(None)
            continue
        w1, h1 = ImageOps.exif_transpose(Image.open(p)).size
        if fm.shape != (h1, w1):  # e.g. CO3D masks are a few pixels smaller than the frames
            fm = np.asarray(Image.fromarray(fm.astype(np.uint8) * 255).resize((w1, h1), Image.BILINEAR)) >= 128
        m = erode(mask_to_dust3r(fm, args.image_size, pts3d[v].shape[:2]), args.mask_erode)
        view_masks.append(m)
        Image.fromarray(m.astype(np.uint8) * 255).save(mask_dir_out / f"{p.stem}.png")

    sel_pts, sel_cols, sel_src = [], [], []
    for v, (p3, im, cm) in enumerate(zip(pts3d, imgs, conf_masks)):
        if view_masks[v] is None:
            continue
        m = cm & view_masks[v]
        sel_pts.append(p3[m].reshape(-1, 3))
        sel_cols.append(im[m].reshape(-1, 3))
        sel_src.append(np.full(int(m.sum()), v, np.int32))
    obj_pts = np.concatenate(sel_pts)
    obj_cols = np.concatenate(sel_cols)
    src = np.concatenate(sel_src)
    n_single = len(obj_pts)
    if args.mask_vote > 0:
        keep = multiview_vote(obj_pts, src, K, w2c, view_masks, args.mask_vote)
        obj_pts, obj_cols = obj_pts[keep], obj_cols[keep]
    obj_ply = args.output / "dust3r_object.ply"
    write_ply(obj_ply, obj_pts, obj_cols)
    print(f"Saved masked object cloud: {obj_ply} ({len(obj_pts)} points; "
          f"{n_single} after per-view masks, {len(obj_pts)} after multi-view vote)")


if __name__ == "__main__":
    main()
