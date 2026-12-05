"""Crop the head out of every original photo, for a higher-resolution head-only reconstruction.

DUSt3R/MASt3R shrink each photo to 512 px on the long edge, so in a full-body shot the face is only
~45 px wide. Cropping the head first lets the network see it at the photo's full resolution.

No detector is used: the head points of an existing reconstruction (everything above the neck, the
same cut complete_head.py uses) are projected into each photo with cameras.json, and the crop is
their bounding box plus a margin. Crops are 3:4 portrait, which DUSt3R/MASt3R load as 384x512
without cutting anything off (square inputs would be cropped to 4:3).

  python scripts/crop_heads.py -i outputs/human_v1/person_clean.ply --images data/input_images -o outputs/head_crops

Writes the crops (PNG, same stem as the photo), crops.json (crop box, crop intrinsics and the full
photo's pose for each crop), plus <output>_contact_sheet.jpg next to the folder for a quick check.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from complete_head import cut_head  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Crop the head from each photo using an existing reconstruction.")
    ap.add_argument("--input", "-i", type=Path, required=True, help="cleaned person cloud (e.g. person_clean.ply)")
    ap.add_argument("--images", type=Path, required=True, help="folder with the original photos")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--margin", type=float, default=0.35, help="extra space around the head box, as a fraction")
    ap.add_argument("--min-head-px", type=int, default=60, help="skip photos where the head is shorter than this")
    args = ap.parse_args()

    cams = json.loads((args.cameras or args.input.parent / "cameras.json").read_text(encoding="utf-8"))
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in cams], axis=0)
    up /= np.linalg.norm(up)

    pts = np.asarray(o3d.io.read_point_cloud(str(args.input)).points)
    head, _, _, _ = cut_head(pts, up)
    hp = pts[head]
    print(f"head: {len(hp)} points above the neck")

    args.output.mkdir(parents=True, exist_ok=True)
    records, thumbs = [], []
    for c in cams:
        K, R, t = (np.asarray(c[k], float) for k in ("K", "R", "t"))
        img = ImageOps.exif_transpose(Image.open(args.images / c["image_name"])).convert("RGB")
        W, H = img.size
        pc = hp @ R.T + t
        ok = pc[:, 2] > 0
        u = K[0, 0] * pc[ok, 0] / pc[ok, 2] + K[0, 2]
        v = K[1, 1] * pc[ok, 1] / pc[ok, 2] + K[1, 2]
        if len(u) == 0:
            print(f"  skip {c['image_name']}: head not in front of the camera")
            continue
        u0, u1 = np.percentile(u, [1, 99])
        v0, v1 = np.percentile(v, [1, 99])
        bw, bh = u1 - u0, v1 - v0
        if bh < args.min_head_px:
            print(f"  skip {c['image_name']}: head only {bh:.0f}px tall")
            continue
        ch = max(bh, bw * 4 / 3) * (1 + args.margin)
        cw = ch * 3 / 4
        ch, cw = int(round(ch)), int(round(cw))
        if cw > W or ch > H:
            print(f"  skip {c['image_name']}: crop {cw}x{ch} larger than the photo")
            continue
        left = int(round((u0 + u1) / 2 - cw / 2))
        top = int(round((v0 + v1) / 2 - ch / 2))
        cut = (u0 < 0) or (v0 < 0) or (u1 > W) or (v1 > H)
        if cut:
            print(f"  skip {c['image_name']}: head cut off by the frame")
            continue
        left = min(max(left, 0), W - cw)  # slide the box inside the photo
        top = min(max(top, 0), H - ch)
        crop = img.crop((left, top, left + cw, top + ch))
        name = Path(c["image_name"]).stem + ".png"
        crop.save(args.output / name)
        Kc = K.copy()
        Kc[0, 2] -= left
        Kc[1, 2] -= top
        records.append({"image_name": name, "source_image": c["image_name"], "left": left, "top": top,
                        "width": cw, "height": ch, "head_px": float(bh),
                        "K": Kc.tolist(), "R": c["R"], "t": c["t"], "camera_center": c.get("camera_center")})
        thumbs.append(crop.resize((150, 200)))
        print(f"  {c['image_name']}: head {bh:.0f}px tall, crop {cw}x{ch} at ({left},{top})")

    (args.output / "crops.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if thumbs:
        cols = 8
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 150, rows * 200), "white")
        for i, th in enumerate(thumbs):
            sheet.paste(th, ((i % cols) * 150, (i // cols) * 200))
        sheet.save(args.output.parent / f"{args.output.name}_contact_sheet.jpg", quality=90)  # outside the crop folder
    print(f"{len(records)} of {len(cams)} photos cropped into {args.output}")


if __name__ == "__main__":
    main()
