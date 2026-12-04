"""Keep one photo's layer per side of the head (or the whole subject), so moved parts stop stacking.

When a person turns their head between photos, DUSt3R places one copy of the face per pose.
consistency_filter.py removes copies that other photos see straight through, but copies that are
only a few centimetres apart survive and stack into a flat, blurred face. This step accepts holes
instead. Inside the region it keeps a few photos only: the best one first (the photo whose points
face it most directly and from closest up, i.e. the sharpest, densest view), then the next best
that is at least --min-separation degrees around the subject from those already kept, and so on.
Where two kept photos overlap, a point is dropped only if a kept photo that faces the spot more
directly really has its own points there, so one layer remains without discarding surface that
only one kept photo saw. Everything outside the region is left untouched.

Input must contain original DUSt3R points (clean_dense_cloud.py --auto writes them by default), and
cameras.json from run_dust3r.py.

  python scripts/single_layer.py -i outputs/human_v1/person_clean.ply -o outputs/human_v1/person_single.ply
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from consistency_filter import View, recover_source_views


def main() -> None:
    ap = argparse.ArgumentParser(description="One photo per side for the head (or whole subject).")
    ap.add_argument("--input", "-i", type=Path, required=True, help="cleaned subject cloud (original points)")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--image-size", type=int, default=512, choices=[224, 512])
    ap.add_argument("--region", choices=["head", "all"], default="head",
                    help="head = top --head-fraction of the subject's height; all = whole subject")
    ap.add_argument("--head-fraction", type=float, default=0.16,
                    help="share of the subject's height counted as head (adult head+neck ~ 0.14-0.17)")
    ap.add_argument("--min-separation", type=float, default=60.0,
                    help="degrees around the subject between kept photos (smaller = more photos, more overlap)")
    ap.add_argument("--overlap-radius", type=float, default=0.025,
                    help="how close (as a fraction of camera distance) another kept photo's points must be "
                         "for a point to count as a duplicate layer")
    args = ap.parse_args()

    cams = json.loads((args.cameras or args.input.parent / "cameras.json").read_text(encoding="utf-8"))
    views = [View(c, args.image_size) for c in cams]
    centers = np.array([-v.R.T @ v.t for v in views])
    up = np.mean([v.R.T @ np.array([0.0, -1.0, 0.0]) for v in views], axis=0)
    up /= np.linalg.norm(up)

    pcd = o3d.io.read_point_cloud(str(args.input))
    pts = np.asarray(pcd.points)
    src = recover_source_views(pts, views)
    if (src < 0).mean() > 0.2:
        raise SystemExit("Could not tell which photo most points came from. Was the input voxel-averaged? "
                         "Re-run clean_dense_cloud.py --auto without --voxel-output.")

    h = pts @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    region = h > hi - args.head_fraction * (hi - lo) if args.region == "head" else np.ones(len(pts), bool)
    region &= src >= 0

    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    normals = np.asarray(pcd.normals).copy()
    to_cam = centers[np.maximum(src, 0)] - pts
    dist = np.linalg.norm(to_cam, axis=1)
    flip = (normals * to_cam).sum(axis=1) < 0
    normals[flip] *= -1  # face the photo the point came from
    quality = (normals * to_cam).sum(axis=1) / dist / dist ** 2  # facing the photo, close up

    # 1. pick photos greedily, best first, each at least --min-separation degrees (around the
    #    subject's vertical axis) from those already picked
    centre = pts[region].mean(axis=0)
    e1 = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(up, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    rel = centers - centre
    az = np.degrees(np.arctan2(rel @ e2, rel @ e1))
    score = np.array([quality[region & (src == k)].sum() for k in range(len(views))])
    chosen = []
    for k in np.argsort(-score):
        if score[k] <= 0:
            break
        if all(abs((az[k] - az[c] + 180) % 360 - 180) >= args.min_separation for c in chosen):
            chosen.append(int(k))
    print("kept photos: " + ", ".join(f"{cams[c].get('image_name', c)} ({az[c]:.0f} deg)" for c in chosen))

    # 2. drop region points from every other photo
    keep = ~(region & ~np.isin(src, chosen))
    # 3. where two kept photos overlap, a surface point is dropped only if a kept photo that faces
    #    that spot MORE directly actually has its own points there (within --overlap-radius).
    #    Assigning by facing alone would hand surfaces to photos that never saw them (out of frame
    #    or hidden), which emptied the side of the face.
    from scipy.spatial import cKDTree

    look_scale = float(np.median(np.linalg.norm(centers - centre, axis=1)))
    radius = args.overlap_radius * look_scale
    trees = {c: cKDTree(pts[region & (src == c)]) for c in chosen if np.any(region & (src == c))}
    for c in chosen:
        sel = np.nonzero(region & keep & (src == c))[0]
        if len(sel) == 0:
            continue
        def facing(k):
            d = centers[k] - pts[sel]
            return (d * normals[sel]).sum(axis=1) / np.linalg.norm(d, axis=1)
        own = facing(c)
        for k in chosen:
            if k == c or k not in trees:
                continue
            better = facing(k) > own
            if not better.any():
                continue
            covered = trees[k].query(pts[sel[better]], distance_upper_bound=radius)[0] < np.inf
            keep[sel[better][covered]] = False
    print(f"region: {int(region.sum())} pts, kept {int((region & keep).sum())} "
          f"(one layer from {len(chosen)} photos)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.output), pcd.select_by_index(np.nonzero(keep)[0]))
    print(f"Saved {args.output} ({int(keep.sum())}/{len(pts)} points)")


if __name__ == "__main__":
    main()
