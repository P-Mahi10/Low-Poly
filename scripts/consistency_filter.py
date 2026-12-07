"""Remove motion ghosts from a DUSt3R cloud by a multi-view majority vote.

Every DUSt3R point comes from one pixel of one photo. If the subject moved (a head turn, arms
dropping), the photos taken in the "wrong" pose put surface where, in most other photos, there is
empty space. This script asks every other photo about each point:

  agree     the photo saw a surface at the same depth
  conflict  the photo saw something FARTHER away along that ray, i.e. it looked straight through
            the point, so the point is in empty space for that photo
  no say    the point is hidden behind what the photo saw, or outside the photo

A point is dropped when conflicts outnumber agreements by more than --max-conflict. Nothing has to
be chosen by hand (no reference frame): the pose most photos agree on wins.

Run it on dust3r_dense.ply (the whole scene, needed as evidence of empty space) before cleaning:

  python scripts/consistency_filter.py -i outputs/human_v1/dust3r_dense.ply -o outputs/human_v1/dust3r_consistent.ply
  python scripts/clean_dense_cloud.py -i outputs/human_v1/dust3r_consistent.ply -o outputs/human_v1/person_clean.ply --auto

The source photo of each point is recovered exactly from cameras.json: a point lands on an integer
pixel only in the photo it came from.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def dust3r_view_geometry(w1: int, h1: int, size: int = 512, patch_size: int = 16):
    """Scale/crop that dust3r.utils.image.load_images applied: (sx, sy, left, top, W, H)."""
    if size == 224:
        long_edge = round(size * max(w1 / h1, h1 / w1))
    else:
        long_edge = size
    s = max(w1, h1)
    w, h = (int(round(x * long_edge / s)) for x in (w1, h1))
    cx, cy = w // 2, h // 2
    if size == 224:
        half = min(cx, cy)
        return w / w1, h / h1, cx - half, cy - half, 2 * half, 2 * half
    hw = ((2 * cx) // patch_size) * patch_size / 2
    hh = ((2 * cy) // patch_size) * patch_size / 2
    if w == h:
        hh = 3 * hw / 4
    return w / w1, h / h1, cx - hw, cy - hh, int(2 * hw), int(2 * hh)


class View:
    def __init__(self, cam: dict, image_size: int):
        self.K = np.asarray(cam["K"], float)
        self.R = np.asarray(cam["R"], float)
        self.t = np.asarray(cam["t"], float)
        self.sx, self.sy, self.left, self.top, self.W, self.H = dust3r_view_geometry(
            int(cam["width"]), int(cam["height"]), image_size)

    def project(self, pts: np.ndarray):
        """Pixel coordinates at DUSt3R resolution (float) and depth."""
        pc = pts @ self.R.T + self.t
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]) * self.sx - self.left
            v = (self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]) * self.sy - self.top
        return u, v, z


def recover_source_views(pts: np.ndarray, views: list, chunk: int = 500_000) -> np.ndarray:
    src = np.full(len(pts), -1, np.int32)
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        best = np.full(len(p), np.inf)
        for k, vw in enumerate(views):
            u, v, z = vw.project(p)
            d = np.hypot(u - np.round(u), v - np.round(v))
            d[~(z > 0)] = np.inf
            better = d < best
            best[better] = d[better]
            src[s:s + chunk][better] = k
        bad = best > 0.05
        src[s:s + chunk][bad] = -1
    return src


def neighbourhood_min_max(depth: np.ndarray):
    """3x3 min and max of a depth map, ignoring empty (inf) pixels."""
    H, W = depth.shape
    pad_min = np.pad(depth, 1, constant_values=np.inf)
    d_for_max = np.where(np.isinf(depth), -np.inf, depth)
    pad_max = np.pad(d_for_max, 1, constant_values=-np.inf)
    dmin = np.full_like(depth, np.inf)
    dmax = np.full_like(depth, -np.inf)
    for dy in range(3):
        for dx in range(3):
            dmin = np.minimum(dmin, pad_min[dy:dy + H, dx:dx + W])
            dmax = np.maximum(dmax, pad_max[dy:dy + H, dx:dx + W])
    return dmin, dmax


def consistency_vote(pts: np.ndarray, src: np.ndarray, views: list, tol: float):
    n = len(pts)
    agree = np.zeros(n, np.int16)
    conflict = np.zeros(n, np.int16)

    # depth map of every photo, from its own points
    depth_maps = []
    for k, vw in enumerate(views):
        sel = np.nonzero(src == k)[0]
        u, v, z = vw.project(pts[sel])
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (ui >= 0) & (ui < vw.W) & (vi >= 0) & (vi < vw.H) & (z > 0)
        d = np.full((vw.H, vw.W), np.inf)
        np.minimum.at(d, (vi[ok], ui[ok]), z[ok])
        depth_maps.append(neighbourhood_min_max(d))

    for k, vw in enumerate(views):
        dmin, dmax = depth_maps[k]
        u, v, z = vw.project(pts)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (src != k) & (z > 0) & (ui >= 0) & (ui < vw.W) & (vi >= 0) & (vi < vw.H)
        idx = np.nonzero(ok)[0]
        lo, hi, zz = dmin[vi[idx], ui[idx]], dmax[vi[idx], ui[idx]], z[idx]
        seen = np.isfinite(lo)
        # agree: some surface within tol of the point's depth in the 3x3 neighbourhood
        ag = seen & (zz >= lo * (1 - tol)) & (zz <= hi * (1 + tol))
        # conflict: the point sits in front of EVERY surface the photo saw around that pixel,
        # so this photo looked straight through it (3x3 min keeps silhouette edges safe)
        cf = seen & (zz < lo * (1 - tol))
        agree[idx[ag]] += 1
        conflict[idx[cf]] += 1
    return agree, conflict


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-view majority vote that removes motion ghosts.")
    ap.add_argument("--input", "-i", type=Path, required=True, help="dust3r_dense.ply (whole scene)")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--image-size", type=int, default=512, choices=[224, 512], help="as used in run_dust3r.py")
    ap.add_argument("--tol", type=float, default=0.03, help="relative depth tolerance (0.03 = 3%%)")
    ap.add_argument("--max-conflict", type=float, default=0.6,
                    help="drop a point when conflicts / (conflicts + agreements) is above this")
    ap.add_argument("--min-conflicts", type=int, default=3,
                    help="never drop a point that fewer than this many photos see through")
    ap.add_argument("--save-removed", action="store_true", help="also write the removed points (debug)")
    args = ap.parse_args()

    cams_path = args.cameras or args.input.parent / "cameras.json"
    cams = json.loads(cams_path.read_text(encoding="utf-8"))
    views = [View(c, args.image_size) for c in cams]

    pcd = o3d.io.read_point_cloud(str(args.input))
    pts = np.asarray(pcd.points)
    print(f"{len(pts)} points, {len(views)} photos")

    src = recover_source_views(pts, views)
    unknown = int((src < 0).sum())
    print(f"source photo recovered for {len(pts) - unknown} points" + (f" ({unknown} unknown, kept)" if unknown else ""))

    agree, conflict = consistency_vote(pts, src, views, args.tol)
    total = agree.astype(int) + conflict
    ratio = np.where(total > 0, conflict / np.maximum(total, 1), 0.0)
    drop = (src >= 0) & (conflict >= args.min_conflicts) & (ratio > args.max_conflict)
    print(f"removed {int(drop.sum())} points ({drop.mean():.1%}) that most other photos see through")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.output), pcd.select_by_index(np.nonzero(~drop)[0]))
    print(f"Saved {args.output}")
    if args.save_removed:
        rem = args.output.with_name(args.output.stem + "_removed.ply")
        o3d.io.write_point_cloud(str(rem), pcd.select_by_index(np.nonzero(drop)[0]))
        print(f"Saved removed points to {rem}")


if __name__ == "__main__":
    main()
