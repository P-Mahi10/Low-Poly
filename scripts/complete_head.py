"""Complete a person's head without ML: align patches, mirror the face, fill gaps from an ellipsoid.

Input: the single-layer person cloud (single_layer.py output, original DUSt3R points) and cameras.json.
Steps (each one prints what it did):
  1. cut out the head: above the narrowest slice between chin and shoulders (the neck)
  2. shift each photo's head patch rigidly (translation only) onto the front-face patch
  3. fit an ellipsoid to the head (robust, aligned to up / face direction / left-right)
  4. mirror across the face's left-right symmetry plane, adding points only where the other side is empty
  5. sample the ellipsoid where nothing real or mirrored is nearby (crown, back of the head)
  6. normals: real points face the photo they came from, filled points face out of the ellipsoid
The body below the neck is passed through untouched. Output PLY has normals; filled points can be
written to a separate file with --save-parts.

  python scripts/complete_head.py -i outputs/human_v1/person_single_layer_v2.ply -o outputs/human_v1/person_head_completed.ply
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from consistency_filter import View, recover_source_views


# --------------------------------------------------------------------------- step 1
def cut_head(pts: np.ndarray, up: np.ndarray, search=(0.03, 0.12), slice_frac=0.01):
    """Head = everything above the narrowest horizontal slice (r90 around the head's vertical axis)
    within `search` (fractions of body height below the top). Returns mask, neck height, axis point."""
    h = pts @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    H = hi - lo
    top = pts[h > hi - 0.05 * H]
    axis = top.mean(axis=0)
    rel = pts - axis
    radial = np.linalg.norm(rel - np.outer(rel @ up, up), axis=1)
    best_f, best_r = None, np.inf
    for f in np.arange(search[0], search[1], slice_frac):
        m = (h < hi - f * H) & (h >= hi - (f + slice_frac) * H)
        if m.sum() < 20:
            continue
        r90 = np.percentile(radial[m], 90)
        if r90 < best_r:
            best_f, best_r = f, r90
    neck_h = hi - (best_f + slice_frac) * H
    return h > neck_h, neck_h, axis, H


# --------------------------------------------------------------------------- steps 2 + 3
def skin_fraction(cols: np.ndarray) -> np.ndarray:
    """Classic RGB skin-tone rule (Kovac et al. 2003), per point. Used only to tell which photo
    shows the face; override with --front-photo."""
    c = cols * 255.0
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return ((r > 95) & (g > 40) & (b > 20) & (c.max(1) - c.min(1) > 15)
            & (np.abs(r - g) > 15) & (r > g) & (r > b))


def ellipsoid_residual(q, c, axes, frame):
    local = (q - c) @ frame.T / axes
    return (np.linalg.norm(local, axis=1) - 1.0) * axes.mean()


def align_and_fit(pts, src, centers, up, anchor, max_shift):
    """Jointly fit one ellipsoid (axes along left / up / face direction) and a translation per photo
    patch (anchor fixed). Each shift is restricted to directions across that photo's line of sight:
    a head that moved between photos shows up as a sideways/vertical offset, while an offset along
    the line of sight cannot be told apart from head size and is left alone."""
    from scipy.optimize import least_squares

    c0 = pts.mean(axis=0)
    fwd = centers[anchor] - c0
    fwd -= up * (fwd @ up)
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    frame = np.stack([left, up, fwd])
    others = [int(k) for k in np.unique(src) if k != anchor and k >= 0]
    sight = {k: (centers[k] - c0) / np.linalg.norm(centers[k] - c0) for k in others}

    def across(k, d):
        return d - sight[k] * (d @ sight[k])

    def unpack(x):
        return x[:3], np.exp(x[3:6]), {k: across(k, x[6 + 3 * j:9 + 3 * j]) for j, k in enumerate(others)}

    def shifted(x):
        _, _, d = unpack(x)
        q = pts.copy()
        for k, dk in d.items():
            q[src == k] += dk
        return q

    def residual(x):
        c, axes, _ = unpack(x)
        return ellipsoid_residual(shifted(x), c, axes, frame)

    x0 = np.r_[c0, np.log(np.std((pts - c0) @ frame.T, axis=0) * 1.6), np.zeros(3 * len(others))]
    scale = float(np.exp(x0[3:6]).mean())
    lb = np.r_[[-np.inf] * 6, [-max_shift * scale] * (3 * len(others))]
    ub = np.r_[[np.inf] * 6, [max_shift * scale] * (3 * len(others))]
    fit = least_squares(residual, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.05 * scale)
    c, axes, shifts = unpack(fit.x)
    return shifted(fit.x), c, axes, frame, shifts


# --------------------------------------------------------------------------- step 4
def reflect(q, n, o):
    """Mirror points across the plane {x : x.n = o} (n unit)."""
    return q - 2.0 * ((q @ n) - o)[:, None] * n[None, :]


def refine_symmetry_plane(q, centre, frame, cap):
    """Start from the plane through the ellipsoid centre with normal = left axis; adjust yaw (about
    up), roll (about forward) and offset so the mirrored head best overlaps the real one (trimmed
    mean nearest-neighbour distance, capped at `cap` so non-overlapping parts don't vote)."""
    from scipy.optimize import minimize

    tree = cKDTree(q)
    left, up, fwd = frame

    def plane(x):
        yaw, roll, off = x
        n = left * np.cos(yaw) + fwd * np.sin(yaw)
        n = n * np.cos(roll) + up * np.sin(roll)
        n /= np.linalg.norm(n)
        return n, centre @ n + off

    def cost(x):
        n, o = plane(x)
        d, _ = tree.query(reflect(q, n, o), distance_upper_bound=cap)
        return float(np.mean(np.minimum(d, cap)))

    best = min(([y, 0.0, 0.0] for y in np.radians(np.arange(-20, 21, 5))), key=cost)
    res = minimize(cost, best, method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-7, "initial_simplex":
                            np.array(best) + np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, cap]])})
    n, o = plane(res.x)
    return n, o, np.degrees(res.x[0]), np.degrees(res.x[1]), cost([0, 0, 0]), res.fun


# --------------------------------------------------------------------------- step 5
def sample_ellipsoid(c, axes, frame, spacing):
    """Roughly even points on the ellipsoid surface (Fibonacci sphere, stretched), with outward normals."""
    a, b, cc = axes
    area = 4 * np.pi * ((a * b) ** 1.6 + (a * cc) ** 1.6 + (b * cc) ** 1.6) ** (1 / 1.6) / 3 ** (1 / 1.6)
    n = int(area / spacing ** 2) + 1
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)
    local = unit * axes
    pts = c + local @ frame
    grad = (local / axes ** 2) @ frame
    return pts, grad / np.linalg.norm(grad, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Head completion: align, mirror, ellipsoid fill, normals.")
    ap.add_argument("--input", "-i", type=Path, required=True)
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (default: next to input)")
    ap.add_argument("--image-size", type=int, default=512, choices=[224, 512])
    ap.add_argument("--save-parts", action="store_true", help="also write head/aligned/mirrored/filled PLYs")
    ap.add_argument("--front-photo", type=str, default=None,
                    help="image name of the photo showing the face (default: the head patch with most skin tone)")
    ap.add_argument("--gap-factor", type=float, default=3.0,
                    help="a spot counts as empty if no point is within this many point spacings (steps 4, 5)")
    ap.add_argument("--max-shift", type=float, default=1.0,
                    help="largest patch shift in step 2, as a fraction of the head's mean semi-axis")
    args = ap.parse_args()

    cams = json.loads((args.cameras or args.input.parent / "cameras.json").read_text(encoding="utf-8"))
    views = [View(c, args.image_size) for c in cams]
    centers = np.array([-v.R.T @ v.t for v in views])
    up = np.mean([v.R.T @ np.array([0.0, -1.0, 0.0]) for v in views], axis=0)
    up /= np.linalg.norm(up)

    pcd = o3d.io.read_point_cloud(str(args.input))
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    src = recover_source_views(pts, views)

    # 1. head
    head, neck_h, axis, H = cut_head(pts, up)
    print(f"[1] head: {int(head.sum())} of {len(pts)} points above the neck "
          f"({(pts[head] @ up).max() - neck_h:.4f} tall = {((pts[head] @ up).max() - neck_h) / H:.1%} of body height)")

    out_dir = args.output.parent
    stem = args.output.stem
    if args.save_parts:
        part = o3d.geometry.PointCloud()
        part.points = o3d.utility.Vector3dVector(pts[head])
        part.colors = o3d.utility.Vector3dVector(cols[head])
        o3d.io.write_point_cloud(str(out_dir / f"{stem}_1_head.ply"), part)

    hp, hc, hs = pts[head], cols[head], src[head]
    # 2 + 3. which photo shows the face, then patch shifts + ellipsoid in one fit
    names = [c.get("image_name", str(i)) for i, c in enumerate(cams)]
    patches = [int(k) for k in np.unique(hs) if k >= 0]
    if args.front_photo:
        anchor = names.index(args.front_photo)
    else:
        skin = skin_fraction(hc)
        frac = {k: float(skin[hs == k].mean()) for k in patches}
        anchor = max(frac, key=frac.get)
        print("[2] skin-tone share per head patch: " + ", ".join(f"{names[k]} {frac[k]:.0%}" for k in patches))
    print(f"[2] face photo (anchor, not moved): {names[anchor]}")
    hp_aligned, ell_c, ell_axes, frame, shifts = align_and_fit(hp, hs, centers, up, anchor, args.max_shift)
    for k, dk in shifts.items():
        print(f"[2] shifted {names[k]} by {np.linalg.norm(dk) / ell_axes.mean():.0%} of head radius "
              f"(left {dk @ frame[0]:+.4f}, up {dk @ frame[1]:+.4f}, forward {dk @ frame[2]:+.4f})")
    print(f"[3] ellipsoid semi-axes left/up/forward: {np.round(ell_axes, 4)}; "
          f"median fit error {np.median(np.abs(ellipsoid_residual(hp_aligned, ell_c, ell_axes, frame))) / ell_axes.mean():.1%} of radius")
    if args.save_parts:
        part = o3d.geometry.PointCloud()
        part.points = o3d.utility.Vector3dVector(hp_aligned)
        part.colors = o3d.utility.Vector3dVector(hc)
        o3d.io.write_point_cloud(str(out_dir / f"{stem}_2_aligned.ply"), part)

    # 4. mirror across the face's symmetry plane, only into empty space
    spacing = float(np.median(cKDTree(hp_aligned).query(hp_aligned, k=2)[0][:, 1]))
    gap = args.gap_factor * spacing
    n_sym, o_sym, yaw, roll, c_before, c_after = refine_symmetry_plane(hp_aligned, ell_c, frame, 4 * gap)
    print(f"[4] symmetry plane turned {yaw:+.1f} deg (yaw) {roll:+.1f} deg (roll) from the ellipsoid's; "
          f"mirror-overlap error {c_before:.5f} -> {c_after:.5f}")
    mirrored = reflect(hp_aligned, n_sym, o_sym)
    mir_mask = cKDTree(hp_aligned).query(mirrored, distance_upper_bound=gap)[0] == np.inf
    mir_p, mir_c = mirrored[mir_mask], hc[mir_mask]
    print(f"[4] mirrored {int(mir_mask.sum())} of {len(hp_aligned)} head points into empty space "
          f"(empty = nothing within {gap:.5f} = {args.gap_factor:g}x point spacing)")
    if args.save_parts:
        part = o3d.geometry.PointCloud()
        part.points = o3d.utility.Vector3dVector(np.vstack([hp_aligned, mir_p]))
        part.colors = o3d.utility.Vector3dVector(np.vstack([hc, mir_c]))
        o3d.io.write_point_cloud(str(out_dir / f"{stem}_4_mirrored.ply"), part)

    # 5. ellipsoid fill: only above the neck, only where nothing real or mirrored is nearby
    have = np.vstack([hp_aligned, mir_p])
    have_c = np.vstack([hc, mir_c])
    ell_p, ell_n = sample_ellipsoid(ell_c, ell_axes, frame, spacing)
    tree = cKDTree(have)
    empty = (tree.query(ell_p, distance_upper_bound=gap)[0] == np.inf) & (ell_p @ up > neck_h)
    fill_p, fill_n = ell_p[empty], ell_n[empty]
    fill_c = have_c[tree.query(fill_p)[1]] if len(fill_p) else np.zeros((0, 3))
    print(f"[5] ellipsoid fill: {len(fill_p)} points added (of {len(ell_p)} sampled above and below the neck); "
          f"colour copied from the nearest real/mirrored point")
    if args.save_parts:
        part = o3d.geometry.PointCloud()
        part.points = o3d.utility.Vector3dVector(np.vstack([have, fill_p]))
        part.colors = o3d.utility.Vector3dVector(np.vstack([have_c, fill_c]))
        o3d.io.write_point_cloud(str(out_dir / f"{stem}_5_filled.ply"), part)
        if len(fill_p):
            part = o3d.geometry.PointCloud()
            part.points = o3d.utility.Vector3dVector(fill_p)
            part.colors = o3d.utility.Vector3dVector(fill_c)
            o3d.io.write_point_cloud(str(out_dir / f"{stem}_5_fill_only.ply"), part)

    # 6. normals. Real points (body and head): local PCA normal, flipped to face the photo the point
    #    came from. Mirrored points: the mirrored normal of their source point. Fill: ellipsoid outward.
    real_p = np.vstack([pts[~head], hp_aligned])
    real_c = np.vstack([cols[~head], hc])
    real_src = np.concatenate([src[~head], hs])
    real = o3d.geometry.PointCloud()
    real.points = o3d.utility.Vector3dVector(real_p)
    real.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=20))
    real_n = np.asarray(real.normals).copy()
    known = real_src >= 0
    to_cam = np.zeros_like(real_p)
    to_cam[known] = centers[real_src[known]] - real_p[known]
    flip = known & ((real_n * to_cam).sum(axis=1) < 0)
    real_n[flip] *= -1
    unknown = ~known
    if unknown.any():  # no source photo: face away from the head/body axis
        rel = real_p[unknown] - axis
        rel -= np.outer(rel @ up, up)
        real_n[unknown] *= np.sign((real_n[unknown] * rel).sum(axis=1))[:, None]
    head_n = real_n[int((~head).sum()):]
    mir_n = head_n[mir_mask] - 2.0 * (head_n[mir_mask] @ n_sym)[:, None] * n_sym[None, :]

    all_p = np.vstack([real_p, mir_p, fill_p])
    all_c = np.vstack([real_c, mir_c, fill_c])
    all_n = np.vstack([real_n, mir_n, fill_n])
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(all_p)
    out.colors = o3d.utility.Vector3dVector(all_c)
    out.normals = o3d.utility.Vector3dVector(all_n)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.output), out)
    print(f"[6] normals set ({int(flip.sum())} flipped to face their photo); saved {args.output}: "
          f"{len(real_p)} real (head shifted), {len(mir_p)} mirrored, {len(fill_p)} ellipsoid-filled points")


if __name__ == "__main__":
    main()
