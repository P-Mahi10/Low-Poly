"""Put a head reconstructed from head crops (crop_heads.py + run_mast3r.py / run_dust3r.py) back
onto the full-body cloud.

The crop run has its own coordinate frame and scale. Each crop was taken by the same physical
camera as its full photo, so:
  1. first guess: similarity transform (scale, rotation, translation) that maps the crop run's
     camera centres onto the full run's camera centres (Umeyama);
  2. keep only crop points near the body's head (drops the room in the crop backgrounds);
  3. refine with ICP (with scale) against the body's head points.
The body's head (above the neck) is then replaced by the aligned crop head.

The crop cameras are moved by the same transform and written with the body cameras to
<output>_cameras.json, so every point keeps a camera it came from and single_layer.py /
complete_head.py work on the result (pass --cameras <output>_cameras.json).

  python scripts/merge_head.py --body outputs/human_v1/person_clean.ply --head outputs/head_mast3r/dust3r_dense.ply
      --crops outputs/head_crops/crops.json -o outputs/human_v1/person_merged.ply
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from complete_head import cut_head  # noqa: E402


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, T with dst ~= s * R @ src + T (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Replace the body's head with a head reconstructed from crops.")
    ap.add_argument("--body", type=Path, required=True, help="full-body cloud (e.g. person_clean.ply)")
    ap.add_argument("--body-cameras", type=Path, default=None, help="default: cameras.json next to --body")
    ap.add_argument("--head", type=Path, required=True, help="dense cloud of the crop run")
    ap.add_argument("--head-cameras", type=Path, default=None, help="default: cameras.json next to --head")
    ap.add_argument("--crops", type=Path, required=True, help="crops.json written by crop_heads.py")
    ap.add_argument("--output", "-o", type=Path, required=True)
    ap.add_argument("--keep-radius", type=float, default=0.15,
                    help="keep crop points within this fraction of the head height from the body's head points")
    ap.add_argument("--icp-iters", type=int, default=60)
    ap.add_argument("--same-frame", action="store_true",
                    help="the head cloud is already in the body's frame (run_dust3r_known_poses.py): skip "
                         "the camera alignment, and skip ICP unless --icp is given")
    ap.add_argument("--icp", action="store_true", help="with --same-frame: still refine with ICP")
    ap.add_argument("--save-head", action="store_true", help="also write the aligned crop head alone")
    args = ap.parse_args()

    body_cams = json.loads((args.body_cameras or args.body.parent / "cameras.json").read_text(encoding="utf-8"))
    head_cams = json.loads((args.head_cameras or args.head.parent / "cameras.json").read_text(encoding="utf-8"))
    crops = {c["image_name"]: c for c in json.loads(args.crops.read_text(encoding="utf-8"))}

    if args.same_frame:
        s, R, T = 1.0, np.eye(3), np.zeros(3)
        print("[1] head cloud already in the body's frame: no camera alignment")
    else:
        src_c, dst_c = [], []
        for hc in head_cams:
            cr = crops.get(hc["image_name"])
            if cr is None or cr.get("camera_center") is None:
                continue
            src_c.append(hc["camera_center"])
            dst_c.append(cr["camera_center"])
        src_c, dst_c = np.asarray(src_c, float), np.asarray(dst_c, float)
        if len(src_c) < 3:
            raise RuntimeError("fewer than 3 crop cameras match crops.json; cannot align")
        s, R, T = umeyama(src_c, dst_c)
        res = np.linalg.norm(s * src_c @ R.T + T - dst_c, axis=1)
        orbit = np.linalg.norm(dst_c - dst_c.mean(0), axis=1).mean()
        print(f"[1] camera centres: {len(src_c)} matched, scale {s:.4f}, "
              f"residual median {np.median(res) / orbit:.1%} / max {res.max() / orbit:.1%} of orbit radius")

    body = o3d.io.read_point_cloud(str(args.body))
    bp, bc = np.asarray(body.points), np.asarray(body.colors)
    up = np.mean([np.asarray(c["R"]).T @ np.array([0.0, -1.0, 0.0]) for c in body_cams], axis=0)
    up /= np.linalg.norm(up)
    head_mask, neck_h, _, _ = cut_head(bp, up)
    bh = bp[head_mask]
    head_height = (bh @ up).max() - neck_h

    hpcd = o3d.io.read_point_cloud(str(args.head))
    hp = np.asarray(hpcd.points) * s @ R.T + T
    hc = np.asarray(hpcd.colors)

    # 2. keep crop points near the body's head (above the neck)
    d, _ = cKDTree(bh).query(hp)
    keep = (d < args.keep_radius * head_height) & (hp @ up > neck_h)
    print(f"[2] crop cloud: {len(hp)} points, {int(keep.sum())} near the body's head")
    if keep.sum() < 100:
        raise RuntimeError("almost no crop points land on the head; the camera alignment failed")

    # 3. ICP with scale against the body's head
    if not args.same_frame or args.icp:
        src = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(hp[keep])
        tgt = o3d.geometry.PointCloud()
        tgt.points = o3d.utility.Vector3dVector(bh)
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, 0.08 * head_height, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=args.icp_iters))
        M = reg.transformation
        s2 = np.cbrt(np.linalg.det(M[:3, :3]))
        shift = np.linalg.norm(M[:3, 3] + (M[:3, :3] - np.eye(3)) @ hp[keep].mean(0))
        print(f"[3] ICP: fitness {reg.fitness:.2f}, rmse {reg.inlier_rmse / head_height:.1%} of head height, "
              f"extra scale {s2:.3f}, moved {shift / head_height:.1%} of head height")
        # re-select after ICP with the full transform, so points the first guess cut off can come back
        A = M[:3, :3] @ (s * R)
        b = M[:3, :3] @ T + M[:3, 3]
        hp = np.asarray(hpcd.points) @ A.T + b
        d, _ = cKDTree(bh).query(hp)
        keep = (d < args.keep_radius * head_height) & (hp @ up > neck_h)
        print(f"    after ICP: {int(keep.sum())} crop points on the head (body head had {len(bh)})")

    else:
        A, b = s * R, T
        print("[3] ICP skipped (same frame)")

    # 4. merged cloud + cameras
    out_p = np.vstack([bp[~head_mask], hp[keep]])
    out_c = np.vstack([bc[~head_mask], hc[keep]])
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(out_p)
    out.colors = o3d.utility.Vector3dVector(out_c)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.output), out)
    if args.save_head:
        h_only = o3d.geometry.PointCloud()
        h_only.points = o3d.utility.Vector3dVector(hp[keep])
        h_only.colors = o3d.utility.Vector3dVector(hc[keep])
        o3d.io.write_point_cloud(str(args.output.with_name(args.output.stem + "_head.ply")), h_only)

    # crop cameras in the body frame: x_body = A x_crop + b  =>  R' = R_c A^-1 * scale, t' = sc*t_c - R' b
    sc = np.cbrt(np.linalg.det(A))
    Rn = A / sc
    moved = []
    for hc_ in head_cams:
        Rc, tc = np.asarray(hc_["R"]), np.asarray(hc_["t"])
        Rb = Rc @ Rn.T
        tb = sc * tc - Rb @ b
        moved.append({**hc_, "image_name": "crop:" + hc_["image_name"], "R": Rb.tolist(), "t": tb.tolist(),
                      "camera_center": (-Rb.T @ tb).tolist()})
    cam_out = args.output.with_name(args.output.stem + "_cameras.json")
    cam_out.write_text(json.dumps(body_cams + moved, indent=2), encoding="utf-8")
    print(f"[4] saved {args.output}: {int((~head_mask).sum())} body + {int(keep.sum())} head points; "
          f"cameras -> {cam_out}")


if __name__ == "__main__":
    main()
