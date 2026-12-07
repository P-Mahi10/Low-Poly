"""Clean a dense COLMAP point cloud in 3D without YOLO.

Uses camera positions (when available) to establish the upward axis, fits the
dominant horizontal floor plane via RANSAC on the lower portion of the scene,
removes points on or below the floor, strips floating depth-estimation outliers,
and isolates the largest connected object cluster via DBSCAN while preserving
COLMAP normals and RGB colors.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reconstruction.object_filter import read_sparse_binary


def _estimate_up_axis(pts: np.ndarray, sparse_model_dir: Optional[Path]) -> Optional[np.ndarray]:
    """Estimate scene up-axis pointing from object centroid toward camera centers."""
    if sparse_model_dir is None or not sparse_model_dir.is_dir():
        return None
    if not (sparse_model_dir / "images.bin").is_file():
        return None
    _, images, _ = read_sparse_binary(sparse_model_dir)
    if not images:
        return None
    centers = np.asarray([-img.rotation.T @ img.translation for img in images.values()], dtype=np.float64)
    obj_center = np.median(pts, axis=0)
    up = centers.mean(axis=0) - obj_center
    norm = float(np.linalg.norm(up))
    return up / norm if norm > 0 else None


def clean_dense_point_cloud(
    input_ply: Path,
    output_ply: Path,
    sparse_model_dir: Optional[Path] = None,
    voxel_size: float = 0.0,
    plane_threshold: float = 0.08,
    floor_clearance: float = 0.15,
    outlier_neighbors: int = 20,
    outlier_std_ratio: float = 1.5,
    cluster_eps: float = 0.15,
    cluster_min_points: int = 30,
    seed: int = 42,
) -> Tuple[int, int]:
    """Remove floor plane, outliers, and detached background clusters."""
    o3d.utility.random.seed(seed)
    pcd = o3d.io.read_point_cloud(str(input_ply))
    raw_count = len(pcd.points)
    if raw_count == 0:
        raise ValueError(f"Point cloud is empty: {input_ply}")
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    pts = np.asarray(pcd.points)
    if sparse_model_dir is None:
        candidate = input_ply.parent / "dense" / "sparse"
        if candidate.is_dir():
            sparse_model_dir = candidate

    up = _estimate_up_axis(pts, sparse_model_dir)

    # 1. Fit floor plane (restricted to the lower 45% along `up` when cameras are known).
    if up is not None:
        obj_center = np.median(pts, axis=0)
        heights = (pts - obj_center) @ up
        low_idx = np.where(heights < np.percentile(heights, 45.0))[0]
        fit_pcd = pcd.select_by_index(low_idx)
    else:
        fit_pcd = pcd

    plane_model, _ = fit_pcd.segment_plane(
        distance_threshold=plane_threshold,
        ransac_n=3,
        num_iterations=3000,
    )
    normal = np.asarray(plane_model[:3], dtype=np.float64)
    d = float(plane_model[3])

    if up is not None:
        if float(np.dot(normal, up)) < 0:
            normal, d = -normal, -d
        signed_dist = pts @ normal + d
        # Keep strictly above the floor plane.
        keep_idx = np.where(signed_dist > floor_clearance)[0]
    else:
        signed_dist = pts @ normal + d
        keep_idx = np.where(np.abs(signed_dist) > floor_clearance)[0]

    rest = pcd.select_by_index(keep_idx)

    # 2. Remove floating PatchMatch depth spikes.
    filtered, _ = rest.remove_statistical_outlier(
        nb_neighbors=outlier_neighbors,
        std_ratio=outlier_std_ratio,
    )

    # 3. Isolate the largest connected cluster (the foreground object).
    labels = np.asarray(
        filtered.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points)
    )
    valid_mask = labels >= 0
    if not np.any(valid_mask):
        raise RuntimeError(
            "DBSCAN found no clusters; try increasing --cluster-eps or lowering --cluster-min-points."
        )
    unique_labels, counts = np.unique(labels[valid_mask], return_counts=True)
    largest_label = int(unique_labels[np.argmax(counts)])
    object_idx = np.where(labels == largest_label)[0]
    cleaned = filtered.select_by_index(object_idx)

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_ply), cleaned)
    return raw_count, len(cleaned.points)


def _load_cameras(cameras_json: Optional[Path]) -> Optional[list]:
    if cameras_json is None or not cameras_json.is_file():
        return None
    import json

    cams = json.loads(cameras_json.read_text(encoding="utf-8"))
    out = []
    for c in cams:
        if "R" not in c or "t" not in c:
            continue
        R, t = np.asarray(c["R"], float), np.asarray(c["t"], float)
        out.append((R, t, -R.T @ t))
    return out or None


def _up_from_cameras(cams: list) -> np.ndarray:
    """World 'up' = average of each photo's image-up direction (-y in OpenCV camera axes).

    Works for hand-held photos of a person, where camera centres sit at chest height all
    around the subject and so say nothing about up/down by themselves."""
    up = np.mean([R.T @ np.array([0.0, -1.0, 0.0]) for R, _, _ in cams], axis=0)
    return up / np.linalg.norm(up)


def _look_at_point(cams: list) -> np.ndarray:
    """Least-squares point closest to every camera's optical axis: what the photographer aimed at."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for R, _, C in cams:
        d = R.T @ np.array([0.0, 0.0, 1.0])
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    return np.linalg.lstsq(A, b, rcond=None)[0]


def clean_auto(
    input_ply: Path,
    output_ply: Path,
    cameras_json: Optional[Path] = None,
    voxel_size: float = 0.0,
    remove_planes: bool = True,
    max_planes: int = 6,
    one_sided: float = 0.95,
    outlier_std_ratio: float = 1.0,
    trim_factor: float = 1.0,
    keep_original_points: bool = True,
    seed: int = 42,
) -> Tuple[int, int]:
    """Scale-free cleaning that works on DUSt3R clouds of any size.

    All distances are multiples of the median nearest-neighbour spacing, so there is nothing to
    retune per scene. Background planes (floor, walls) are found as large RANSAC planes with
    almost every off-plane point on ONE side of them. Object surfaces such as a chair seat have
    geometry on both sides (legs below, back above), so they are not removed - this is what the
    legacy mode got wrong on the football chair, where RANSAC locked onto the seat.
    With cameras.json (written by run_dust3r.py) two camera priors are added:
      * the subject is the point every photo is aimed at (look-at point). A plane is only removed
        if that point stays on the kept side, the cloud is trimmed to a sphere around it, and the
        kept cluster is the one nearest to it instead of simply the largest. This is what makes
        cluttered scenes (desks, other people) work, e.g. for a person photographed in a room.
      * world up comes from the photos' own up direction, so a plane facing down (the top face
        of the subject) is never treated as a floor.
    Use --no-planes for clouds that were already isolated with masks.
    """
    o3d.utility.random.seed(seed)
    pcd = o3d.io.read_point_cloud(str(input_ply))
    raw_count = len(pcd.points)
    if raw_count == 0:
        raise ValueError(f"Point cloud is empty: {input_ply}")
    cams = _load_cameras(cameras_json)
    up = look_at = None
    cam_dist = 0.0
    if cams is not None:
        # Trim BEFORE choosing the voxel size, so resolution follows the subject, not the whole
        # room (otherwise a person in a large room gets coarse voxels and loses their feet).
        up = _up_from_cameras(cams)
        look_at = _look_at_point(cams)
        cam_dist = float(np.median([np.linalg.norm(C - look_at) for _, _, C in cams]))
        radius = trim_factor * cam_dist
        raw = np.asarray(pcd.points)
        inside = np.linalg.norm(raw - look_at, axis=1) < radius
        print(f"auto: {len(cams)} cameras, look-at point {np.round(look_at, 4)}, "
              f"median camera distance {cam_dist:.4f}; trimming to radius {radius:.4f} "
              f"({inside.mean():.1%} of points)")
        pcd = pcd.select_by_index(np.nonzero(inside)[0])
    if voxel_size <= 0:
        # Even out DUSt3R's very uneven density (near views are far denser) so that the
        # spacing-relative thresholds below mean the same thing everywhere.
        raw = np.asarray(pcd.points)
        diag = float(np.linalg.norm(np.percentile(raw, 99, axis=0) - np.percentile(raw, 1, axis=0)))
        voxel_size = diag / 700.0
        print(f"auto: voxel size {voxel_size:.6f} (scene diagonal / 700)")
    full = pcd
    pcd, _, traces = full.voxel_down_sample_and_trace(voxel_size, full.get_min_bound() - voxel_size,
                                                       full.get_max_bound() + voxel_size)
    vidx = np.arange(len(pcd.points))  # voxel ids surviving each step, to map back to full-res points
    pts = np.asarray(pcd.points)
    n_pts = len(pts)
    spacing = float(np.median(np.asarray(pcd.compute_nearest_neighbor_distance())))
    plane_thr, clearance, eps = 8 * spacing, 12 * spacing, 6 * spacing
    print(f"auto: spacing={spacing:.6f} plane_thr={plane_thr:.5f} clearance={clearance:.5f} dbscan_eps={eps:.5f}")

    keep = np.ones(n_pts, dtype=bool)
    if remove_planes:
        remaining = np.arange(n_pts)
        for k in range(max_planes):
            sub = pcd.select_by_index(remaining)
            model, inliers = sub.segment_plane(distance_threshold=plane_thr, ransac_n=3, num_iterations=5000)
            if len(inliers) < 0.03 * n_pts:
                break
            normal, d = np.asarray(model[:3], float), float(model[3])
            signed = pts @ normal + d
            # judge one-sidedness only on what is still kept, so that once the floor is gone a
            # seat (legs below, back above) is clearly two-sided
            off = keep & (np.abs(signed) > clearance)
            above = float((signed[off] > 0).mean()) if off.any() else 0.5
            if above < 0.5:
                normal, d, signed, above = -normal, -d, -signed, 1.0 - above
            faces_down = up is not None and float(normal @ up) < -0.5  # top face of the subject
            # the subject must stay on the kept side, well clear of the plane: a flat patch of the
            # subject itself (a person's back, a seat) is never further than ~0.2 camera distances
            subject_kept = look_at is None or float(look_at @ normal + d) > 0.2 * cam_dist
            # with cameras, a level plane well below the subject is the floor even when DUSt3R
            # made it thick or double-layered (which spoils the one-sided test)
            is_floor = up is not None and float(normal @ up) > 0.9
            if (above >= one_sided or is_floor) and not faces_down and subject_kept:
                keep &= signed > clearance
                print(f"  removed background plane {k}: {len(inliers)} inliers, {above:.1%} of scene on one side")
            remaining = np.delete(remaining, inliers)

    rest = pcd.select_by_index(np.nonzero(keep)[0])
    vidx = vidx[np.nonzero(keep)[0]]
    filtered, sor_idx = rest.remove_statistical_outlier(nb_neighbors=30, std_ratio=outlier_std_ratio)
    vidx = vidx[np.asarray(sor_idx)]
    labels = np.asarray(filtered.cluster_dbscan(eps=eps, min_points=20))
    if not np.any(labels >= 0):
        raise RuntimeError("DBSCAN found no clusters.")
    counts = np.bincount(labels[labels >= 0])
    if look_at is None:
        chosen = int(np.argmax(counts))
    else:
        # nearest sizeable cluster to the look-at point (ignore specks under 5% of the largest)
        fpts = np.asarray(filtered.points)
        dist = np.linalg.norm(fpts - look_at, axis=1)
        best = None
        for lab in np.nonzero(counts >= 0.05 * counts.max())[0]:
            dmin = float(dist[labels == lab].min())
            if best is None or dmin < best[0]:
                best = (dmin, int(lab))
        chosen = best[1]
        print(f"auto: kept cluster {chosen} ({counts[chosen]} pts, {best[0]:.4f} from look-at point; "
              f"largest cluster had {counts.max()} pts)")
    vidx = vidx[labels == chosen]
    if keep_original_points:
        # write the original points of the kept voxels (full resolution, original positions;
        # later steps such as single_layer.py can then still tell which photo each point came from)
        orig = np.concatenate([np.asarray(traces[v]) for v in vidx])
        orig = orig[orig >= 0]
        cleaned = full.select_by_index(np.sort(orig))
    else:
        cleaned = filtered.select_by_index(np.nonzero(labels == chosen)[0])

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_ply), cleaned)
    return raw_count, len(cleaned.points)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove floor plane and background clutter from a dense point cloud in 3D."
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input dense PLY")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output cleaned PLY")
    parser.add_argument("--sparse-model", type=Path, default=None, help="Optional COLMAP sparse dir (auto-detects dense/sparse)")
    parser.add_argument("--voxel-size", type=float, default=0.0, help="Optional voxel downsample size before cleaning")
    parser.add_argument("--plane-threshold", type=float, default=0.08, help="RANSAC plane inlier threshold")
    parser.add_argument("--floor-clearance", type=float, default=0.15, help="Height above floor plane to keep")
    parser.add_argument("--outlier-neighbors", type=int, default=20, help="Statistical outlier k-neighbors")
    parser.add_argument("--outlier-std-ratio", type=float, default=1.5, help="Statistical outlier std ratio")
    parser.add_argument("--cluster-eps", type=float, default=0.15, help="DBSCAN neighborhood radius")
    parser.add_argument("--cluster-min-points", type=int, default=30, help="DBSCAN minimum cluster size")
    parser.add_argument("--auto", action="store_true",
                        help="Scale-free mode for DUSt3R clouds: ignores the metric thresholds above")
    parser.add_argument("--cameras", type=Path, default=None,
                        help="cameras.json from run_dust3r.py (auto mode; auto-detected next to the input)")
    parser.add_argument("--no-planes", action="store_true",
                        help="Auto mode: skip background-plane removal (use for mask-isolated clouds)")
    parser.add_argument("--voxel-output", action="store_true",
                        help="Auto mode: write the voxel-averaged cloud instead of the original points")
    args = parser.parse_args()

    if args.auto:
        cams = args.cameras
        if cams is None and (args.input.parent / "cameras.json").is_file():
            cams = args.input.parent / "cameras.json"
        raw_count, clean_count = clean_auto(
            input_ply=args.input,
            output_ply=args.output,
            cameras_json=cams,
            voxel_size=args.voxel_size,
            remove_planes=not args.no_planes,
            keep_original_points=not args.voxel_output,
        )
        pct = 100.0 * clean_count / raw_count if raw_count else 0.0
        print(f"Cleaned cloud: {args.output} ({clean_count}/{raw_count} points retained, {pct:.1f}%)")
        return

    raw_count, clean_count = clean_dense_point_cloud(
        input_ply=args.input,
        output_ply=args.output,
        sparse_model_dir=args.sparse_model,
        voxel_size=args.voxel_size,
        plane_threshold=args.plane_threshold,
        floor_clearance=args.floor_clearance,
        outlier_neighbors=args.outlier_neighbors,
        outlier_std_ratio=args.outlier_std_ratio,
        cluster_eps=args.cluster_eps,
        cluster_min_points=args.cluster_min_points,
    )
    pct = 100.0 * clean_count / raw_count if raw_count else 0.0
    print(f"Cleaned cloud: {args.output} ({clean_count}/{raw_count} points retained, {pct:.1f}%)")


if __name__ == "__main__":
    main()
