"""Optional Open3D point-cloud inspection for COLMAP exports."""

import argparse
from pathlib import Path

from reconstruction.colmap_pipeline import ReconstructionError, ply_vertex_count


def visualize_point_cloud(path: Path) -> int:
    """Open a color-preserving Open3D viewer and return the point count."""
    path = Path(path)
    count = ply_vertex_count(path)
    try:
        import open3d as o3d
    except ImportError as error:
        raise ReconstructionError(
            "Open3D is required for visualization. Install it with "
            ".venv\\Scripts\\python.exe -m pip install open3d."
        ) from error
    cloud = o3d.io.read_point_cloud(str(path))
    if cloud.is_empty():
        raise ReconstructionError(f"Open3D could not load points from {path}.")
    print(f"Viewing {count} RGB point(s): {path}")
    o3d.visualization.draw_geometries([cloud], window_name=path.name)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a COLMAP sparse or dense PLY point cloud.")
    parser.add_argument("point_cloud", type=Path)
    args = parser.parse_args()
    try:
        visualize_point_cloud(args.point_cloud)
    except ReconstructionError as error:
        parser.exit(2, f"Visualization failed: {error}\n")


if __name__ == "__main__":
    main()
