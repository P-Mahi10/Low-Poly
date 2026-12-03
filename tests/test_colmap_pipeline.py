import json
import struct
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from reconstruction.colmap_pipeline import (
    ReconstructionError,
    _colmap_invocation,
    _quaternion_to_rotation,
    _select_sparse_model,
    build_feature_command,
    build_matcher_command,
    build_patch_match_command,
    build_stereo_fusion_command,
    discover_images,
    export_cameras,
    ply_vertex_count,
    resolve_colmap,
    run_colmap,
    run_reconstruction,
)


def _image(path: Path) -> None:
    assert cv2.imwrite(str(path), np.full((8, 8, 3), 127, dtype=np.uint8))


def test_discover_images_accepts_supported_files_and_reports_skips(tmp_path):
    _image(tmp_path / "camera_b.JPG")
    _image(tmp_path / "camera_a.png")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "broken.jpeg").write_text("not an image", encoding="utf-8")

    result = discover_images(tmp_path)

    assert {path.name for path in result.images} == {"camera_b.JPG", "camera_a.png"}
    assert [path.name for path in result.unreadable] == ["broken.jpeg"]
    assert [path.name for path in result.ignored] == ["notes.txt"]


def test_discover_images_requires_two_readable_images(tmp_path):
    _image(tmp_path / "only.jpg")
    with pytest.raises(ReconstructionError, match="At least two readable"):
        discover_images(tmp_path)


def test_colmap_executable_detection_accepts_explicit_file(tmp_path):
    executable = tmp_path / "colmap.exe"
    executable.write_text("placeholder", encoding="utf-8")
    assert resolve_colmap(str(executable)) == str(executable)


def test_command_construction():
    database, images = Path("db.sqlite"), Path("photos")
    image_list = Path("images.txt")
    command = build_feature_command("colmap", database, images, True, image_list)
    assert command[command.index("--ImageReader.single_camera") + 1] == "1"
    assert command[-2:] == ["--image_list_path", str(image_list)]
    assert build_matcher_command("colmap", database, "exhaustive")[1] == "exhaustive_matcher"
    assert build_matcher_command("colmap", database, "sequential")[1] == "sequential_matcher"
    assert "--PatchMatchStereo.geom_consistency" in build_patch_match_command("colmap", Path("dense"), 1600, 0, True)
    assert "geometric" in build_stereo_fusion_command("colmap", Path("dense"), Path("dense/fused.ply"), 1600, True)


def test_subprocess_failure_is_actionable():
    def failed_runner(*_args, **_kwargs):
        return SimpleNamespace(returncode=7, stderr="matching failed", stdout="")

    with pytest.raises(ReconstructionError, match="feature matching failed"):
        run_colmap(["colmap", "exhaustive_matcher"], "feature matching", failed_runner)


def test_camera_export_preserves_colmap_world_to_camera_convention(tmp_path):
    (tmp_path / "cameras.txt").write_text(
        "# Camera list\n1 PINHOLE 640 480 500 510 320 240\n", encoding="utf-8"
    )
    (tmp_path / "images.txt").write_text(
        "# Image list\n1 1 0 0 0 1 2 3 1 image.jpg\n\n", encoding="utf-8"
    )
    output = tmp_path / "cameras.json"

    exported = export_cameras(tmp_path, output)

    assert exported[0]["image_name"] == "image.jpg"
    assert exported[0]["K"] == [[500.0, 0.0, 320.0], [0.0, 510.0, 240.0], [0.0, 0.0, 1.0]]
    assert exported[0]["t"] == [1.0, 2.0, 3.0]
    assert exported[0]["camera_center"] == [-1.0, -2.0, -3.0]
    assert json.loads(output.read_text(encoding="utf-8")) == exported
    assert np.allclose(_quaternion_to_rotation([1, 0, 0, 0]), np.eye(3))


def test_ply_validation_rejects_missing_or_empty_point_cloud(tmp_path):
    invalid = tmp_path / "invalid.ply"
    invalid.write_text("not ply", encoding="ascii")
    with pytest.raises(ReconstructionError, match="Invalid PLY"):
        ply_vertex_count(invalid)

    empty = tmp_path / "empty.ply"
    empty.write_text("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n", encoding="ascii")
    with pytest.raises(ReconstructionError, match="contains no points"):
        ply_vertex_count(empty)


def _write_valid_ply(path: Path, count: int = 2) -> None:
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex " + str(count)
        + "\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
        + "\n".join("0 0 0" for _ in range(count)), encoding="ascii"
    )


def _reconstruction_runner(output_dir: Path, fail_text: bool = False, omit_ply: bool = False):
    calls = []

    def runner(command, **_kwargs):
        calls.append(command)
        stage = command[1]
        if stage == "feature_extractor":
            (output_dir / "database.db").write_bytes(b"db")
        elif stage == "mapper":
            model = output_dir / "sparse" / "0"
            model.mkdir(parents=True)
            with (model / "cameras.bin").open("wb") as file:
                file.write(struct.pack("<QIiQQddd", 1, 1, 0, 8, 8, 2.0, 4.0, 4.0))
            with (model / "images.bin").open("wb") as file:
                file.write(struct.pack("<Q", 1))
                file.write(struct.pack("<IdddddddI", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
                file.write(b"a.jpg\0")
                file.write(struct.pack("<Q", 0))
            with (model / "points3D.bin").open("wb") as file:
                file.write(struct.pack("<Q", 1))
                file.write(struct.pack("<QdddBBBdQII", 1, 0.0, 0.0, 1.0, 1, 2, 3, 0.1, 1, 1, 0))
        elif stage == "model_converter":
            output_type = command[command.index("--output_type") + 1]
            destination = Path(command[command.index("--output_path") + 1])
            if output_type == "TXT" and fail_text:
                return SimpleNamespace(returncode=3221226505, stderr="", stdout="")
            if output_type == "PLY" and not omit_ply:
                destination.parent.mkdir(parents=True, exist_ok=True)
                _write_valid_ply(destination)
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    return runner, calls


def test_sparse_only_exports_ply_without_text_or_dense_steps(tmp_path):
    input_dir, output_dir = tmp_path / "photos", tmp_path / "output"
    input_dir.mkdir()
    _image(input_dir / "a.jpg")
    _image(input_dir / "b.jpg")
    executable = tmp_path / "colmap.exe"
    executable.write_text("placeholder", encoding="utf-8")
    runner, calls = _reconstruction_runner(output_dir)

    result = run_reconstruction(input_dir, output_dir, str(executable), run_dense=False, runner=runner)

    assert result.sparse_point_cloud == output_dir / "sparse_point_cloud.ply"
    assert ply_vertex_count(result.sparse_point_cloud) == 2
    assert result.cameras_json is None
    assert result.report["metadata_export"] == "skipped"
    assert result.report["mapping_succeeded"] is True
    assert result.report["sparse_ply_export_succeeded"] is True
    assert result.report["registered_images"] == 1
    assert result.report["reconstructed_cameras"] == 1
    stages = [command[1] for command in calls]
    assert stages == ["feature_extractor", "exhaustive_matcher", "mapper", "model_converter"]
    assert calls[-1][calls[-1].index("--output_path") + 1] == str(output_dir / "sparse_point_cloud.ply")


def test_sparse_ply_survives_optional_txt_export_failure(tmp_path):
    input_dir, output_dir = tmp_path / "photos", tmp_path / "output"
    input_dir.mkdir()
    _image(input_dir / "a.jpg")
    _image(input_dir / "b.jpg")
    executable = tmp_path / "colmap.exe"
    executable.write_text("placeholder", encoding="utf-8")
    runner, _ = _reconstruction_runner(output_dir, fail_text=True)

    result = run_reconstruction(input_dir, output_dir, str(executable), run_dense=False,
                                export_metadata=True, runner=runner)

    assert result.report["sparse_succeeded"] is True
    assert result.sparse_point_cloud.exists()
    assert result.report["metadata_export"] == "warning"
    assert "text export failed" in result.report["metadata_warning"]


def test_missing_sparse_ply_is_reported(tmp_path):
    input_dir, output_dir = tmp_path / "photos", tmp_path / "output"
    input_dir.mkdir()
    _image(input_dir / "a.jpg")
    _image(input_dir / "b.jpg")
    executable = tmp_path / "colmap.exe"
    executable.write_text("placeholder", encoding="utf-8")
    output_dir.mkdir()
    stale = output_dir / "sparse_point_cloud.ply"
    _write_valid_ply(stale)
    runner, _ = _reconstruction_runner(output_dir, omit_ply=True)

    with pytest.raises(ReconstructionError, match="without expected output file"):
        run_reconstruction(input_dir, output_dir, str(executable), run_dense=False,
                           object_filter=True, runner=runner)
    assert not stale.exists()
    report = json.loads((output_dir / "reconstruction_report.json").read_text(encoding="utf-8"))
    assert report["sparse_succeeded"] is False
    assert report["object_filter"]["status"] == "skipped"
    assert "Sparse reconstruction did not complete" in report["object_filter"]["reason"]


def test_select_sparse_model_requires_complete_binary_model(tmp_path):
    incomplete = tmp_path / "0"
    incomplete.mkdir()
    (incomplete / "points3D.bin").write_bytes(b"x")
    complete = tmp_path / "1"
    complete.mkdir()
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        (complete / name).write_bytes(b"model")

    assert _select_sparse_model(tmp_path) == complete


def test_windows_batch_colmap_is_invoked_through_cmd(tmp_path):
    batch = tmp_path / "COLMAP.bat"
    batch.write_text("@echo off", encoding="utf-8")
    invocation = _colmap_invocation([str(batch), "mapper", "--database_path", "db.sqlite"])
    assert invocation[1:4] == ["/d", "/s", "/c"]
    assert "COLMAP.bat" in invocation[-1]


def test_dense_stages_run_in_order_and_report_outputs(tmp_path):
    input_dir, output_dir = tmp_path / "photos", tmp_path / "output"
    input_dir.mkdir(); _image(input_dir / "a.jpg"); _image(input_dir / "b.jpg")
    executable = tmp_path / "colmap.exe"; executable.write_text("placeholder", encoding="utf-8")
    base_runner, calls = _reconstruction_runner(output_dir)

    def dense_runner(command, **kwargs):
        stage = command[1]
        if stage == "image_undistorter":
            (output_dir / "dense" / "images").mkdir(parents=True)
            _image(output_dir / "dense" / "images" / "a.jpg")
        elif stage == "patch_match_stereo":
            for name in ("depth_maps", "normal_maps"):
                directory = output_dir / "dense" / "stereo" / name
                directory.mkdir(parents=True); (directory / "a.jpg.bin").write_bytes(b"map")
        elif stage == "stereo_fusion":
            _write_valid_ply(Path(command[command.index("--output_path") + 1]))
        return base_runner(command, **kwargs)

    result = run_reconstruction(input_dir, output_dir, str(executable), run_dense=True,
                                export_metadata=False, runner=dense_runner)

    assert result.report["dense_succeeded"] is True
    assert result.report["dense_points"] == 2
    stages = [command[1] for command in calls]
    assert stages[-3:] == ["image_undistorter", "patch_match_stereo", "stereo_fusion"]
