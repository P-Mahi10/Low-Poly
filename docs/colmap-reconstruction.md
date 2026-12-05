# COLMAP Reconstruction

The original point-cloud route, kept as an alternative. `run_pipeline.py` (see [pipeline.md](pipeline.md)) uses DUSt3R instead; COLMAP is run on its own with `python -m reconstruction.colmap_pipeline`, and its dense cloud can be cleaned with `scripts/clean_dense_cloud.py` (see [dust3r-reconstruction.md](dust3r-reconstruction.md)).

## Requirements

COLMAP is an external application, not a Python package dependency. Install a
Windows build of COLMAP, then either add `colmap.exe` to `PATH`, set
`COLMAP_EXECUTABLE`, or pass an executable path with `--colmap`.

```powershell
$env:COLMAP_EXECUTABLE = 'C:\Program Files\COLMAP\COLMAP.bat'
python -m reconstruction.colmap_pipeline --input data\input_images
```

## Input photographs

The default input directory is `data/input_images/`. Place at least two
readable JPG, JPEG, PNG, or TIFF files in it. Image filenames are not used as
capture-order assumptions. COLMAP estimates intrinsics and distortion, so no
camera metadata, masks, depth maps, or dataset annotations are required.

The command reports ignored files, unreadable supported files, and insufficient
input images before it begins COLMAP processing. For reliable results, use many
views with sharp imagery, consistent exposure, static geometry, and 60–80%
overlap between neighboring viewpoints.

## Commands

Default sparse + dense reconstruction:

```powershell
python -m reconstruction.colmap_pipeline --input data\my_object --output outputs\reconstruction
```

Sparse only:

```powershell
python -m reconstruction.colmap_pipeline --input data\my_object --sparse-only
```

Sparse plus dense PatchMatch reconstruction:

```powershell
python -m reconstruction.colmap_pipeline --input data\my_object --output outputs\reconstruction `
  --colmap "D:\colmap-x64-windows-cuda\COLMAP.bat" --dense
```

Dense defaults target a 4 GB GTX 1650 Ti: GPU index `0`, maximum image size
`1600`, and geometric consistency enabled. Override them with
`--dense-use-gpu`, `--dense-max-image-size`, or
`--no-dense-geom-consistency` when needed.

Ordered capture sequence with a shared camera model:

```powershell
python -m reconstruction.colmap_pipeline `
  --input data\my_object `
  --matcher sequential `
  --single-camera
```

`exhaustive` matching is the default and is appropriate for small unordered
object-capture folders. `sequential` matching can miss valid pairs if files are
not genuinely ordered.

## Workflow

```text
photograph folder
  → feature_extractor
  → exhaustive_matcher or sequential_matcher
  → mapper (SfM and bundle adjustment)
  → sparse PLY validation
  → optional camera metadata export
  → image_undistorter
  → patch_match_stereo
  → stereo_fusion
  → dense PLY
```

The binary sparse model is converted directly to PLY immediately after mapping.
TXT conversion and `cameras.json` are optional metadata outputs: a TXT-export
failure records a warning but never invalidates a successfully validated sparse
PLY. `--sparse-only` skips those optional conversions entirely. If dense MVS
fails after a valid sparse model exists, the sparse PLY is preserved and
`dense_succeeded` is `false` in the report. A process exit code alone is not
accepted as success: expected models, PLY files, and nonzero point counts are
verified.

## Outputs

```text
outputs/reconstruction/
├── database.db
├── sparse/                    # Native COLMAP sparse models
├── dense/                     # Native undistorted/MVS workspace
│   ├── images/
│   └── stereo/{depth_maps,normal_maps}/
├── sparse_point_cloud.ply
├── dense_point_cloud.ply       # only when MVS succeeds
├── cameras.json                # optional metadata export
└── reconstruction_report.json
```

The PLY files preserve COLMAP RGB point colors. The report includes input and
registered image counts when metadata export succeeds, camera count when
available, sparse point count, reconstruction duration, stage outcomes, and
explicit failed-stage messages. In sparse-only mode, camera metadata fields are
explicitly reported as unavailable rather than fabricated.

## Camera convention

`cameras.json` follows COLMAP's world-to-camera convention exactly:

```text
x_camera = R @ x_world + t
camera_center = -R.T @ t
```

Image coordinates use +x to the right and +y downward, with camera +z forward.
Each entry contains `K`, `R`, `t`, `width`, `height`, and `image_name`, which
match the existing guidance module's camera schema. No rotation is guessed or
silently converted.

## Visualize a point cloud

Open3D is optional. Install it only when you want an interactive viewer:

```powershell
.\.venv\Scripts\python.exe -m pip install open3d
python -m reconstruction.visualize outputs\reconstruction\sparse_point_cloud.ply
python -m reconstruction.visualize outputs\reconstruction\dense_point_cloud.ply
```

The viewer reports the validated point count and preserves PLY RGB colors. If
Open3D is unavailable, it prints an installation command instead of failing
silently.

## Optional YOLO object filtering

COLMAP always extracts and matches features from full images. After sparse
reconstruction, use YOLO only as a post-processing filter to create an
additional object-focused point cloud:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
python -m reconstruction.colmap_pipeline --sparse-only `
  --colmap "D:\colmap-x64-windows-cuda\COLMAP.bat" `
  --object-filter `
  --target-class chair `
  --yolo-model path\to\yolo11n-seg.pt
```

No model is downloaded automatically. The previously used `yolo11n-seg.pt`
file is not present in this checkout, so provide a compatible local model with
`--yolo-model` or set `YOLO_SEGMENTATION_MODEL`.

Masks and detection diagnostics are saved under `segmentation/`; missing
detections are recorded explicitly and are never treated as empty valid masks.
The original `sparse_point_cloud.ply` is preserved. Successful filtering writes
`object_sparse_point_cloud.ply`, retaining only COLMAP points supported by at
least two distinct tracked views and the configured mask-support ratio.

Projection uses COLMAP's binary camera model, world-to-camera pose, and tracked
image observations. Unsupported distortion models fail explicitly rather than
falling back to an approximate pinhole projection.
