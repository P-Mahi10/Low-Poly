# Multiview Reconstruction and Mesh Guidance

This repository has two deliberately separate stages:

1. **Reconstruction:** COLMAP turns an ordinary folder of overlapping object
   photographs into sparse and dense RGB point clouds. Optional YOLO
   post-filtering produces an object-focused dense cloud while preserving the
   original cloud and its COLMAP normals.
2. **Guidance:** the `importance/` package consumes a reconstructed mesh and
   optional calibrated views to export geometric and structural guidance.

Reconstruction does not generate a mesh, simplify a mesh, or run QEM.

## COLMAP reconstruction

Install [COLMAP](https://colmap.github.io/) separately and make `colmap` (or
`colmap.exe` on Windows) available on `PATH`. Alternatively, set the
`COLMAP_EXECUTABLE` environment variable or pass `--colmap`.

Place JPG, JPEG, PNG, or TIFF photographs directly in `data/input_images/`.
They may come from a phone, camera, or existing folder; filenames do not need
to be sequential. Use photographs of the same object with substantial overlap.

```powershell
python run_pipeline.py
```

Or specify folders explicitly:

```powershell
python run_pipeline.py `
  --input data\my_object `
  --output outputs\reconstruction `
  --matcher exhaustive
```

Use `--matcher sequential` only for a genuinely ordered capture sequence, and
`--sparse-only` to skip dense MVS. The detailed workflow, outputs, YOLO
filtering, normal-bearing point-cloud contract, camera convention, and viewer
instructions are in
[docs/colmap-reconstruction.md](docs/colmap-reconstruction.md).

## Guidance stage

The guidance package works on an existing triangular mesh. Its fused vertex,
edge, sizing, and topology outputs are documented in
[docs/guidance-pipeline.md](docs/guidance-pipeline.md).

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
