# Multiview Mesh Guidance

This project produces **multiview-informed geometric and structural guidance**
for an already reconstructed triangular mesh. It is not a low-poly mesh
generator: simplification, remeshing, and retopology are independent downstream
consumers of the exported guidance.

## What it does

Given a mesh and, optionally, calibrated source images, the pipeline:

1. validates and repairs the mesh;
2. extracts geometric cues such as curvature, dihedral sharpness, feature
   curves, and 3D confidence;
3. extracts visual cues from each source image and lifts them onto visible mesh
   vertices;
4. fuses 2D and 3D evidence with confidence gating;
5. exports vertex, edge, sizing, and topology guidance for downstream tools.

The full data contract and file formats are documented in
[docs/guidance-pipeline.md](docs/guidance-pipeline.md).

## Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run guidance generation

3D-only mode is useful when no calibrated images are available:

```powershell
.\.venv\Scripts\python.exe -m importance.pipeline `
  --mesh outputs\co3d_chair_mesh.ply `
  --output outputs\co3d_chair_guidance_results
```

For multiview mode, supply a source-image directory and camera JSON. Masks are
optional.

```powershell
.\.venv\Scripts\python.exe -m importance.pipeline `
  --mesh path\to\mesh.ply `
  --images path\to\images `
  --cameras path\to\cameras.json `
  --masks path\to\masks `
  --output outputs\guidance_run
```

## Output

Each run writes a `guidance/` directory containing lossless NumPy arrays and a
JSON report, a colored-mesh visualization, and optional projection overlays.
No mesh is simplified, remeshed, or retopologized by this command.

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The `reference/` directory holds a separate QEM reference implementation for
downstream integration and is not called by the guidance pipeline.
