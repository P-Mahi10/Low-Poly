# Guidance Pipeline

## Purpose

The pipeline turns an input triangular mesh, and optionally calibrated source
views, into a portable package of visual, geometric, and structural guidance.
It does not alter the mesh after validation and repair, and it does not run
simplification, remeshing, or retopology.

```text
mesh ──► repair ──► 3D cues ─┐
                              ├──► gated fusion ──► rich guidance ──► export
images + cameras ─► 2D cues ─► lifting ─┘
```

## Use in run_pipeline.py

For objects, `run_pipeline.py` decimates with this package's vertex importance (see [pipeline.md](pipeline.md)).
It calls it through `scripts/importance_body.py`, which changes one thing: the curvature in `cues_3d.py` is
`|n . mean(v_j - v_i)|`, a length, so on a mesh with uneven triangles the big ones score high regardless of shape.
The script divides it by the mean squared edge length of the same neighbourhood (`2|n.d|/l^2`, about the mean
curvature), measures it over 2 and 4 rings instead of 1 and 3, and log-scales it against its median. Pass
`--original-curvature` to run the package unchanged. For people the face and joints matter more than shape, so
measured identity and bending importance are used instead.

## Inputs

| Input | Format | Required | Notes |
| --- | --- | --- | --- |
| Mesh | PLY, OBJ, or OFF | Yes | Triangular faces are `int64 (F, 3)` and vertices are `float64 (V, 3)`. |
| Images | Directory | No | Enables multiview visual cues when matching camera image names are present. |
| Cameras | JSON | No | OpenCV-style intrinsics/extrinsics. Required with images for multiview mode. |
| Masks | Directory | No | Optional foreground masks named `<image-stem>_mask.png`. |

The run report declares `3d_only` unless at least one camera/image pair was
successfully processed. Supplying nonexistent paths does not make a run
multiview.

## Fusion

The existing fusion formulation is unchanged:

```text
I(v) = c3D(v) × I3D(v) × [1 + β × c2D(v) × I2D(v)]
```

The resulting vertex importance is robustly normalized and smoothed over the
repaired mesh. The sizing field is the existing target-edge-length field; it is
exported without altering its values.

## Rich guidance contract

All array indices refer to the repaired mesh used for cue extraction.

| Output | Shape / type | Meaning |
| --- | --- | --- |
| `vertex_importance` | `float64 (V,)`, `[0, 1]` | Fused importance of each vertex. |
| `vertex_confidence` | `float64 (V,)`, `[0, 1]` | Combined 2D/3D confidence. |
| `target_edge_length` | `float64 (V,)`, positive | Desired local geometric resolution. |
| `edge_vertex_indices` | `int64 (E, 2)` | Unique canonical edges: `(min(u, v), max(u, v))`. |
| `preserve_score` | `float64 (E,)`, `[0, 1]` | Advisory importance for retaining an edge. |
| `collapse_suitability` | `float64 (E,)`, `[0, 1]` | Advisory inverse of preserve score; not a safe-collapse decision. |
| `structural_score` | `float64 (E,)`, `[0, 1]` | Structural context from boundaries, non-manifold edges, and feature junctions. |
| Topology flags | Boolean arrays | Boundary, feature-curve, non-manifold, junction, and protected-edge labels. |

An orientation field is intentionally unavailable. The JSON report records this
explicitly; no synthetic orientation values are produced.

## Export layout

```text
<output>/
├── guidance/
│   ├── vertex_importance.npy
│   ├── vertex_confidence.npy
│   ├── target_edge_length.npy
│   ├── edge_guidance.npz
│   ├── topology_constraints.npz
│   └── guidance_report.json
├── visualizations/
│   └── guidance_colored_mesh.ply
└── debug_overlays/                 # present when usable source views exist
```

`edge_guidance.npz` contains all edge arrays in the same canonical edge order.
`topology_constraints.npz` uses that exact order for all edge constraint arrays.
`feature_curve_memberships` is one JSON string per vertex because a vertex may
belong to zero, one, or multiple feature curves; load it with `json.loads` after
opening the NPZ archive with `allow_pickle=False`.

`guidance_report.json` includes mesh and edge counts, constraint counts,
summary statistics, orientation status, execution mode, processed-view count,
mesh repair information, and validation status.

## Using the outputs downstream

- **QEM simplification** may combine vertex importance, edge scores, and hard
  protection flags in its own collapse policy.
- **Remeshing** may use the target edge-length field and applicable constraints.
- **Retopology** may use feature curves, boundary/junction labels, and edge
  structure.

Those systems own their decisions and topology changes. This package provides
guidance only.

## API

```python
from importance.rich_guidance import build_rich_guidance, export_rich_guidance

rich_guidance = build_rich_guidance(vertices, faces, guidance, cues_3d)
paths = export_rich_guidance(rich_guidance, output_dir, vertices, faces)
```

`build_rich_guidance` validates mesh-index consistency and raises a clear error
when the existing sizing field is absent or invalid.
