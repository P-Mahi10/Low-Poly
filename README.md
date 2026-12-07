# Low Poly: photos to a coloured 3D mesh

Give it a folder of photos taken all round a person or an object; it writes a finished, coloured mesh, either
high res or low poly with the number of triangles you choose.

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --images data\input_images --name me
```
It asks for low poly or high res and, for low poly, how many triangles, then writes
`outputs\me\me_lowpoly_<triangles>.ply` (and `.glb`). Pictures, scores and logs for write-ups go to
`outputs\me\report\`; intermediate files to `outputs\me\work\`, so a second run with another triangle count takes
seconds.

- **People:** the face comes from a face model (FLAME) shaped by a face recogniser (MICA) and refined until renders
  of it are recognised as the person in the photos; the body is SMPL-X fitted to the person's joints and outline in
  every photo; colours come from the photos. Low poly keeps detail where the person is recognised (face) and where a
  character bends (shoulders, elbows, knees), both measured on the subject.
- **Objects:** DUSt3R point cloud, cleaned, meshed and coloured; low poly keeps detail where the shape has it.

**Start here: [docs/pipeline.md](docs/pipeline.md)** (how to take the photos, setup and model downloads, options,
outputs, what every stage does, defaults and scores).

## Layout

| | |
| --- | --- |
| `run_pipeline.py` | the single entry point (also callable as `run_pipeline.run(...)`) |
| `scripts/` | one script per stage, each runnable on its own (`--help`) |
| `importance/` | shape-cue importance package ([docs/guidance-pipeline.md](docs/guidance-pipeline.md)) |
| `qem/` | the C++ QEM decimation tool ([qem/README.md](qem/README.md)); build it for low poly |
| `reconstruction/` | the older COLMAP route ([docs/colmap-reconstruction.md](docs/colmap-reconstruction.md)) and a C++ Poisson tool, not used by `run_pipeline.py` |
| `models/`, `third_party/` | downloaded models and code, not tracked (see docs/pipeline.md, Setup) |
| `docs/` | pipeline guide, cloud stage options, experiments with scores |

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
