# DUSt3R reconstruction and cloud clean-up

The first stages of [`run_pipeline.py`](pipeline.md): DUSt3R gives the cameras (`cameras.json`) and a dense coloured
cloud, and the clean-up keeps the subject. `run_pipeline.py` runs these with fixed settings; this page lists the
options for running them by hand (masks, thresholds, a different number of views) when a capture needs it. DUSt3R
fits in **4 GB VRAM** (GTX 1650 Ti) and copes with low-resolution and textureless photos where COLMAP's PatchMatch
stereo leaves holes.

---

## 1. Run DUSt3R on an image folder

[`scripts/run_dust3r.py`](../scripts/run_dust3r.py) samples evenly spaced keyframes from an input directory, runs DUSt3R pair inference (`swin-4`, `batch_size=1`; dust3r's own inference code runs in fp32), performs global alignment, and exports `dust3r_dense.ply`.

```powershell
.\.venv\Scripts\python.exe scripts\run_dust3r.py `
  --input data\input_images `
  --output outputs\dust3r_run `
  --max-views 20 `
  --niter 300 `
  --min-conf-thr 4.0
```

### Key flags
| Flag | Default | Notes |
| --- | --- | --- |
| `--input`, `-i` | `data/input_images` | Folder of JPG/JPEG/PNG/TIFF images. |
| `--output`, `-o` | `outputs/dust3r_chair` | Output folder where `dust3r_dense.ply` is written. |
| `--max-views` | `16` | Number of evenly spaced keyframes to sample. Keep `16–24` on a 4 GB GPU. |
| `--image-size` | `512` | `512` (recommended) or `224` (faster/lower VRAM). |
| `--niter` | `200` | Global alignment iterations (`200–300`). |
| `--min-conf-thr` | `2.5` | Confidence threshold (`3.5–4.0` removes more edge-bleeding noise). |

| `--scene-graph` | `swin-4` | Pair graph. `swin-4` wraps last view to first (full orbit). Use `swin-4-noncyclic` if the capture does not circle the subject, `swin-3` if alignment runs out of memory. |
| `--ga-device` | same as model | Set to `cpu` to run only global alignment on the CPU when 24+ views run out of VRAM (slower). |
| `--mask-dir` | none | Folder of foreground masks named like the images (e.g. CO3D `masks/`). |
| `--auto-mask` | off | Segment the subject in every view with `models/yolo11n-seg.pt`. |
| `--mask-class` | none | With `--auto-mask`: class to keep, e.g. `person`, `chair`. Default: largest, most central object. |
| `--mask-erode` | `2` | Shrink masks by N pixels to drop background bleeding at the silhouette. |
| `--mask-vote` | `0` (off) | Optional: a point must also fall inside this fraction of the other views' masks. Only use with reliable masks. |
| `--min-mask-coverage` | `0.03` | Masks covering less than this fraction of the image are treated as broken and ignored (the view still helps alignment but adds no points). |

Every run also writes `cameras.json` (K, R, t per view at original image resolution, OpenCV convention, same format as `importance/io_utils.load_cameras_from_json`).

### Isolating the subject with masks (optional)
Masks are opt-in; the default path is still `dust3r_dense.ply` + `clean_dense_cloud.py`. Note that the CO3D masks in `data/images/masks` are blank or near-empty for some frames (e.g. 27, 38, 75), which is why near-empty masks are ignored.
Each DUSt3R point comes from one pixel of one view, so dropping pixels outside a 2D foreground mask removes the floor and walls without any 3D tuning. The result is `dust3r_object.ply`.

```powershell
# dataset that ships masks (CO3D)
.\.venv\Scripts\python.exe scripts\run_dust3r.py -i data\images\images -o outputs\dust3r_co3d `
  --max-views 20 --niter 300 --min-conf-thr 3.0 --mask-dir data\images\masks

# your own photos: YOLO segmentation
.\.venv\Scripts\python.exe scripts\run_dust3r.py -i data\input_images -o outputs\dust3r_masked `
  --max-views 20 --niter 300 --min-conf-thr 3.0 --auto-mask --mask-class chair
```
For a person, use `--mask-class person` and ask them to stay completely still: any movement between photos produces ghosted double surfaces.

---

## 2. Remove floor plane & isolate the object in 3D

### Auto mode (no tuning)
`--auto` measures the point spacing and sets every threshold from it, removes floor/wall planes only if nearly all remaining geometry is on one side of them (a chair seat has legs below and back above, so it is kept), then keeps the largest connected cluster. It uses `cameras.json` next to the input when present.

```powershell
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py -i outputs\dust3r_run\dust3r_dense.ply -o outputs\dust3r_run\object_clean.ply --auto
# on a mask-isolated cloud, only drop specks:
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py -i outputs\dust3r_masked\dust3r_object.ply -o outputs\dust3r_masked\object_clean.ply --auto --no-planes
```

### Manual mode

[`scripts/clean_dense_cloud.py`](../scripts/clean_dense_cloud.py) removes the dominant floor plane via RANSAC, strips floating outliers via statistical outlier removal (SOR), and isolates the largest connected object cluster via DBSCAN.

### For DUSt3R point clouds
DUSt3R outputs scenes at a small normalized scale (extent typically `~0.5–1.5`), so use small metric thresholds:

```powershell
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py `
  -i outputs\dust3r_run\dust3r_dense.ply `
  -o outputs\dust3r_run\object_clean.ply `
  --voxel-size 0.0008 `
  --plane-threshold 0.008 `
  --floor-clearance 0.010 `
  --outlier-neighbors 30 `
  --outlier-std-ratio 0.6 `
  --cluster-eps 0.012
```

### For COLMAP dense point clouds (`dense_point_cloud.ply`)
COLMAP scenes have larger arbitrary scale (and auto-detect `dense/sparse` next to the PLY to establish the camera-up axis):

```powershell
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py `
  -i outputs\dense_baseline\dense_point_cloud.ply `
  -o outputs\dense_baseline\object_clean.ply `
  --plane-threshold 0.08 `
  --floor-clearance 0.15 `
  --outlier-neighbors 20 `
  --outlier-std-ratio 0.8 `
  --cluster-eps 0.15
```

### Tuning guide
* **Too much of the bottom/feet cut off:** lower `--floor-clearance` (e.g. `0.006` for DUSt3R, `0.08` for COLMAP).
* **Floor still remains around the object:** increase `--floor-clearance` slightly (e.g. `0.015` for DUSt3R, `0.22` for COLMAP).
* **Thin parts / legs split off into separate clusters:** increase `--cluster-eps` (e.g. `0.018` for DUSt3R).
* **Floating edge specks remain:** lower `--outlier-std-ratio` (e.g. `0.6`, avoid going much below `0.5` or thin parts may erode).

---

### People (and other subjects in cluttered rooms)
Run DUSt3R on all the photos, then auto-clean. `run_dust3r.py` writes `cameras.json` next to the cloud and `--auto` picks it up: it finds the point every photo is aimed at, trims the scene around it, removes floor/walls only when the subject stays well clear of them, and keeps the cluster at that point (not just the largest one, which may be a row of desks).

```powershell
.\.venv\Scripts\python.exe scripts\run_dust3r.py -i data\input_images -o outputs\human_v1 `
  --max-views 32 --niter 300 --min-conf-thr 3.0 --scene-graph swin-3
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py -i outputs\human_v1\dust3r_dense.ply -o outputs\human_v1\person_clean.ply --auto
```
If 32 views run out of GPU memory, add `--ga-device cpu`.

**Motion ghosts (head turns, arms moving):** run the multi-view majority vote on the whole-scene cloud before cleaning. Each point is checked against every other photo; points that most photos look straight through (empty space for them) are dropped, so the pose most photos agree on wins. No reference frame is chosen by hand.
```powershell
.\.venv\Scripts\python.exe scripts\consistency_filter.py -i outputs\human_v1\dust3r_dense.ply -o outputs\human_v1\dust3r_consistent.ply
.\.venv\Scripts\python.exe scripts\clean_dense_cloud.py -i outputs\human_v1\dust3r_consistent.ply -o outputs\human_v1\person_clean.ply --auto
```
**Stacked faces (head turned between photos):** the vote cannot remove copies that are only a few centimetres apart, so the face ends up as 2-3 stacked layers. `single_layer.py` keeps one layer for the head and accepts holes instead: it keeps the best photo of the head, then the next best photo at least 60 degrees around from it, and so on. A head point is dropped only when a kept photo that faces it more directly already has its own points nearby (`--overlap-radius`, default 0.025 x camera distance); otherwise it stays, so areas only one photo saw are not emptied.
```powershell
.\.venv\Scripts\python.exe scripts\single_layer.py -i outputs\human_v1\person_clean.ply -o outputs\human_v1\person_single_layer.ply
```
`--region all` applies it to the whole body (much sparser), `--head-fraction` sets how much of the height counts as head (default 0.16), `--min-separation` the angle between kept photos. It needs original DUSt3R points, which `clean_dense_cloud.py --auto` now writes by default (`--voxel-output` gives the old voxel-averaged cloud).

If whole sides of the head have no points even in `dust3r_dense.ply`, DUSt3R's confidence threshold dropped them: re-run `run_dust3r.py` with `--min-conf-thr 1.5`, then let the vote and cleanup remove the extra noise.

**Completing the head (mirror + ellipsoid fill):** `complete_head.py` cuts the head at the neck, shifts each photo's head patch (only across that photo's line of sight) so the patches agree on one ellipsoid, mirrors the face across its symmetry plane into gaps only, fills what is still empty (crown, back) with points on the ellipsoid, and sets normals: real points face their photo, mirrored points get reflected normals, filled points face outward. The face photo is picked by skin-tone fraction; override with `--front-photo`.
```powershell
.\.venv\Scripts\python.exe scripts\complete_head.py -i outputs\human_v1\person_single_layer_v2.ply -o outputs\human_v1\person_head_completed.ply
```
Options: `--max-shift` (largest patch shift, in head radii, default 1.0), `--gap-factor` (how far from real points counts as a gap, default 3.0), `--save-parts` (writes each step's cloud for inspection).

Tuning: `--tol` (relative depth tolerance, default 0.03), `--max-conflict` (default 0.6), `--min-conflicts` (default 3). Lower values remove more ghosting but also more real surface. `--save-removed` writes the dropped points for inspection. Capture tips: walk a full circle at a steady distance with the whole body in frame, keep the pose fixed (arms move more than heads), and avoid close-ups that crop the legs.

Everything after the cloud for people (head, body, colours, low poly) is described in [pipeline.md](pipeline.md);
the methods tried along the way are in [experiments.md](experiments.md).

## 3. Convert the cleaned cloud to a mesh (objects)

```powershell
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py `
  --input outputs\dust3r_run\object_clean.ply `
  --output outputs\dust3r_run\object_mesh.ply `
  --depth 7
```
If the input PLY has normals (e.g. from `complete_head.py`), Open3D's screened Poisson uses them as-is, trims the lowest 5% density vertices and keeps the largest connected piece. Otherwise normals are estimated as before. For a person use `--depth 9` (10 gives more detail and more loose pieces):
```powershell
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py -i outputs\human_v1\person_head_completed.ply -o outputs\human_v1\person_mesh_d9.ply -d 9
```

---

## Capture tips for clean results
* **Cover all sides, including low angles:** the CO3D chair in `data/images` is filmed only from above, so its underside cannot be reconstructed by any method; Poisson will just close it over. If no photo sees the underside of an overhang (like a chair seat), any depth method will either leave it open or bleed downward from the front lip.
* **Keep the full object in frame** with 60–80% overlap between consecutive views.
* **Chunky / textured objects** (e.g. matte/pebbled surfaces) reconstruct much more cleanly than thin metal legs or glossy flat plastic.
