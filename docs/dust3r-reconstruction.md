# DUSt3R Dense Reconstruction & 3D Cleaning

This workflow is an alternative to COLMAP PatchMatch Stereo for **low-resolution** or **smooth / textureless** objects where classical MVS leaves holes. It runs in `fp16` to fit within **4 GB VRAM** (e.g. GTX 1650 Ti) and cleans the resulting point cloud in 3D without needing YOLO.

---

## 1. Run DUSt3R on an image folder

[`scripts/run_dust3r.py`](../scripts/run_dust3r.py) samples evenly spaced keyframes from an input directory, runs DUSt3R pair inference (`swin-4`, `batch_size=1`, `fp16`), performs global alignment, and exports `dust3r_dense.ply`.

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

---

## 2. Remove floor plane & isolate the object in 3D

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

## 3. Convert cleaned point cloud to a mesh (optional)

```powershell
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py `
  --input outputs\dust3r_run\object_clean.ply `
  --output outputs\dust3r_run\object_mesh.ply `
  --depth 7
```

---

## Capture tips for clean results
* **Cover all sides, including low angles:** If no photo sees the underside of an overhang (like a chair seat), any depth method will either leave it open or bleed downward from the front lip.
* **Keep the full object in frame** with 60–80% overlap between consecutive views.
* **Chunky / textured objects** (e.g. matte/pebbled surfaces) reconstruct much more cleanly than thin metal legs or glossy flat plastic.
