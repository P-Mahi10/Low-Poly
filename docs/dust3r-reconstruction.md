# DUSt3R Dense Reconstruction & 3D Cleaning

This workflow is an alternative to COLMAP PatchMatch Stereo for **low-resolution** or **smooth / textureless** objects where classical MVS leaves holes. It fits within **4 GB VRAM** (e.g. GTX 1650 Ti) and cleans the resulting point cloud in 3D without needing YOLO.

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

**Face detail (FLAME fit):** at 512 px the face is ~45 px wide, so DUSt3R gives a flat face. `fit_flame.py` fits the FLAME head model (models\flame\flame2023_Open.pkl + mediapipe_landmark_embedding.npz, free academic download from flame.is.tue.mpg.de) to MediaPipe face landmarks in every photo where the face is visible. Face shape, expression and jaw are shared; each photo gets its own head pose, because the head moves a little between photos (triangulating landmarks with the body cameras gives an incoherent face for that reason). Vertex colours come from the most head-on photo. The fitted head is placed with the most frontal photo's camera and scaled along that camera's rays until its face sits on the head points. `merge_flame.py` then swaps the face points of the completed head for FLAME face points, and Poisson meshes it as usual.
```powershell
.\.venv\Scripts\python.exe -m pip install mediapipe
.\.venv\Scripts\python.exe scripts\crop_heads.py -i outputs\human_v1\person_clean.ply --images data\input_images -o outputs\head_crops
.\.venv\Scripts\python.exe scripts\fit_flame.py --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images `
  --head-cloud outputs\human_v1\person_single_layer_v2.ply -o outputs\human_v1\flame_head
.\.venv\Scripts\python.exe scripts\merge_flame.py -i outputs\human_v1\person_head_completed.ply --flame outputs\human_v1\flame_head -o outputs\human_v1\person_flame.ply
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py -i outputs\human_v1\person_flame.ply -o outputs\human_v1\person_mesh_flame_d9.ply -d 9
```
FLAME has no hair or glasses (glasses only appear in the colour).

**Keeping the real face shape (relief transfer, preferred):** FLAME's overall face can be the wrong shape (e.g. oval instead of square). `relief_transfer.py` keeps the real head mesh and only adds FLAME's relief: FLAME minus a heavily smoothed copy of itself, faded out away from the face landmarks and clamped in the eye holes. Each real vertex takes the relief FLAME has at the same pixel of the front photo, so the real outline, jaw and size stay as they are. Face triangles are subdivided first so the mesh can carry the detail.
```powershell
.\.venv\Scripts\python.exe scripts\relief_transfer.py -i outputs\human_v1\person_mesh_d9.ply --flame outputs\human_v1\flame_head.ply -o outputs\human_v1\person_mesh_relief.ply
```
Knobs: `--strength` (scale the relief), `--core` / `--fade` (where it fades out), `--max-in`, `--relief-smooth`.

**Non-rigid fit (FLAME bent onto the real head):** `nonrigid_flame.py` moves every vertex of the fitted FLAME head onto the completed head cloud (robust matching, same-side normals only), while a Laplacian term keeps FLAME's local detail, the 105 face landmarks stay on MediaPipe's detections in the front photo, and FLAME's outline is pulled onto MediaPipe's jaw contour there. The inner face gets no data pull (`--w-inner 0`), because the real cloud is flat there and would erase the nose. The result keeps the real head's width, jaw and hair volume, with FLAME's nose, lips and eyes. `--merge-into` writes the body with this head in place of the real one, ready for Poisson.
```powershell
.\.venv\Scripts\python.exe scripts\nonrigid_flame.py --flame outputs\human_v1\flame_head.ply --head-cloud outputs\human_v1\person_head_completed.ply `
  --crops outputs\head_crops -o outputs\human_v1\flame_nonrigid.ply --merge-into outputs\human_v1\person_head_completed.ply
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py -i outputs\human_v1\flame_nonrigid_merged.ply -o outputs\human_v1\person_mesh_nonrigid.ply -d 9
```
By default (`--target superellipse`) the outline is not pulled onto the raw cloud but onto a smooth "squarish circle" fitted to it: in FLAME's own frame the head above the chin is cut into 24 horizontal slices, each slice gets a superellipse (n = 2 is an ellipse, higher is squarer; this head comes out at 2.0–2.9), and the slice shapes are smoothed over height. Only the squareness n comes from the cloud: the slice width, depth and centre come from FLAME itself (fitted to the landmarks in all photos), because the DUSt3R cloud is flattened front-to-back (about as deep as it is wide) and taking its depth squashed the face. The outline only pulls the sides and back of the head; the front of the face keeps FLAME's depth (`--outline-size cloud` for the old, squashed behaviour). Points near the ears are left out of that fit. FLAME's ears are kept as they are and move as one piece with the skin around them, every step is mirrored so left and right stay the same (`--no-symmetry` to turn off), and the jaw-outline pull only uses the jaw below the mouth corners. `--target cloud` is the older behaviour (pull onto the raw cloud).
```powershell
.\.venv\Scripts\python.exe scripts\nonrigid_flame.py --flame outputs\human_v1\flame_head.ply --head-cloud outputs\human_v1\person_head_completed.ply `
  --crops outputs\head_crops -o outputs\human_v1\flame_nonrigid_v3.ply --merge-into outputs\human_v1\person_head_completed.ply
.\.venv\Scripts\python.exe scripts\pointcloud_to_mesh.py -i outputs\human_v1\flame_nonrigid_v3_merged.ply -o outputs\human_v1\person_mesh_nonrigid_v3.ply -d 9
```
Knobs: `--w-detail` (higher keeps more FLAME detail, default 10), `--w-inner`, `--w-lmk`, `--w-jaw`, `--rounds`. Poisson softens the face and leaves bumps at FLAME's open eyes and mouth; the 5,023-vertex `flame_nonrigid.ply` itself is the cleaner head. The MediaPipe model (face_landmarker.task) downloads to models\ on first use.

**Identity shape (MICA, best likeness so far):** `mica_shape.py` runs MICA (ArcFace face-recognition embedding -> FLAME shape) on every head crop, averages the shape, and re-expresses it in FLAME 2023's shape space. `fit_flame.py --shape-from` then fits poses and expression with that shape as the starting point and prior (`--shape-mode fixed` keeps it untouched). Needs `models\mica\mica.tar`, FLAME 2020's `models\flame\generic_model.pkl`, and `third_party\MICA\models\arcface.py` (from https://github.com/Zielon/MICA; non-commercial licence).
```powershell
.\.venv\Scripts\python.exe scripts\mica_shape.py --crops outputs\head_crops --images data\input_images -o outputs\human_v1\mica_shape
.\.venv\Scripts\python.exe scripts\fit_flame.py --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images `
  --head-cloud outputs\human_v1\person_head_completed.ply -o outputs\human_v1\flame_mica --shape-from outputs\human_v1\mica_shape.json
.\.venv\Scripts\python.exe scripts\hair_volume.py --flame outputs\human_v1\flame_mica.ply --fit outputs\human_v1\flame_mica_fit.json `
  --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images -o outputs\human_v1\flame_mica_hair.ply
```
ArcFace likeness (photos against each other 0.78): plain FLAME 0.44, MICA 0.46, MICA + hair 0.46 (best), MICA + squarish reshape + hair 0.44, v3 + hair 0.40. The non-rigid reshaping lowers the score every time, so the MICA head is used without it.

**Texture and identity refinement:** `refine_identity.py` searches the first 30 FLAME shape coefficients with CMA-ES (CPU, no gradients) for the best ArcFace likeness: texture from the near-frontal photos, tuned on the ~20 degree photos, checked on the ~50 degree photos it never sees (0.62 -> 0.67 here; landmarks 0.63 -> 0.75 px). `texture_head.py` then subdivides the head to 80k vertices and blends the photos that see each vertex (weighted by facing^4); this is the biggest single likeness gain. Shared code is in `likeness.py`; ArcFace (InsightFace buffalo_l, w600k_r50.onnx) downloads to models\arcface\ on first use. Needs `pip install onnxruntime cma`.
```powershell
.\.venv\Scripts\python.exe scripts\refine_identity.py --mesh outputs\human_v1\flame_mica_hair.ply --base outputs\human_v1\flame_mica.ply `
  --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images -o outputs\human_v1\flame_mica_refined.ply
.\.venv\Scripts\python.exe scripts\texture_head.py --mesh outputs\human_v1\flame_mica_refined.ply --fit outputs\human_v1\flame_mica_fit.json `
  --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images -o outputs\human_v1\flame_mica_refined_textured.ply --score
```

**Hair volume:** FLAME is bald, so `hair_volume.py` pushes its scalp out along the normals as far as it still lands inside the head silhouette (hair, skin, glasses from MediaPipe's selfie_multiclass segmenter) in every photo with a face, each photo with its own head pose from PnP on the landmarks. Only vertices that the photos show as hair are pushed (the back of the head, which no posed photo sees, counts as hair from crown to nape); never the face or ears. The segmenter model downloads to models\ on first use.
```powershell
.\.venv\Scripts\python.exe scripts\hair_volume.py --flame outputs\human_v1\flame_nonrigid_v3.ply --fit outputs\human_v1\flame_head_fit.json `
  --crops outputs\head_crops --cameras outputs\human_v1\cameras.json --images data\input_images -o outputs\human_v1\flame_nonrigid_v3_hair.ply
```
Likeness check: ArcFace on renders posed into each photo (16 photos); scores in the MICA paragraph above.

**Body (SMPL-X):** the person stood still in a T-pose while the photos were taken all round, so SMPL-X (whose head is FLAME's mesh) is fitted to all 32 photos with the DUSt3R cameras. `body_observations.py` finds MediaPipe Pose joints and a person mask (selfie_multiclass) in every photo; `fit_smplx.py` starts from the joints triangulated across photos (SMPL-X's rest pose is a T-pose, so one similarity places it), fits shape (16 betas), pose and scale to the joints with SMPL-X's head held on the refined FLAME head, then to the masks (every vertex inside each mask, every mask edge covered), with a small per-photo correction of the body's place (median 2.6 deg, 0.4 cm here). Clothes and real proportions come from smooth, left-right symmetric bulges along the surface normals (none on head or hands). The DUSt3R cloud term is off by default (`--w-cloud`): the cloud is flattened front to back, as with the head. The refined head (with hair) then replaces SMPL-X's head, blended over the neck. `texture_body.py` colours a 167k-vertex subdivision from the photos, with the front of the head from the close-up head texture. Outline overlap with the masks: median IoU 0.82. Needs `models\smplx\SMPLX_NEUTRAL.npz` and `SMPL-X__FLAME_vertex_ids.npy` (smpl-x.is.tue.mpg.de). `_params.json` keeps the joints for later (importance map).
```powershell
.\.venv\Scripts\python.exe scripts\body_observations.py --images data\input_images --cameras outputs\human_v1\cameras.json -o outputs\body_obs
.\.venv\Scripts\python.exe scripts\fit_smplx.py --obs outputs\body_obs --cameras outputs\human_v1\cameras.json --cloud outputs\human_v1\person_head_completed.ply `
  --head outputs\human_v1\flame_mica_refined.ply --head-base outputs\human_v1\flame_mica_refined_nohair.ply -o outputs\human_v1\body_smplx
.\.venv\Scripts\python.exe scripts\texture_body.py --body outputs\human_v1\body_smplx.ply --params outputs\human_v1\body_smplx_params.json `
  --cameras outputs\human_v1\cameras.json --images data\input_images --head-textured outputs\human_v1\flame_mica_refined_textured.ply -o outputs\human_v1\body_smplx_textured.ply
```

**Tried and not used (kept for reference):** reconstructing the head crops on their own (`run_dust3r.py` / `run_mast3r.py` on outputs\head_crops, then `merge_head.py`) rebuilds the head but not where the crop cameras were, so the merge fails. `run_dust3r_known_poses.py` (crops with the body's camera poses locked) + `merge_head.py --same-frame` is written and tested on a dummy model but has not been run. MASt3R on the full photos was not run either:
```powershell
.\.venv\Scripts\python.exe scripts\run_mast3r.py -i data\input_images -o outputs\human_mast3r --max-views 32 --scene-graph swin-3
```
MASt3R setup: `git clone --recursive https://github.com/naver/mast3r third_party\mast3r`; the checkpoint downloads on first use. On a 4 GB GPU 32 crops took ~30 min per run and used ~3.9 GB.

## 3. Convert cleaned point cloud to a mesh (optional)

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
