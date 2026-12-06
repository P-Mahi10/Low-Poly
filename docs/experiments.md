# Experiments: head and body

How the person route in [pipeline.md](pipeline.md) came about: each method tried for the face and body, what it
scored, and why it was kept or dropped. The commands are the ones used at the time (paths under
`outputs\human_v1\`); `run_pipeline.py` now runs the kept ones with its own folder layout. Likeness is ArcFace
cosine similarity between renders of the mesh and the photos (1 = identical; the photos of the person against each
other score 0.78). Early scores used a simpler render (mesh colours, all photos) and are lower than the later ones
(texture from the near-frontal photos, scored on the ~20 and ~50 degree photos); only compare within one measure.

## Summary

| Method | Kept? | Why |
| --- | --- | --- |
| Poisson mesh of the DUSt3R cloud | no (objects only) | at 512 px the face is ~45 px wide: flat face, stacked layers from small head movements |
| FLAME fitted to MediaPipe landmarks | yes, as the base | per-photo head pose handles a moving head |
| FLAME face points merged into the cloud, then Poisson | no | Poisson softens the face and leaves bumps at the eyes and mouth |
| Relief transfer (FLAME detail on the real head mesh) | no | kept the cloud's wrong overall shape |
| Non-rigid FLAME onto the cloud, "squarish" superellipse outline | no | lowered likeness every time (0.40 vs 0.46); the cloud is flattened front to back |
| MICA identity shape as FLAME prior | yes | 0.44 -> 0.46 (simple measure) |
| Hair volume from the hair outline | yes | 0.463 |
| CMA-ES likeness refinement | yes | ~20 deg 0.786 -> 0.838, held-out ~50 deg 0.661 -> 0.703 |
| Photo texture on an 80k-vertex head | yes | the largest single gain in likeness |
| SMPL-X body, free per-vertex offsets with the cloud | no | spiky; outline overlap 0.79 |
| SMPL-X body, smooth symmetric normal offsets, no cloud | yes | outline overlap (IoU) 0.82, smooth |
| Neutral SMPL-X | default, `--gender` to change | the neutral model mixes male and female chest shapes; `--gender male` plus shirt smoothing fixed it on the test subject |
| Hand-set importance (face 1.0, joints 0.8, ...) | no | replaced by measured identity and bending importance |
| Importance from the package's curvature alone | no | its curvature is a length, so big triangles (legs) outranked the face |
| Head reconstructed from crops on its own (DUSt3R / MASt3R) | no | the crop reconstruction does not land where the crop cameras were; merging failed |

## Methods and commands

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


## Objects: surface and low poly

Tested on the white chair (`outputs\dust3r_chair\dust3r_chair_clean.ply`) and the CO3D chair (`data\images`).

- **Poisson surface** (depth 8, density trimmed): legs boxed in, holes where the cloud was thin. QEM stopped at
  4,700–12,000 triangles. Repairing it with pymeshfix gave a blob and still stopped at 4,714. Replaced by the
  voxel surface in `object_mesh.py`, which is closed by construction.
- **QEM stopping at ~750 triangles** on the voxel chair: 16,000 of the rejected collapses were for thin triangles,
  7,700 for normal flips. Fixed with one relaxed pass when the queue runs dry (`qem/README.md`).
- **Boost**: 4, 10, 30, 100 tried. 10–30 were best; 100 spends so much on the marked parts that the rest suffers.
- **Edge-length term** in the QEM cost (`w × |uv|²`, so importance could also move triangles across flat parts):
  no consistent gain at 300 or 1,000 triangles for plain or importance QEM; removed.
- **Smoothing the surface more** before decimating (50, 150 Taubin passes): legs shrank and every score got worse.
- **Spiky low poly** (the seat was bumpy from cloud noise, so QEM spent triangles on bumps): stronger cloud cleanup
  (statistical and radius outliers, then 2 rounds of local plane projection, a simple MLS) thinned the legs until
  they broke apart, so it is not used. Bilateral normal filtering of the surface (`object_mesh.py
  --feature-smooth 10`) evened the seat, kept the legs, and moved the surface less than 0.01% of the diagonal
  further from the cloud. With it the importance gain became consistent on both chairs (thin parts 10–26% better).
- **Torn, crumpled low poly** (Dec 2026): 30 Taubin passes pulled the two sides of the seat and backrest (a few
  voxels thick) through each other (5% of edges folded over, self-intersections), and a dense cloud gave voxels so
  small that its noise became lumps. Taubin is now off and the voxel is at most 1/72 of the object's diagonal. White
  chair (`dust3r_chair_clean.ply`), plain / importance, mean dist, thin parts, outline IoU: 300: 0.23 / 0.24,
  0.33 / 0.29, 0.938 / 0.943; 1,000: 0.067 / 0.069, 0.065 / 0.058, 0.984 / 0.983; 3,000: 0.019 / 0.019,
  0.020 / 0.016, 0.996 / 0.997 (was 0.36 / 0.32, 0.64 / 0.56, 0.853 / 0.866 at 300). The cost: the coarser voxels make
  thin parts thicker, so the high-res surface sits further from the cloud (mean 1.6% of the diagonal, was 1.0%).
- **Flat parts flattened** (`object_mesh.py --flatten 15`): seat and backrest are found from smoothed face normals and
  moved onto their planes, so QEM covers each with a few large triangles. White chair, plain / importance, thin
  parts: 300: 0.36 / 0.31, 1,000: 0.065 / 0.060, 3,000: 0.021 / 0.017; mean dist 0.23, 0.068, 0.019; IoU 0.93,
  0.98, 0.995. The bump under the seat is in the cloud itself (DUSt3R guesses surface under the seat, which no
  photo saw); morphological opening removed it but also the legs, so it stays.
- **Importance curve** I² instead of I: no better than a higher boost.
- **"Cheaper unimportant areas"** is the same as a higher boost here: the order of collapses only depends on the
  ratio between the most and least important multipliers.
