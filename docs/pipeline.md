# Photos to mesh: the pipeline

One command takes a folder of photos and writes a finished, coloured mesh: either **high res** or **low poly** with a
triangle budget you choose. People and objects take different routes; the route is picked automatically.

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --images data\input_images --name me
```
Left out, `--mode` and `--faces` are asked for:
```text
Output: [1] low poly  [2] high res  > 1
How many triangles? [2000] > 5000
```
Or all on the command line:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py -i data\me -n me --mode lowpoly --faces 5000 --gender male
.\.venv\Scripts\python.exe run_pipeline.py -i data\chair -n chair --mode highres
```

Contents: [Capturing the photos](#capturing-the-photos) · [Setup](#setup) · [Options](#options) ·
[Output](#output) · [What happens: person](#what-happens-person) · [What happens: object](#what-happens-object) ·
[Low poly and importance](#low-poly-and-importance) · [Defaults and where they came from](#defaults-and-where-they-came-from) ·
[Running stages by hand](#running-stages-by-hand) · [Other documents](#other-documents)

---

## Capturing the photos

The pipeline is not tuned to one subject: shapes, poses, which photos texture the face and which check it are all
worked out from the photos. What it does assume is a capture like this:

**People**
- Walk a **full circle** around the person at a steady distance, whole body in frame, about 20–40 photos.
- The person stays **completely still**, arms held out (a T-pose or close to it; the body fit starts from SMPL-X's
  T-pose). Any movement between photos gives ghosted or doubled surfaces.
- The **face is visible and sharp in several photos**, including a few near head-on and a few at 20–50 degrees. The
  head is refined and scored on these; with no near-frontal photo the head stage stops with a message.
- Plain, tight-ish clothing works best: clothes are modelled as smooth bulges over a body, so long coats, skirts and
  loose hair below the shoulders are only approximated.

**Objects**
- Cover all sides, including low angles where there are overhangs (nothing can reconstruct a surface no photo saw).
- Keep the whole object in frame with 60–80% overlap between neighbouring photos.
- Matte, textured surfaces reconstruct better than thin, shiny or plain ones.

Put only one subject's photos in the folder (JPG, PNG or TIFF; names don't matter).

---

## Setup

Windows, Python 3.11, an NVIDIA GPU with 4 GB or more (tested on a GTX 1650 Ti). Everything except DUSt3R runs on
the CPU.

### 1. Python packages
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Code from other projects (`third_party\`, not tracked)
```powershell
git clone --recursive https://github.com/naver/dust3r third_party\dust3r
.\.venv\Scripts\python.exe -m pip install -r third_party\dust3r\requirements.txt
git clone https://github.com/Zielon/MICA third_party\MICA
```
The DUSt3R checkpoint (`naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`) downloads on first use. Only MICA's
`models\arcface.py` is used (people only).

### 3. Model files (`models\`, not tracked; people only)
These need free registrations and are for non-commercial research use; they must not be committed.

| File | From |
| --- | --- |
| `models\smplx\SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz`, `SMPLX_FEMALE.npz` | SMPL-X, [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) ("SMPL-X v1.1", npz) |
| `models\smplx\SMPL-X__FLAME_vertex_ids.npy` | same site, "SMPL-X to FLAME correspondences" |
| `models\flame\flame2023_Open.pkl` | FLAME, [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) ("FLAME 2023 (open)") |
| `models\flame\generic_model.pkl` | same site, FLAME 2020 (MICA predicts FLAME 2020 shapes) |
| `models\flame\mediapipe_landmark_embedding.npz` | same site, "MediaPipe landmark embedding" |
| `models\mica\mica.tar` | MICA's pretrained model, linked from [github.com/Zielon/MICA](https://github.com/Zielon/MICA) |

Downloaded automatically on first use: MediaPipe face landmarker, pose landmarker and selfie segmenter
(`models\*.task`, `*.tflite`), the ArcFace recogniser (InsightFace buffalo_l, `models\arcface\`), and YOLO
(`models\yolo11n-seg.pt`, only with `run_dust3r.py --auto-mask`).

### 4. Build the QEM tool (low poly only)
The decimation is the C++ program in `qem\` (CGAL). On Windows with Visual Studio 2022 and vcpkg
(full instructions in [qem/README.md](../qem/README.md)):
```powershell
cd qem
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE="C:/dev/vcpkg/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
```
`run_pipeline.py` looks for `qem\build\Release\lowpoly.exe` (then `qem\build\lowpoly.exe`, `qem\build\lowpoly`);
`--qem-exe` or the `LOWPOLY_EXE` environment variable point elsewhere. Rebuild after pulling changes to `qem\`.
For low poly the pipeline checks for the program before starting, so a missing build fails in the first second.

---

## Options

| Option | Default | |
| --- | --- | --- |
| `--images`, `-i` | `data\input_images` | folder of photos |
| `--name`, `-n` | the folder's name | output goes to `outputs\<name>\` |
| `--mode` | asked | `lowpoly` or `highres` |
| `--faces` | asked (2000) | triangle budget for low poly |
| `--subject` | `auto` | `person` or `object`; auto = a body found in at least half of 8 sampled photos (MediaPipe Pose) |
| `--gender` | `neutral` | SMPL-X body model for people. `male`/`female` fit better: the neutral model mixes both shapes |
| `--focus` | `joints` | people, low poly: where the triangles go, `joints`, `face` or `both` (see "Low poly and importance") |
| `--tune` | off | people, low poly: search the importance mix for this subject (about 15 more minutes) |
| `--surface` | `mc` | object: `mc` = voxels + marching cubes; `poisson` = screened Poisson, the earlier surface, kept for comparison (it boxes in thin legs and leaves holes, so QEM can stop above the budget); each writes its own files (`*_poisson`) |
| `--fresh` | off | redo every stage instead of reusing what `work\` already has |
| `--qem-exe` | found in `qem\build\` | the `lowpoly` program |
| `--output-root` | `outputs` | folder that `<name>\` is created in |

From Python (for a UI later): `from run_pipeline import run; paths = run("data/me", "me", mode="lowpoly", faces=5000)`
returns the final `.ply` and `.glb` paths. The terminal questions only exist in `main()`.

**Time.** The slow stages for a person, measured on a 4-core CPU: likeness refinement ~15 min, body fit ~11 min,
identity importance ~17 min (low poly with `--focus both` or `face` only); DUSt3R depends on the GPU and the number of photos. Stages that
finished are skipped on the next run, so after a crash, or for a second triangle budget, only what is missing runs:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py -i data\me -n me --mode lowpoly --faces 500    # reuses everything, ~10 s
```

---

## Output

```text
outputs\<name>\
├── <name>_lowpoly_<faces>.ply / .glb    low poly: flat-shaded, one colour per face
├── <name>_highres.ply / .glb            high res: vertex colours (person: 167k vertices, 334k triangles)
├── report\                              for write-ups, not needed to use the mesh
│   ├── logs\NN_<stage>.log              every stage's command line and output (scores are printed here)
│   ├── highres_views.png, lowpoly_<faces>_views.png
│   ├── importance.png (+ _identity, _joints for people), importance_mix.json, importance_tuning.json (--tune)
│   └── body_vs_outlines.jpg, joints_and_masks.jpg (people: the fit over every photo)
└── work\                                every intermediate file, kept so later runs can skip stages
```
`.glb` opens in Blender, Unity, Unreal and Windows 3D Viewer; `.ply` in MeshLab and Blender. The low-poly mesh is
split per face (each triangle has its own three vertices) so the colours stay flat; weld vertices in Blender
(Merge by Distance) if a connected mesh is needed. Meshes are in DUSt3R's scale, not metres (person: about 0.07
units per metre; `work\body_params.json` has the factor as `scale`).

---

## What happens: person

| # | Stage | Script | Writes (in `work\`) |
| --- | --- | --- | --- |
| 1 | Cameras and a dense cloud from all photos (≤32 views, swin-3 pairs, 300 alignment steps) | `run_dust3r.py` | `dust3r\dust3r_dense.ply`, `dust3r\cameras.json` |
| 2 | Majority vote across photos against motion ghosts | `consistency_filter.py` | `dust3r\dust3r_consistent.ply` |
| 3 | Keep the person: trim the scene around the point the photos aim at, drop floor and walls | `clean_dense_cloud.py --auto` | `person_clean.ply` |
| 4 | One surface layer for the head (it moves a little between photos) | `single_layer.py` | `person_single_layer.ply` |
| 5 | Close the head: mirror the face into gaps, fill the rest on an ellipsoid, set normals | `complete_head.py` | `person_head_completed.ply` |
| 6 | Crop the head in every photo | `crop_heads.py` | `head_crops\` |
| 7 | Face shape from a face recogniser: MICA (ArcFace embedding → FLAME shape), averaged over the crops | `mica_shape.py` | `mica_shape.json` |
| 8 | FLAME head fitted to MediaPipe face landmarks in every photo (shared shape and expression, per-photo head pose), MICA shape as prior | `fit_flame.py` | `flame_mica.ply`, `flame_mica_fit.json` |
| 9 | Hair: the bald FLAME scalp pushed out to the hair outline in every photo | `hair_volume.py` | `flame_hair.ply` |
| 10 | Likeness refinement: CMA-ES over 30 shape coefficients for the best ArcFace likeness (see below) | `refine_identity.py` | `head.ply`, `head_nohair.ply`, `head.json` |
| 11 | Head colours: 80k-vertex subdivision, each vertex blends the photos that see it | `texture_head.py` | `head_textured.ply` |
| 12 | Body joints (MediaPipe Pose) and person outline (selfie segmenter) in every photo | `body_observations.py` | `body_obs\` |
| 13 | SMPL-X fitted to the joints, then the outlines; clothes as smooth symmetric bulges; torso smoothed like a shirt; the refined head swapped in, blended at the neck | `fit_smplx.py` | `body.ply`, `body_params.json`, `body_vs_masks.jpg` |
| 14 | Body colours: 167k-vertex subdivision from the photos, front of the head from stage 11 | `texture_body.py` | `body_textured.ply` (the high-res result) |
| 15 | Low poly only: importance, then importance-weighted QEM and face colours | see below | `importance\`, the final mesh |

**How the face is judged.** Stages 10 and 15 score the head with ArcFace (a face recogniser): the mesh is coloured
from the near-frontal photos (under 10 degrees), rendered into the other photos' exact view, and compared with those
photos (cosine similarity of the embeddings). Which photos are near-frontal, ~20 degrees or ~50 degrees is measured
from each photo's estimated head pose, so nothing depends on photo order. Refinement is tuned on the ~20 degree photos;
the ~50 degree ones are held out and only reported (in `report\logs\..._likeness_refinement.log`). A wrong head shape
smears the frontal colours when seen from the side, so a higher score means a more faithful shape.

**Why not the cloud for the body and face.** DUSt3R's cloud is flattened front to back (about as deep as it is
wide), so it is used for cameras, head placement and hair outline, but the shapes come from FLAME and SMPL-X fitted to
the photos. The body fit ignores the cloud by default (`fit_smplx.py --w-cloud`).

---

## What happens: object

| # | Stage | Script | Writes (in `work\`) |
| --- | --- | --- | --- |
| 1 | Cameras and dense cloud (≤20 views) | `run_dust3r.py` | `dust3r\` |
| 2 | Floor/wall planes and specks removed, the object's cluster kept (thresholds from the point spacing) | `clean_dense_cloud.py --auto` | `object_clean.ply` |
| 3 | Closed surface: the cloud is turned into voxels (2.5 × the point spacing, but at most 72 across the object), small gaps are closed, the inside is filled, and the surface is extracted (marching cubes); then bilateral normal filtering evens out the bumps left by cloud noise while keeping creases (without it QEM spends triangles on the bumps and the low poly comes out spiky); flat parts such as the seat and backrest are then moved onto their planes, so the low poly covers each with a few large triangles; vertex colours from the 4 nearest cloud points | `object_mesh.py` | `object_mesh.ply` (the high-res result) |
| 4 | Low poly only: object importance (shape, thin parts, tips and rims, see below), then importance-weighted QEM | `object_importance.py`, `make_lowpoly.py` | `importance.npy`, the final mesh |

The surface from step 3 is always closed and has no pinched spots, so QEM can reach any budget; real openings
(the gap in a chair back) are kept. Parts thinner than about two voxels can break into separate pieces; parts the
photos never saw (the underside of a chair filmed from above) are missing or filled in roughly. A Poisson surface was
used before; it boxed in thin legs and left holes that stopped QEM at about 12,000 triangles.

If the cleaned cloud still holds parts of the background, mask the object in 2D instead (see
[dust3r-reconstruction.md](dust3r-reconstruction.md), "Masks") and run the stages by hand.

---

## Low poly and importance

QEM collapses edges in order of how little each collapse changes the shape. `make_lowpoly.py` runs the `qem\`
program with an importance value per vertex (0–1): a collapse costs `1 + boost × importance` times more where
importance is high, so those parts keep more triangles. Importance is moved onto QEM's mesh by nearest vertex, and a
merged vertex keeps the larger value of the two it came from. Afterwards every face takes the mean colour of the
high-res surface under it, and the mesh is written flat-shaded.

For **people**, importance is measured on the subject, not set by hand:
- **Identity** (`identity_importance.py`): the head is cut into ~290 patches; each in turn loses its shape and
  colour detail (as decimation would), and the drop in ArcFace likeness is that patch's importance. Face parts that
  make the person recognisable come out on top; ears, scalp and the back of the head come out low.
- **Joints** (`deformation_importance.py`): 1 − the largest SMPL-X skinning weight at each vertex, smoothed. It
  is 0 where one bone carries a vertex rigidly and high where several bones share it, which is where the surface
  bends when the character is animated: elbows, knees, wrists, fingers, shoulders, hips and neck, all alike. (An
  earlier cue measured surface stretch over random poses; it peaked at shoulders, hips and groin and gave elbows and
  knees almost nothing. It is still there as `--cue stretch`.)
- **Shape** (`importance_body.py`): the `importance\` package's curvature, edge and photo cues (weight 0 for
  people by default, see below).

The budget is fixed, so importance only moves triangles: what one part gains, another loses. `--focus` says where
they go:

| `--focus` | Mix | Boost | Effect (two People-Snapshot subjects, vs plain QEM) |
| --- | --- | --- | --- |
| `both` | 0.6 identity + 0.4 joints | 10 | face Chamfer 11–32% lower at every budget; hands −5% to +10%; elbows and knees posed −7% to +12% |
| `joints` (default) | joints only | 20 | elbow and knee error when posed 8–15% lower from 2k triangles up, hands equal or better; face Chamfer 26–69% worse (its triangles go to the joints); no likeness test, so ~17 min faster |
| `face` | identity only | 10 | the most face detail; joints and hands lose triangles |

Posed error is measured by skinning the full and the low-poly body with the same SMPL-X weights in 20 random poses.
Face and joints compete for the same triangles: with both in the mix, the joint gain mostly goes. Joints are the
default because the low-poly mesh is meant to be rigged and animated. At 10,000 triangles and above every
difference, either way, is under 0.1 mm, so the choice matters most at 2,000–5,000. Below 2,000
triangles every result swings by 10–20% between runs. `--tune` searches the mix for the subject at hand
(`tune_importance.py`, results in `report\importance_tuning.json`).

For **objects** (`object_importance.py`), nothing is known about what the object is, so importance comes from its
geometry, each cue 0–1 per vertex:
- **Shape**: the same package cues (curvature made scale-free, sharp edges, photo edges).
- **Thin parts**: the shape diameter, the distance to the opposite side measured with 9 rays cast inwards. Legs,
  frames and handles are what QEM erases first, because removing them costs little volume.
- **Tips and rims**: how much the surface normals turn within 3 rings, high at leg ends and around openings.

Mixed as `0.3 × shape + 0.5 × thin + 0.2 × tips` (`--mix`), boost 10.

**Budgets.** For people the 10,475-vertex SMPL-X body (20,908 triangles) is decimated; budgets at or above that use
the 167k-vertex textured mesh instead. Below ~1,000 triangles there is too little to share out and the face loses
likeness compared with plain QEM; the body still bends better.

QEM cannot lay out edge loops (that is retopology); it can only keep more vertices where they are needed.

---

## Defaults and where they came from

Settings that were chosen on the test subject (one person, 32 phone photos) rather than measured per subject. All
can be changed with the scripts' options.

| Setting | Value | Chosen how |
| --- | --- | --- |
| Importance mix (people) | `--focus joints` (default): joints only, boost 20; `both`: 0.6 identity, 0.4 joints, boost 10 | the 0.6/0.4 split from `tune_importance.py` (63 mixes on the test subject, with the earlier stretch cue); boosts 10/20/40 compared on two People-Snapshot subjects |
| Shirt smoothing | `fit_smplx.py --shirt-smooth 40` | removes SMPL-X's chest and navel detail under a shirt; 0 turns it off |
| Likeness refinement | 30 coefficients, 25 generations × 12 | `refine_identity.py`; more generations gave little extra |
| Front/side photo split | under 10°, 10–35°, over 35° | `likeness.split_by_angle` |
| Body offsets | max 6 cm, 15 smoothing passes | `fit_smplx.py --max-offset`, `--smooth-passes`; less smoothing gave spikes |
| Shape importance curvature | 2- and 4-ring, log-scaled | the package's 1-ring length measure ranked big triangles (legs) above small ones (face) |

Scores on the test subject (ArcFace likeness, 1 = identical; photos of the person against each other score 0.78):

| | ~20° photos | ~50° photos (held out) |
| --- | --- | --- |
| FLAME fit | 0.742 | 0.585 |
| MICA + hair | 0.786 | 0.661 |
| + likeness refinement | 0.838 | 0.703 |

Likeness after decimation (0.6 identity + 0.4 of the earlier stretch cue):

| Triangles | Plain QEM | Importance QEM |
| --- | --- | --- |
| 500 | 0.780 | 0.765 |
| 2,000 | 0.808 | 0.826 |
| 5,000 | 0.831 | 0.841 |
| 10,000 | 0.834 | 0.834 |
| full mesh | 0.836 | |

Differences of about 0.01 are within the noise of this measure.

Objects, measured with `eval_lowpoly.py` against the high-res surface (distances in % of the bounding-box diagonal;
"thin parts" is the mean distance over vertices whose thin-part cue is above 0.6):

| Object, triangles | Plain: mean dist / thin parts / outline IoU | Importance (boost 10) |
| --- | --- | --- |
| White chair, 300 | 0.36 / 0.64 / 0.853 | 0.32 / 0.56 / 0.866 |
| White chair, 1,000 | 0.14 / 0.23 / 0.953 | 0.14 / 0.20 / 0.956 |
| White chair, 3,000 | 0.043 / 0.047 / 0.987 | 0.044 / 0.043 / 0.987 |
| CO3D chair, 300 | 0.27 / 0.71 / 0.881 | 0.27 / 0.62 / 0.884 |
| CO3D chair, 1,000 | 0.096 / 0.22 / 0.968 | 0.096 / 0.18 / 0.972 |
| CO3D chair, 3,000 | 0.025 / 0.034 / 0.992 | 0.026 / 0.025 / 0.993 |

Importance cuts the error on thin parts by 10–26% at every budget on both chairs and the outlines match a little
better; the overall distance hardly moves, since plain QEM already minimises exactly that. The history of what was tried and dropped is in
[experiments.md](experiments.md).

---

## Running stages by hand

Every stage is a script in `scripts\` with `--help`; `report\logs\NN_<stage>.log` starts with the exact command the
pipeline ran, which is the easiest way to rerun one stage with different settings. Delete a stage's output in
`work\` and rerun `run_pipeline.py` to redo it and everything that reads it. Options for the cloud stages (DUSt3R
views, confidence, masks, clean-up thresholds) are in [dust3r-reconstruction.md](dust3r-reconstruction.md).

---

## Other documents

| | |
| --- | --- |
| [dust3r-reconstruction.md](dust3r-reconstruction.md) | DUSt3R and cloud clean-up options, masks, tuning |
| [guidance-pipeline.md](guidance-pipeline.md) | the `importance\` package (shape cues) and its outputs |
| [experiments.md](experiments.md) | what was tried for the head and body, with scores; methods not in the pipeline |
| [colmap-reconstruction.md](colmap-reconstruction.md) | the older COLMAP route (not used by `run_pipeline.py`) |
| [../qem/README.md](../qem/README.md) | building and running the QEM tool |
| [../reconstruction/README.md](../reconstruction/README.md) | the C++ CGAL Poisson tool (not used by `run_pipeline.py`) |

To compare decimations: `python scripts\eval_lowpoly.py --full high_res.ply --low a.ply b.ply` prints mean and 95th
percentile distance, normal error and outline overlap from 14 directions.
