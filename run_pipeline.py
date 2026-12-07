"""Photos in, finished mesh out.

    python run_pipeline.py --images data/input_images --name me --mode lowpoly --faces 2000
    python run_pipeline.py --images data/chair_photos --name chair --mode highres

Two routes, picked automatically (override with --subject):
  person  DUSt3R cameras and cloud -> MICA/FLAME head refined for ArcFace likeness, with hair -> SMPL-X body
          fitted to joints and outlines -> colours from the photos -> (low poly) importance-weighted QEM,
          importance = joints (skinning blend zones) and/or face likeness, see --focus
  object  DUSt3R cloud -> 3D clean-up -> closed surface from occupancy, coloured from the cloud -> (low poly)
          QEM weighted by shape importance

Output, in outputs/<name>/:
  <name>_highres.ply / .glb            --mode highres
  <name>_lowpoly_<faces>.ply / .glb    --mode lowpoly (flat-shaded, one colour per face)
  report/   heatmaps, comparison pictures, scores and a log per stage (for write-ups; not needed to use the mesh)
  work/     every intermediate file; a re-run skips stages whose outputs are already there (--fresh to redo)

The same thing from Python (e.g. behind a UI):  from run_pipeline import run; run("photos", "me", mode="lowpoly")
Setup, downloads and what each stage does: docs/pipeline.md.  The older COLMAP route:
python -m reconstruction.colmap_pipeline (docs/colmap-reconstruction.md).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/"
            "pose_landmarker_heavy.task")

# defaults chosen on the test subject (docs/pipeline.md, "Defaults and where they came from")
# people: what the triangles go to -> (identity, joints, shape) weights and boost
PERSON_FOCUS = {"joints": ((0.0, 1.0, 0.0), 20.0), "both": ((0.6, 0.4, 0.0), 10.0), "face": ((1.0, 0.0, 0.0), 10.0)}
FOCUS = "joints"  # the project is about topology for animation; --focus both keeps the face too
BOOST = 10.0  # objects


class Stages:
    """Runs scripts in order, logs each one to report/logs/, skips stages whose outputs exist."""

    def __init__(self, out: Path, fresh: bool, python: str):
        self.work, self.report = out / "work", out / "report"
        self.logs = self.report / "logs"
        for d in (self.work, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.fresh, self.python, self.n = fresh, python, 0

    def run(self, name: str, script: str, args: list, outputs: list) -> None:
        self.n += 1
        log = self.logs / f"{self.n:02d}_{name.replace(' ', '_')}.log"
        if not self.fresh and outputs and all(Path(o).exists() for o in outputs):
            print(f"[{self.n:02d}] {name}: done already, skipped")
            return
        print(f"[{self.n:02d}] {name} ...", flush=True)
        t0 = time.time()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SCRIPTS), str(ROOT), os.environ.get("PYTHONPATH", "")]))
        cmd = [self.python, str(SCRIPTS / script)] + [str(a) for a in args]
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n")
            f.flush()
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise RuntimeError(f"stage '{name}' failed (log: {log}):\n" + "\n".join(tail))
        missing = [str(o) for o in outputs if not Path(o).exists()]
        if missing:
            raise RuntimeError(f"stage '{name}' finished but did not write {missing} (log: {log})")
        print(f"     {time.time() - t0:.0f}s", flush=True)


def list_images(folder: Path) -> list:
    ims = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if len(ims) < 3:
        raise ValueError(f"need at least 3 photos in {folder}, found {len(ims)}")
    return ims


def detect_subject(images: list, sample: int = 8) -> str:
    """'person' if MediaPipe Pose finds a body in at least half of a spread of the photos, else 'object'."""
    import urllib.request
    model = ROOT / "models" / "pose_landmarker_heavy.task"
    if not model.is_file():
        model.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(POSE_URL, model)
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), num_poses=1))
    pick = [images[int(i)] for i in np.linspace(0, len(images) - 1, min(sample, len(images)))]
    hits = 0
    for p in pick:
        img = np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB")))
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        hits += bool(r.pose_landmarks)
    kind = "person" if hits >= len(pick) / 2 else "object"
    print(f"subject: {kind} (a body in {hits} of {len(pick)} sampled photos; --subject to override)")
    return kind


def export_highres(src: Path, out: Path) -> list:
    import trimesh
    m = trimesh.load(src, process=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.export(out.with_suffix(".ply"))
    m.export(out.with_suffix(".glb"))
    print(f"high res: {len(m.faces)} triangles -> {out.with_suffix('.ply')}")
    return [out.with_suffix(".ply"), out.with_suffix(".glb")]


def _exe(qem_exe):
    from make_lowpoly import find_lowpoly
    return find_lowpoly(qem_exe)


# ------------------------------------------------------------------ person
def person(st: Stages, images: Path, n_images: int, gender: str, mode: str, faces: int, mix, boost, tune: bool,
           qem_exe, out: Path, name: str) -> list:
    w = st.work
    smplx = ROOT / "models" / "smplx" / f"SMPLX_{gender.upper()}.npz"
    flame_ids = ROOT / "models" / "smplx" / "SMPL-X__FLAME_vertex_ids.npy"
    for f in (smplx, flame_ids):
        if not f.is_file():
            raise FileNotFoundError(f"{f} missing: see docs/pipeline.md, 'Model files'")
    d = w / "dust3r"
    cams = d / "cameras.json"
    st.run("dust3r", "run_dust3r.py", ["-i", images, "-o", d, "--max-views", min(n_images, 32), "--niter", 300,
                                       "--min-conf-thr", 3.0, "--scene-graph", "swin-3"], [d / "dust3r_dense.ply", cams])
    st.run("motion vote", "consistency_filter.py", ["-i", d / "dust3r_dense.ply", "-o", d / "dust3r_consistent.ply",
                                                    "--cameras", cams], [d / "dust3r_consistent.ply"])
    st.run("clean cloud", "clean_dense_cloud.py", ["-i", d / "dust3r_consistent.ply", "-o", w / "person_clean.ply",
                                                   "--auto", "--cameras", cams], [w / "person_clean.ply"])
    st.run("one layer", "single_layer.py", ["-i", w / "person_clean.ply", "-o", w / "person_single_layer.ply",
                                            "--cameras", cams], [w / "person_single_layer.ply"])
    st.run("complete head", "complete_head.py", ["-i", w / "person_single_layer.ply", "-o", w / "person_head_completed.ply",
                                                 "--cameras", cams], [w / "person_head_completed.ply"])
    crops = w / "head_crops"
    st.run("head crops", "crop_heads.py", ["-i", w / "person_clean.ply", "--images", images, "-o", crops,
                                           "--cameras", cams], [crops])
    common = ["--crops", crops, "--cameras", cams, "--images", images]
    st.run("MICA shape", "mica_shape.py", ["--crops", crops, "--images", images, "-o", w / "mica_shape"],
           [w / "mica_shape.json"])
    st.run("FLAME fit", "fit_flame.py", common + ["--head-cloud", w / "person_head_completed.ply", "-o", w / "flame_mica",
                                                  "--shape-from", w / "mica_shape.json"],
           [w / "flame_mica.ply", w / "flame_mica_fit.json"])
    st.run("hair", "hair_volume.py", ["--flame", w / "flame_mica.ply", "--fit", w / "flame_mica_fit.json"] + common +
           ["-o", w / "flame_hair.ply"], [w / "flame_hair.ply"])
    st.run("likeness refinement", "refine_identity.py", ["--mesh", w / "flame_hair.ply", "--base", w / "flame_mica.ply"] +
           common + ["-o", w / "head.ply"], [w / "head.ply", w / "head_nohair.ply", w / "head.json"])
    st.run("head texture", "texture_head.py", ["--mesh", w / "head.ply", "--fit", w / "flame_mica_fit.json"] + common +
           ["-o", w / "head_textured.ply", "--score"], [w / "head_textured.ply"])
    st.run("body observations", "body_observations.py", ["--images", images, "--cameras", cams, "-o", w / "body_obs"],
           [w / "body_obs" / "observations.json"])
    st.run("SMPL-X fit", "fit_smplx.py", ["--obs", w / "body_obs", "--cameras", cams, "--cloud", w / "person_head_completed.ply",
                                          "--head", w / "head.ply", "--head-base", w / "head_nohair.ply",
                                          "--smplx", smplx, "-o", w / "body"], [w / "body.ply", w / "body_params.json"])
    st.run("body texture", "texture_body.py", ["--body", w / "body.ply", "--params", w / "body_params.json", "--cameras", cams,
                                               "--images", images, "--head-textured", w / "head_textured.ply",
                                               "--smplx", smplx, "-o", w / "body_textured.ply"], [w / "body_textured.ply"])
    # report: the fit against the photos
    for src, dst in ((w / "body_vs_masks.jpg", "body_vs_outlines.jpg"), (w / "body_obs" / "contact_sheet.jpg", "joints_and_masks.jpg")):
        if src.exists():
            shutil.copy(src, st.report / dst)
    import torch
    from fit_smplx import rodrigues
    from report_views import colour_views, heatmap
    prm = json.loads((w / "body_params.json").read_text())
    J = np.asarray(prm["joints_world"])
    front = rodrigues(torch.tensor([prm["global_orient"]], dtype=torch.float64))[0].numpy() @ np.array([0, 0, 1.0])
    head = dict(focus=J[15], focus_radius=0.14 * prm["scale"], front=front)
    colour_views(w / "body_textured.ply", cams, st.report / "highres_views.png", "high res", **head)

    if mode == "highres":
        return export_highres(w / "body_textured.ply", out / f"{name}_highres")

    imp = w / "importance"
    imp.mkdir(exist_ok=True)
    st.run("joint importance", "deformation_importance.py", ["--params", w / "body_params.json", "--smplx", smplx,
                                                             "-o", imp / "joints.npy"], [imp / "joints.npy"])
    bend = np.load(imp / "joints.npy")
    ident = np.zeros(len(bend))
    if tune or mix[0] > 0:  # the likeness test takes ~17 min, so it only runs when the face counts
        st.run("identity importance", "identity_importance.py", ["--mesh", w / "head.ply", "--fit", w / "head.json"] + common +
               ["--smplx", smplx, "--flame-ids", flame_ids, "-o", imp / "identity"], [imp / "identity.npy"])
        ident[np.load(flame_ids)] = np.load(imp / "identity.npy")
    shape = None
    if tune or mix[2] > 0:
        st.run("shape importance", "importance_body.py", ["--mesh", w / "body.ply", "--images", images, "--cameras", cams,
                                                          "-o", imp / "shape"], [imp / "shape" / "guidance" / "vertex_importance.npy"])
        shape = np.load(imp / "shape" / "guidance" / "vertex_importance.npy")
    if tune:
        st.run("tune importance mix", "tune_importance.py", [
            "--body", w / "body.ply", "--params", w / "body_params.json", "--identity", imp / "identity.npy",
            "--deform", imp / "joints.npy", "--shape", imp / "shape" / "guidance" / "vertex_importance.npy",
            "--head", w / "head.ply", "--fit", w / "head.json"] + common + [
            "--smplx", smplx, "--flame-ids", flame_ids, "--lowpoly", _exe(qem_exe), "-o", imp / "tune"], [imp / "tune.json"])
        best = json.loads((imp / "tune.json").read_text())["best"]
        mix = tuple(best["weights"].values())
        boost = best["boost"]
        shutil.copy(imp / "tune.json", st.report / "importance_tuning.json")
    I = mix[0] * ident + mix[1] * bend + (mix[2] * shape if shape is not None else 0)
    np.save(imp / "importance.npy", I)
    (st.report / "importance_mix.json").write_text(json.dumps(
        {"identity": mix[0], "joints": mix[1], "shape": mix[2], "boost": boost}, indent=1))
    if mix[0] > 0:
        heatmap(w / "body.ply", ident, cams, st.report / "importance_identity.png", "identity: ArcFace likeness drop", **head)
    heatmap(w / "body.ply", bend, cams, st.report / "importance_joints.png", "joints: skinning blend zones", **head)
    heatmap(w / "body.ply", I, cams, st.report / "importance.png",
            f"importance used: {mix[0]:g} identity + {mix[1]:g} joints + {mix[2]:g} shape, boost {boost:g}", **head)

    # decimate the fitted body, or its textured subdivision for budgets at or above the body's triangle count
    import open3d as o3d
    base, imp_v = w / "body.ply", I
    if faces >= len(o3d.io.read_triangle_mesh(str(base)).triangles):
        from scipy.spatial import cKDTree
        bv = np.asarray(o3d.io.read_triangle_mesh(str(base)).vertices)
        tv = np.asarray(o3d.io.read_triangle_mesh(str(w / "body_textured.ply")).vertices)
        base, imp_v = w / "body_textured.ply", I[cKDTree(bv).query(tv)[1]]
    from make_lowpoly import make_lowpoly
    paths = make_lowpoly(base, w / "body_textured.ply", out / f"{name}_lowpoly_{faces}", faces, imp_v, boost, qem_exe,
                         log=st.logs / f"lowpoly_qem{sfx}.log")
    colour_views(paths[0], cams, st.report / f"lowpoly_{faces}_views.png", f"low poly, {faces} triangles", **head)
    return paths


# ------------------------------------------------------------------ object
def obj(st: Stages, images: Path, n_images: int, mode: str, faces: int, boost, qem_exe, out: Path, name: str,
        surface: str = "mc") -> list:
    w = st.work
    d = w / "dust3r"
    cams = d / "cameras.json"
    st.run("dust3r", "run_dust3r.py", ["-i", images, "-o", d, "--max-views", min(n_images, 20), "--niter", 300,
                                       "--min-conf-thr", 3.0], [d / "dust3r_dense.ply", cams])
    st.run("clean cloud", "clean_dense_cloud.py", ["-i", d / "dust3r_dense.ply", "-o", w / "object_clean.ply", "--auto",
                                                   "--cameras", cams], [w / "object_clean.ply"])
    # mc: voxels + marching cubes (default); poisson: the earlier screened Poisson surface, kept for comparison.
    # Each has its own files, so switching does not reuse the other's surface or importance.
    sfx = "" if surface == "mc" else "_poisson"
    hr = w / f"object_mesh{sfx}.ply"
    st.run("closed surface", "object_mesh.py", ["-i", w / "object_clean.ply", "-o", hr, "--surface", surface,
                                                "--cameras", cams], [hr])
    from make_lowpoly import make_lowpoly
    from report_views import colour_views, heatmap
    colour_views(hr, cams, st.report / f"highres{sfx}_views.png", "high res")
    if mode == "highres":
        return export_highres(hr, out / f"{name}_highres{sfx}")
    imp = w / f"importance{sfx}"
    st.run("object importance", "object_importance.py", ["--mesh", hr, "--images", images, "--cameras", cams, "-o", imp],
           [Path(str(imp) + ".npy")])
    I = np.load(str(imp) + ".npy")  # one value per vertex of object_mesh.ply: shape, thin parts, tips and rims
    heatmap(hr, I, cams, st.report / f"importance{sfx}.png", "importance (shape, thin parts, tips)")
    paths = make_lowpoly(hr, hr, out / f"{name}_lowpoly_{faces}{sfx}", faces, I, boost, qem_exe, log=st.logs / f"lowpoly_qem{sfx}.log")
    colour_views(paths[0], cams, st.report / f"lowpoly_{faces}{sfx}_views.png", f"low poly, {faces} triangles")
    return paths


# ------------------------------------------------------------------ entry points
def run(images, name: str, mode: str = "lowpoly", faces: int = 2000, subject: str = "auto", gender: str = "neutral",
        output_root=ROOT / "outputs", fresh: bool = False, tune: bool = False, focus: str = FOCUS, mix=None,
        boost: float | None = None, qem_exe=None, python: str = sys.executable, surface: str = "mc") -> list:
    """Reconstruct the photos in `images`; returns the final mesh files (.ply and .glb).
    People: focus 'joints', 'both' or 'face' picks the importance mix and boost (PERSON_FOCUS); mix/boost override it."""
    images = Path(images)
    ims = list_images(images)
    if mode not in ("lowpoly", "highres"):
        raise ValueError("mode is 'lowpoly' or 'highres'")
    if mode == "lowpoly":
        if faces < 100:
            raise ValueError("faces: at least 100")
        _exe(qem_exe)  # fail now rather than after an hour of fitting
    out = Path(output_root) / name
    st = Stages(out, fresh, python)
    kind = detect_subject(ims) if subject == "auto" else subject
    t0 = time.time()
    if kind == "person":
        fm, fb = PERSON_FOCUS[focus]
        paths = person(st, images, len(ims), gender, mode, faces, mix or fm, boost or fb, tune, qem_exe, out, name)
    else:
        paths = obj(st, images, len(ims), mode, faces, boost or BOOST, qem_exe, out, name, surface)
    print(f"done in {(time.time() - t0) / 60:.0f} min: " + ", ".join(str(p) for p in paths))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Photos in, finished mesh out (docs/pipeline.md).")
    ap.add_argument("--images", "-i", type=Path, default=ROOT / "data" / "input_images", help="folder of photos")
    ap.add_argument("--name", "-n", help="output folder under outputs/ (default: the photo folder's name)")
    ap.add_argument("--mode", choices=["lowpoly", "highres"], help="asked for when left out")
    ap.add_argument("--faces", type=int, help="triangle budget for --mode lowpoly (asked for when left out)")
    ap.add_argument("--subject", choices=["auto", "person", "object"], default="auto")
    ap.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral", help="SMPL-X body model (person)")
    ap.add_argument("--focus", choices=list(PERSON_FOCUS), default=FOCUS,
                    help="person, low poly: where the triangles go: joints (for animation), face, or both")
    ap.add_argument("--tune", action="store_true", help="person, low poly: search the importance mix (~15 min more)")
    ap.add_argument("--surface", choices=["mc", "poisson"], default="mc",
                    help="object: surface from voxels + marching cubes (default) or screened Poisson (the earlier method)")
    ap.add_argument("--fresh", action="store_true", help="redo every stage instead of reusing work/")
    ap.add_argument("--qem-exe", type=Path, help="lowpoly executable (default: looked for in qem/build/)")
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    a = ap.parse_args()
    mode = a.mode
    if mode is None:
        ans = input("Output: [1] low poly  [2] high res  > ").strip().lower()
        mode = "highres" if ans in ("2", "high", "highres", "high res") else "lowpoly"
    faces = a.faces
    if mode == "lowpoly" and faces is None:
        ans = input("How many triangles? [2000] > ").strip()
        faces = int(ans) if ans else 2000
    run(a.images, a.name or a.images.resolve().name, mode, faces or 2000, a.subject, a.gender, a.output_root,
        a.fresh, a.tune, a.focus, qem_exe=a.qem_exe, surface=a.surface)


if __name__ == "__main__":
    main()
