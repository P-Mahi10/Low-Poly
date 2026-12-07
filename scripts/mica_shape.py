"""Face shape from identity: MICA (Zielon et al., ECCV 2022) on every head crop.

Landmark fitting (fit_flame.py) only sees where ~100 points sit in 2D, and the likeness check showed
that is not enough to make the head look like the person. MICA was trained to map a face-recognition
embedding (ArcFace, from one aligned 112x112 face) straight to FLAME's 300 shape coefficients, so it
uses everything a recogniser sees in the face. We run it on every photo with a face and average.

MICA predicts in FLAME 2020's shape space; the rest of this pipeline uses FLAME 2023 (same 5,023
vertices), so the MICA mesh is re-expressed with FLAME 2023's 300 shape components (linear least
squares after a similarity alignment). Output: <out>.json with "shape" (FLAME 2023, 300) for
fit_flame.py --shape-from, plus <out>.ply, the neutral MICA head, to look at.

Needs: third_party/MICA (git clone https://github.com/Zielon/MICA), models/mica/mica.tar,
models/flame/generic_model.pkl (FLAME 2020). Only MICA's models/arcface.py is
used from the clone. Runs on CPU in a minute; a GPU is used if there is one.

  python scripts/mica_shape.py --crops outputs/head_crops --images data/input_images -o outputs/human_v1/mica_shape
"""
import argparse
import json
import pickle
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_landmarks_3d import detect  # noqa: E402
from fit_flame import Flame  # noqa: E402
from merge_head import umeyama  # noqa: E402

# ArcFace's 112x112 alignment template (insightface norm_crop): eyes, nose tip, mouth corners
ARC_T = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
FIVE = [468, 473, 1, 61, 291]  # the same points among MediaPipe's 478 (irises, nose tip, mouth corners)


class MappingNetwork(nn.Module):  # MICA's models/generator.py, regressor only
    def __init__(self, z_dim=512, hidden_dim=300, out_dim=300, hidden=3):
        super().__init__()
        self.skips = [hidden // 2] if hidden > 5 else []
        self.network = nn.ModuleList([nn.Linear(z_dim, hidden_dim)] + [
            nn.Linear(hidden_dim + (z_dim if i in self.skips else 0), hidden_dim) for i in range(hidden)])
        self.output = nn.Linear(hidden_dim, out_dim)

    def forward(self, z):
        h = z
        for i, layer in enumerate(self.network):
            h = Fn.leaky_relu(layer(h), negative_slope=0.2)
            if i in self.skips:
                h = torch.cat([z, h], 1)
        return self.output(h)


def load_flame2020(pkl: Path):
    """FLAME 2020's generic_model.pkl holds chumpy arrays; read them without installing chumpy."""
    class Stub:
        def __init__(self, *a, **k): pass
        def __setstate__(self, st): self.__dict__.update(st if isinstance(st, dict) else {"x": st})
        def __array__(self, dtype=None): return np.asarray(self.__dict__.get("x", self.__dict__.get("r")), dtype=dtype)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("chumpy"):
                return Stub
            if mod.startswith("scipy.sparse"):
                import scipy.sparse
                return getattr(scipy.sparse, name)
            return super().find_class(mod, name)
    with open(pkl, "rb") as f:
        d = U(f, encoding="latin1").load()
    arr = lambda k: np.asarray(np.array(d[k]), float)  # noqa: E731
    return arr("v_template"), arr("shapedirs")[:, :, :300], np.asarray(d["f"], int)


def main() -> None:
    ap = argparse.ArgumentParser(description="FLAME face shape from MICA (identity), averaged over the photos.")
    ap.add_argument("--crops", type=Path, required=True, help="crop folder from crop_heads.py")
    ap.add_argument("--images", type=Path, required=True, help="original photos")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output stem (.json and .ply)")
    ap.add_argument("--mica-dir", type=Path, default=ROOT / "third_party" / "MICA")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "mica" / "mica.tar")
    ap.add_argument("--flame2020", type=Path, default=ROOT / "models" / "flame" / "generic_model.pkl",
                    help="FLAME 2020 generic_model.pkl (models/flame/ or models/flame/FLAME2020/)")
    ap.add_argument("--flame", type=Path, default=ROOT / "models" / "flame" / "flame2023_Open.pkl")
    ap.add_argument("--landmarker", type=Path, default=ROOT / "models" / "face_landmarker.task")
    args = ap.parse_args()

    if not args.flame2020.is_file() and (args.flame2020.parent / "FLAME2020" / "generic_model.pkl").is_file():
        args.flame2020 = args.flame2020.parent / "FLAME2020" / "generic_model.pkl"
    sys.path.insert(0, str(args.mica_dir))
    sys.modules.setdefault("loguru", types.SimpleNamespace(logger=types.SimpleNamespace(info=print)))
    from models.arcface import Arcface  # MICA's ArcFace (insightface iresnet100)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arc = Arcface().to(dev).eval()
    arc.fp16 = False
    arc.load_state_dict(ck["arcface"])
    reg_sd = {k[len("regressor."):]: v for k, v in ck["flameModel"].items() if k.startswith("regressor.")}
    hidden = sum(1 for k in reg_sd if k.startswith("network.") and k.endswith(".weight")) - 1
    reg = MappingNetwork(hidden=hidden).to(dev).eval()
    reg.load_state_dict(reg_sd)

    crops = json.loads((args.crops / "crops.json").read_text(encoding="utf-8"))
    codes, embs, names = [], [], []
    for cr in crops:
        lm = detect(args.crops, [cr], args.landmarker, 3)[0]
        if lm is None:
            continue
        img = np.asarray(Image.open(args.images / cr["source_image"]).convert("RGB"))
        M = cv2.estimateAffinePartial2D(lm[FIVE], ARC_T)[0]
        a = cv2.warpAffine(img, M, (112, 112), borderValue=0).astype(np.float32)
        x = torch.tensor(((a - 127.5) / 127.5).transpose(2, 0, 1)[None], device=dev)
        with torch.no_grad():
            e = Fn.normalize(arc(x))
            codes.append(reg(e)[0].cpu().numpy())
            embs.append(e[0].cpu().numpy())
        names.append(cr["source_image"])
    if not codes:
        raise RuntimeError("no face found in any crop")
    codes, embs = np.array(codes), np.array(embs)
    shape20 = codes.mean(0)
    print(f"MICA on {len(codes)} photos; shape codes vary by {np.linalg.norm(codes - shape20, axis=1).mean() / np.linalg.norm(shape20):.0%} "
          f"around their mean; ArcFace agreement between photos {np.median((embs @ embs.T)[np.triu_indices(len(embs), 1)]):.2f}")

    # MICA mesh in FLAME 2020, then the same mesh in FLAME 2023's shape space
    T20, S20, faces = load_flame2020(args.flame2020)
    V20 = T20 + np.einsum("vcs,s->vc", S20, shape20)
    fl = Flame(args.flame, n_shape=300)
    T23 = fl.v_template.numpy()
    S23 = fl.shapedirs.numpy().reshape(-1, 300)
    target = V20
    for _ in range(3):  # alignment and shape, alternating
        beta = np.linalg.solve(S23.T @ S23 + 1e-6 * np.eye(300), S23.T @ (target - T23).ravel())
        fitted = T23 + (S23 @ beta).reshape(-1, 3)
        s, R, t = umeyama(V20, fitted)
        target = s * V20 @ R.T + t
    err = np.linalg.norm(fitted - target, axis=1)
    print(f"FLAME 2023 re-fit of the MICA head: median {np.median(err) * 1000:.2f} mm, max {err.max() * 1000:.1f} mm")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(target), o3d.utility.Vector3iVector(faces))
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(args.output.with_suffix(".ply")), m)
    args.output.with_suffix(".json").write_text(json.dumps(
        {"shape": beta.tolist(), "shape_flame2020": shape20.tolist(), "photos": names,
         "per_photo_flame2020": codes.tolist()}, indent=1), encoding="utf-8")
    print(f"saved {args.output.with_suffix('.json')} and .ply")


if __name__ == "__main__":
    main()
