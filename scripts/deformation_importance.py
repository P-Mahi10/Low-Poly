"""Per-vertex deformation importance of the SMPL-X body: where the mesh bends when the character moves.

Random poses are sampled for the 21 body joints (fingers, jaw and eyes stay still). For each vertex the
surface stretch is measured: the change of each edge's length against the rest pose, |log(l/l0)|, averaged
over the vertex's edges. Rigid parts don't stretch whatever their size (a big torso turning is not
bending); where two bones blend, and where SMPL-X's pose corrective shapes act, the surface stretches and
folds, which is where a game rig needs edge loops. RMS over the poses, scaled to 0-1 (99th percentile).
Spine joints get a smaller angle spread (--spine-spread) than the limbs, as real spines bend less per joint. Elbows, knees, shoulders, hips and
the neck come out on their own. Output: <out>.npy (one value per SMPL-X vertex).
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from fit_smplx import SMPLX
from likeness import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, required=True, help="fit_smplx.py _params.json (betas)")
    ap.add_argument("--smplx", type=Path, default=ROOT / "models" / "smplx" / "SMPLX_MALE.npz")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--poses", type=int, default=200)
    ap.add_argument("--spread", type=float, default=0.6, help="std of each limb joint angle, radians")
    ap.add_argument("--spine-spread", type=float, default=0.2, help="std for spine1-3 and neck")
    args = ap.parse_args()
    p = json.loads(args.params.read_text())
    betas = torch.tensor(p["betas"], dtype=torch.float64)
    M = SMPLX(args.smplx, len(betas))
    F = torch.as_tensor(M.faces)
    E = torch.unique(torch.sort(torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1).values, dim=0)
    zero = torch.zeros(M.n_joints, 3, dtype=torch.float64)
    v0, _ = M(betas, zero)
    l0 = (v0[E[:, 0]] - v0[E[:, 1]]).norm(dim=1)
    deg = torch.zeros(len(v0), dtype=torch.float64).index_add_(0, E.reshape(-1), torch.ones(2 * len(E), dtype=torch.float64))
    spread = np.full(21, args.spread)
    spread[[2, 5, 8, 11]] = args.spine_spread  # spine1, spine2, spine3, neck (joints 3, 6, 9, 12)
    rng = np.random.default_rng(0)
    acc = torch.zeros(len(v0), dtype=torch.float64)
    for _ in range(args.poses):
        pose = zero.clone()
        pose[1:22] = torch.tensor(rng.normal(0, 1, (21, 3)) * spread[:, None])
        vp, _ = M(betas, pose)
        st = torch.log((vp[E[:, 0]] - vp[E[:, 1]]).norm(dim=1) / l0) ** 2
        acc += torch.zeros_like(acc).index_add_(0, E[:, 0], st).index_add_(0, E[:, 1], st) / deg
    d = torch.sqrt(acc / args.poses).numpy()
    imp = np.clip(d / np.percentile(d, 99), 0, 1)
    np.save(args.output, imp)
    print(f"saved {args.output}: RMS stretch median {np.median(d) * 100:.1f}%, 99th pct {np.percentile(d, 99) * 100:.1f}%")


if __name__ == "__main__":
    main()
