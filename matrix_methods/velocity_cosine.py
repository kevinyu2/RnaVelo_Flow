#!/usr/bin/env python
"""
Matrix method: velocity direction (cosine) prior.

For a source cell i (position x_i, velocity v_i in the training PCA) and a target cell j at the later day:

    Q_ij = exp( kappa * (cos(v_i, x_j - x_i) - 1) )

Targets in the direction the cell is moving get weight 1, targets behind it exp(-2 kappa). Only the direction
of velocity is used, never its magnitude (whose units are arbitrary). Inside ContextFlow the prior acts on the
cost as  -eps * power * log Q, i.e. a bonus of  eps * power * kappa * cos  (eps = entropy_reg = 0.05 on a
cost scaled to max 1), so kappa and --prior_power play the same role: build once with kappa = 1 and sweep the
strength with run_method's --prior_power.

Velocity: scVelo, log-corrected ("chain-rule") projection by default (see common.load_velocity_pca).
Cells with no velocity (all-NaN genes) get a constant row, i.e. no preference.

Writes a prior folder with every pair the four models need (2->4, 4->6, 2->6). Dense float32: the 4->6
matrix is ~1.8 GB for LARRY.

Usage (from the repo root):
  python matrix_methods/velocity_cosine.py --out priors/velocity_cosine_scvelo
  # optionally train + evaluate right away (sequential; on the cluster prefer one job per power):
  python matrix_methods/velocity_cosine.py --out priors/velocity_cosine_scvelo --run_powers 1,3,10
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from matrix_methods.common import (DEFAULT_H5AD, DEFAULT_VELOCITY_H5AD, all_pairs, load_cells,  # noqa: E402
                                   load_velocity_pca, save_method)


def cosine_prior(X0, V0, X1, kappa, chunk=1024):
    """Q[i, j] = exp(kappa * (cos(V0[i], X1[j] - X0[i]) - 1)), float32, built in row chunks."""
    vn = np.linalg.norm(V0, axis=1, keepdims=True)
    vhat = np.divide(V0, vn, out=np.zeros_like(V0), where=vn > 0)
    sq1 = (X1 ** 2).sum(1)
    Q = np.empty((len(X0), len(X1)), dtype=np.float32)
    for s in range(0, len(X0), chunk):
        x, u = X0[s:s + chunk], vhat[s:s + chunk]
        num = u @ X1.T - (u * x).sum(1, keepdims=True)                       # v_hat . (x_j - x_i)
        d2 = (x ** 2).sum(1, keepdims=True) + sq1[None, :] - 2.0 * (x @ X1.T)
        cos = num / np.sqrt(np.maximum(d2, 1e-12))
        Q[s:s + chunk] = np.exp(kappa * (np.clip(cos, -1.0, 1.0) - 1.0))
    return Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=DEFAULT_H5AD, help="training h5ad (datasets/prepare_larry.py output)")
    ap.add_argument("--velocity_h5ad", default=DEFAULT_VELOCITY_H5AD, help="scVelo output (compute_velocity.py)")
    ap.add_argument("--kind", default="log", choices=["log", "plain"], help="velocity projection into PCA")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--out", default="priors/velocity_cosine_scvelo")
    ap.add_argument("--representation", default="pca")
    ap.add_argument("--run_powers", default=None, help="e.g. '1,3,10': then train + evaluate one method per power")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    a, days, rows, ids, X = load_cells(args.h5ad, args.representation)
    V = load_velocity_pca(args.velocity_h5ad, a.obs_names, X.shape[1], kind=args.kind)
    print(f"cells {X.shape[0]}, PCs {X.shape[1]}, velocity '{args.kind}', "
          f"{int((np.linalg.norm(V, axis=1) == 0).sum())} cells without velocity")

    def build(i, j):
        Q = cosine_prior(X[rows[i]], V[rows[i]], X[rows[j]], args.kappa)
        # how directional is it? share of each row's weight on targets in front of the cell (cos > 0)
        front = (Q > np.exp(-args.kappa)).astype(np.float32)
        share = float(np.mean((Q * front).sum(1) / Q.sum(1)))
        print(f"  {days[i]:g}->{days[j]:g}: on average {share:.0%} of a row's weight is on targets in front "
              f"(cos > 0); {front.mean():.0%} of targets are in front", flush=True)
        return Q

    save_method(args.out, all_pairs(len(days)), build, ids, days,
                description=f"velocity cosine prior: exp(kappa*(cos-1)), kappa={args.kappa}, "
                            f"velocity={args.kind} projection, from {os.path.basename(args.velocity_h5ad)}")

    if args.run_powers:
        from validation.run_method import run_method
        base = os.path.basename(os.path.normpath(args.out))
        for p in args.run_powers.split(","):
            run_method(f"{base}_p{p}", args.out, h5ad=args.h5ad, results=args.results, prior_power=float(p))


if __name__ == "__main__":
    main()
