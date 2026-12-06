#!/usr/bin/env python
"""
Does training follow a custom prior?  Two checks for one time pair i -> j (default first -> last).

Priors are given as --prior: prior folders (make_test_priors.py / save_prior), matrix files (.npy / .npz, shape
(cells at i, cells at j)), or the word uniform.

1) Couplings (no training, seconds):  --config + --prior
   Runs the real training sampler (get_batch_interpolation -> OT plan with the prior) and, on the SAME
   minibatches, the plain entropic plan without a prior. Per setting:
     pc1_corr      plan-weighted correlation of PC1 between paired source and target cells
                   (plain OT: positive; following reverse_pc1: negative)
     mass_on_Q     plan mass on pairs the prior prefers (Q >= half its row max); chance = row density
     max|d_plan|   largest entry-wise difference from the no-prior plan (uniform prior: ~0)

2) Trained endpoints:  --run_dirs <experiment folders written by main.py>
   Uses trajectory_points.npz (cells flowed from time 0) at time j:
     pc1_corr      Spearman correlation between a cell's starting PC1 and its endpoint PC1
     on_Q          fraction of endpoints whose nearest real cell at time j is a prior-preferred target
                   for that start cell (chance = row density). Needs --prior with a matrix (i must be 0).

Usage:
  python check_prior_obedience.py --h5ad H5AD --config train_configs/larry/larry_REOT_custom.json \
      --prior priors/uniform priors/reverse_pc1
  python check_prior_obedience.py --h5ad H5AD --prior priors/reverse_pc1 --run_dirs RUN1 RUN2 RUN3
"""
import argparse
import copy
import json
import os

import anndata as ad
import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from src.custom_prior import CustomPrior
from src.data_loading import get_batch_interpolation, process_data
from torchcfm.conditional_flow_matching import ExactOptimalTransportConditionalFlowMatcher
from torchcfm.optimal_transport import OTPlanSampler


def wcorr(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def support(prior, i, j, b0, b1):
    Q = prior._load(i, j)
    if isinstance(Q, str):
        return None
    B = Q[b0][:, b1].toarray() if hasattr(Q, "tocsr") else np.asarray(Q[b0])[:, b1]
    rmax = B.max(1, keepdims=True)
    return (B >= 0.5 * rmax) & (rmax > 0)


def check_couplings(args, a, X, i, j, T):
    params = json.load(open(args.config))
    plain = copy.deepcopy(params)
    plain["ot_method"], plain["OT_reg_variation"] = "sinkhorn", "entropic"
    ref = OTPlanSampler(method="sinkhorn", reg=params["entropy_reg"])
    ref.warn = False
    print(f"\nCOUPLINGS  pair {i}->{j}, eps={params['entropy_reg']}, {args.n_batches} minibatches of {params['batch_size']}")
    print(f"  {'prior':<16}{'power':>6}{'pc1_corr':>10}{'(no prior)':>12}{'mass_on_Q':>11}{'chance':>8}{'max|d_plan|':>13}")
    for pdir in args.prior:
        for power in [float(p) for p in args.powers.split(",")]:
            prior = (CustomPrior(pdir, power=power) if os.path.isdir(pdir) else
                     CustomPrior.from_matrix(pdir, i, j, power=power, n_cells_by_time={k: len(x) for k, x in enumerate(X)}))
            FM = ExactOptimalTransportConditionalFlowMatcher(sigma=params["sigma"], ot_method=params["ot_method"],
                                                             entropy_reg=params["entropy_reg"])
            FM.ot_sampler.warn = False
            FM.ot_sampler.custom_prior = prior
            c_p, c_0, mass, chance, dmax = [], [], [], [], []
            for _ in range(args.n_batches):
                get_batch_interpolation(FM, X, X, params["batch_size"], T, device="cpu", params=params, train_idx=[i, j])
                pi, ctx = FM.ot_sampler.last_plan
                b0, b1 = ctx["idx0"], ctx["idx1"]
                import torch
                x0, x1 = torch.from_numpy(X[i][b0]).float(), torch.from_numpy(X[j][b1]).float()
                pi0 = ref.get_map(x0, x1, params=plain)
                p0, p1 = X[i][b0][:, 0], X[j][b1][:, 0]
                P0, P1 = np.repeat(p0, len(p1)), np.tile(p1, len(p0))
                c_p.append(wcorr(P0, P1, pi.ravel()))
                c_0.append(wcorr(P0, P1, pi0.ravel()))
                dmax.append(np.abs(pi / pi.sum() - pi0 / pi0.sum()).max() * pi.size)   # relative to uniform entry
                S = support(prior, i, j, b0, b1)
                if S is not None:
                    keep = S.any(1)
                    pk = pi[keep] / pi[keep].sum()
                    mass.append((pk * S[keep]).sum())
                    chance.append(S[keep].mean())
            name = os.path.basename(os.path.normpath(pdir)).split(".")[0]
            m = f"{np.mean(mass):>11.3f}{np.mean(chance):>8.3f}" if mass else f"{'-':>11}{'-':>8}"
            print(f"  {name:<16}{power:>6g}{np.mean(c_p):>10.3f}{np.mean(c_0):>12.3f}{m}{np.mean(dmax):>13.2e}"
                  f"   failures={FM.ot_sampler.n_plan_failures}")
    print("  (max|d_plan| is relative to a uniform plan entry; ~1e-3 or less means the plans are the same)")


def check_runs(args, a, X, i, j, rows):
    prior = None
    if args.prior:
        prior = CustomPrior(args.prior[0]) if os.path.isdir(args.prior[0]) else CustomPrior.from_matrix(args.prior[0], i, j)
    Qfull = None
    if prior is not None and not isinstance(prior._load(i, j), str):
        Qfull = prior._load(i, j)
    nn = NearestNeighbors(n_neighbors=1).fit(X[j])
    print(f"\nTRAINED ENDPOINTS  time 0 -> {j}" + (f", prior {args.prior[0]}" if Qfull is not None else ""))
    print(f"  {'run':<45}{'pc1_corr':>10}{'on_Q':>8}{'chance':>8}")
    for rd in args.run_dirs:
        z = np.load(os.path.join(rd, "trajectory_points.npz"))
        s_idx, end = z["start_idx"], z["points"][j][:, : X[j].shape[1]]
        rho = spearmanr(X[0][s_idx][:, 0], end[:, 0]).correlation
        line = f"  {os.path.relpath(rd)[-45:]:<45}{rho:>10.3f}"
        if Qfull is not None and i == 0:
            hit = nn.kneighbors(end, return_distance=False)[:, 0]
            R = Qfull[s_idx].toarray() if hasattr(Qfull, "tocsr") else np.asarray(Qfull[s_idx])
            S = R >= 0.5 * R.max(1, keepdims=True)
            line += f"{S[np.arange(len(s_idx)), hit].mean():>8.3f}{S.mean():>8.3f}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--config", default=None, help="REOT custom config (needed for the coupling check)")
    ap.add_argument("--prior", nargs="+", default=[], help="matrix files (.npy/.npz) and/or 'uniform'")
    ap.add_argument("--run_dirs", nargs="+", default=[])
    ap.add_argument("--pair", default=None)
    ap.add_argument("--powers", default="1")
    ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--representation", default="pca")
    args = ap.parse_args()
    np.random.seed(0)

    a = ad.read_h5ad(args.h5ad)
    T = len(a.obs["day"].unique())
    X = process_data(a, None, "celltype" if "celltype" in a.obs else "day", T, representation=args.representation)[0]
    rows = [np.where((a.obs["day"] == d).values)[0] for d in sorted(a.obs["day"].unique())]
    i, j = (0, T - 1) if args.pair is None else tuple(int(x) for x in args.pair.split("-"))
    if args.config and args.prior:
        check_couplings(args, a, X, i, j, T)
    if args.run_dirs:
        check_runs(args, a, X, i, j, rows)


if __name__ == "__main__":
    main()
