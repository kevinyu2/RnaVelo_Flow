#!/usr/bin/env python
"""
Write a test prior matrix for one time pair (default: first -> last time point, the interpolation pair).

  <out>/reverse_pc1.npz   a deliberately nonsensical prior: rank source and target cells by PC1 and prefer
                      pairing the lowest-PC1 source cells with the HIGHEST-PC1 target cells (and vice versa).
                      Q_ij = 1 if |rank_i - (1 - rank_j)| < band, else 0  (ranks scaled to [0, 1]).
                      Plain OT pairs cells with similar PC1 (positive PC1 correlation); a model that obeys
                      this prior pairs them in reverse (negative correlation).

For the neutral control you need no file: pass --prior_matrix uniform (all ones = plain entropic OT).
Your own matrix: any non-negative (n_i x n_j) array, rows = cells of time i, cols = cells of time j, both in
h5ad order within each day; save with np.save("x.npy", Q) or scipy.sparse.save_npz("x.npz", Q).

Usage:
  python make_test_priors.py --h5ad datasets/h5ad_processed_datasets/LARRY_velocity.h5ad --out priors
"""
import argparse
import os

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.stats import rankdata



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", default="priors")
    ap.add_argument("--pair", default=None, help="'i-j' time indices; default first->last")
    ap.add_argument("--representation", default="pca")
    ap.add_argument("--band", type=float, default=0.05, help="half-width of the reversed-rank band")
    args = ap.parse_args()

    a = ad.read_h5ad(args.h5ad)
    days = sorted(a.obs["day"].unique())
    rows = [np.where((a.obs["day"] == d).values)[0] for d in days]
    i, j = (0, len(days) - 1) if args.pair is None else tuple(int(x) for x in args.pair.split("-"))

    pc1 = np.asarray(a.obsm[f"X_{args.representation}"])[:, 0]
    u = (rankdata(pc1[rows[i]]) - 1) / (len(rows[i]) - 1)          # source rank in [0, 1]
    w = (rankdata(pc1[rows[j]]) - 1) / (len(rows[j]) - 1)          # target rank in [0, 1]
    order = np.argsort(1 - w)
    tw = (1 - w)[order]
    r_idx, c_idx = [], []
    for s, us in enumerate(u):                                     # targets with |u_s - (1 - w)| < band
        lo, hi = np.searchsorted(tw, us - args.band), np.searchsorted(tw, us + args.band)
        r_idx.append(np.full(hi - lo, s))
        c_idx.append(order[lo:hi])
    r_idx, c_idx = np.concatenate(r_idx), np.concatenate(c_idx)
    Q = sparse.csr_matrix((np.ones(len(r_idx), np.float32), (r_idx, c_idx)), shape=(len(rows[i]), len(rows[j])))
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "reverse_pc1.npz")
    sparse.save_npz(out, Q)
    print(f"pair {i}->{j} (days {days[i]} -> {days[j]}): wrote {out}, shape {Q.shape}, "
          f"{Q.nnz / Q.shape[0]:.0f} preferred targets per source cell")


if __name__ == "__main__":
    main()
