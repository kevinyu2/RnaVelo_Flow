#!/usr/bin/env python
"""
Write two test matrix methods, each a prior folder with one matrix per time pair (2->4, 4->6, 2->6 for LARRY),
so every model (2->4, 4->6, 2->6 interpolation, 2+4+6) finds the pairs it trains on:

  <out>/uniform/       neutral prior (all ones) for every pair. Must reproduce plain entropic OT exactly: a control.
  <out>/reverse_pc1/   deliberately nonsensical prior: rank source and target cells by PC1 and prefer pairing the
                       lowest-PC1 source cells with the HIGHEST-PC1 target cells (and vice versa):
                       Q_ij = 1 if |rank_i - (1 - rank_j)| < band, else 0  (ranks scaled to [0, 1]).

Your own matrix method: write a folder the same way, with src.custom_prior.save_prior(folder, Q, i, j, ...) for
each time pair (i, j); Q is any non-negative (n_i x n_j) array, rows = cells of time i, cols = cells of time j,
both in h5ad order within each day.

Usage:
  python make_test_priors.py --h5ad datasets/h5ad_processed_datasets/LARRY_velocity.h5ad --out priors
"""
import argparse
import os

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from src.custom_prior import save_prior



def reverse_band(pc1_src, pc1_tgt, band):
    u = (rankdata(pc1_src) - 1) / (len(pc1_src) - 1)          # source rank in [0, 1]
    w = (rankdata(pc1_tgt) - 1) / (len(pc1_tgt) - 1)          # target rank in [0, 1]
    order = np.argsort(1 - w)
    tw = (1 - w)[order]
    r_idx, c_idx = [], []
    for s_, us in enumerate(u):                               # targets with |u_s - (1 - w)| < band
        lo, hi = np.searchsorted(tw, us - band), np.searchsorted(tw, us + band)
        r_idx.append(np.full(hi - lo, s_))
        c_idx.append(order[lo:hi])
    r_idx, c_idx = np.concatenate(r_idx), np.concatenate(c_idx)
    return sparse.csr_matrix((np.ones(len(r_idx), np.float32), (r_idx, c_idx)), shape=(len(u), len(w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", default="priors")
    ap.add_argument("--pairs", default="all", help="'all' = every consecutive pair + first->last, or e.g. '0-1,0-2'")
    ap.add_argument("--representation", default="pca")
    ap.add_argument("--band", type=float, default=0.05, help="half-width of the reversed-rank band")
    args = ap.parse_args()

    a = ad.read_h5ad(args.h5ad)
    days = sorted(a.obs["day"].unique())
    T = len(days)
    rows = [np.where((a.obs["day"] == d).values)[0] for d in days]
    ids = {k: a.obs_names[r].astype(str).values for k, r in enumerate(rows)}
    if args.pairs == "all":
        pairs = [(k, k + 1) for k in range(T - 1)] + ([(0, T - 1)] if T > 2 else [])
    else:
        pairs = [tuple(int(x) for x in p.split("-")) for p in args.pairs.split(",")]
    pc1 = np.asarray(a.obsm[f"X_{args.representation}"])[:, 0]

    for i, j in pairs:
        save_prior(os.path.join(args.out, "uniform"), "uniform", i, j, cell_ids_by_time=ids, days=days,
                   description="uniform (neutral) prior")
        Q = reverse_band(pc1[rows[i]], pc1[rows[j]], args.band)
        save_prior(os.path.join(args.out, "reverse_pc1"), Q, i, j, cell_ids_by_time=ids, days=days,
                   description=f"reverse PC1 ranking, band={args.band}")
        print(f"pair {i}->{j} (days {days[i]:g} -> {days[j]:g}): reverse_pc1 shape {Q.shape}, "
              f"{Q.nnz / Q.shape[0]:.0f} preferred targets per source cell")
    print(f"wrote {args.out}/uniform and {args.out}/reverse_pc1")


if __name__ == "__main__":
    main()
