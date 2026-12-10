#!/usr/bin/env python
"""
Matrix method: velocity walk.

Each source cell walks through the 30-PC space by following the velocity field, re-reading the local velocity
at every step, so the path can turn (e.g. at a branch point):

  start at the cell's own position
  repeat n times:
      v_bar = mean (log-corrected) velocity of the --knn (default 10) nearest ORIGINAL cells, all days pooled
      move:  x <- x + h * v_bar
      stop early if the nearest original cell is now farther than the --stop_pct (default 99.5th) percentile
      of every cell's distance to its own nearest neighbour (computed once, all days pooled): the walk has
      left the data. The position reached at that point is kept as the end of the walk.

  n = round(d * T / h), with d = days between the two time points and T = walk time per day,
  so a 4-day pair (2->6) walks twice as long as a 2-day pair (2->4) with the same step size h.

The walk's net displacement e_i - x_i then replaces the velocity in the cosine prior
(matrix_methods/velocity_cosine.py):  Q_ij = exp(kappa * (cos(e_i - x_i, x_j - x_i) - 1)).
A cell whose walk did not move gets a constant row (no preference).

T and h are in velocity's own (arbitrary) units. Run with --scales_only first: it prints the typical velocity
size and nearest-neighbour distance, and a suggested range for h.

Outputs (prior folder --out): one matrix per pair (2->4, 4->6, 2->6) plus walk_<i>_<j>.npz with each source
cell's endpoint, steps taken and whether it stopped early, for inspection.

Usage (from the repo root):
  python matrix_methods/velocity_walk.py --scales_only
  python matrix_methods/velocity_walk.py --T 1.0 --h 0.1 --out priors/velocity_walk_T1_h0.1
"""
import argparse
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from matrix_methods.common import (DEFAULT_H5AD, DEFAULT_VELOCITY_H5AD, all_pairs, load_cells,  # noqa: E402
                                   load_velocity_pca, save_method)
from matrix_methods.velocity_cosine import cosine_prior  # noqa: E402


def walk(start, V, nn_index, n_steps, h, knn, stop_dist):
    """Walk every start point n_steps times along the kNN-averaged velocity field.

    Returns endpoints, steps taken per cell, and a flag for cells stopped by the distance rule."""
    pos = start.copy()
    steps = np.zeros(len(pos), dtype=int)
    stopped = np.zeros(len(pos), dtype=bool)
    for _ in range(n_steps):
        act = np.where(~stopped)[0]
        if len(act) == 0:
            break
        _, idx = nn_index.kneighbors(pos[act], n_neighbors=knn)
        pos[act] += h * V[idx].mean(1)                      # move along the local mean velocity
        steps[act] += 1
        d1, _ = nn_index.kneighbors(pos[act], n_neighbors=1)
        stopped[act[d1[:, 0] > stop_dist]] = True             # left the data: stop here
    return pos, steps, stopped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=DEFAULT_H5AD, help="training h5ad (datasets/prepare_larry.py output)")
    ap.add_argument("--velocity_h5ad", default=DEFAULT_VELOCITY_H5AD, help="scVelo output (compute_velocity.py)")
    ap.add_argument("--kind", default="log", choices=["log", "plain"], help="velocity projection into PCA")
    ap.add_argument("--T", type=float, help="walk time per day (velocity units)")
    ap.add_argument("--h", type=float, help="step size")
    ap.add_argument("--knn", type=int, default=10, help="original cells averaged for the local velocity")
    ap.add_argument("--stop_pct", type=float, default=99.5,
                    help="stop when the nearest original cell is farther than this percentile of nearest-neighbour distances")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--out", default=None, help="prior folder (default priors/velocity_walk_T<T>_h<h>)")
    ap.add_argument("--representation", default="pca")
    ap.add_argument("--scales_only", action="store_true", help="print the data's scales and a suggested h range, then exit")
    args = ap.parse_args()

    a, days, rows, ids, X = load_cells(args.h5ad, args.representation)
    V = load_velocity_pca(args.velocity_h5ad, a.obs_names, X.shape[1], kind=args.kind)
    nn_index = NearestNeighbors().fit(X)
    d_nn = nn_index.kneighbors(X, n_neighbors=2)[0][:, 1]          # each cell's nearest OTHER cell
    stop_dist = float(np.percentile(d_nn, args.stop_pct))
    vnorm = np.linalg.norm(V, axis=1)
    med_v, med_nn = float(np.median(vnorm[vnorm > 0])), float(np.median(d_nn))
    gap = [float(np.linalg.norm(X[rows[k + 1]].mean(0) - X[rows[k]].mean(0))) for k in range(len(days) - 1)]
    print(f"cells {len(X)}, PCs {X.shape[1]}, velocity '{args.kind}'")
    print(f"  median |velocity|                 {med_v:.4g}")
    print(f"  median nearest-neighbour distance {med_nn:.4g};  stop distance ({args.stop_pct}th pct) {stop_dist:.4g}")
    for k, g in enumerate(gap):
        print(f"  population-mean shift {days[k]:g}->{days[k + 1]:g}: {g:.4g} "
              f"(= {g / (days[k + 1] - days[k]):.4g} per day)")
    h_unit = med_nn / med_v
    t_unit = np.mean([g / (days[k + 1] - days[k]) for k, g in enumerate(gap)]) / med_v
    print(f"  one step of h = {h_unit:.3g} moves a median-speed cell one nearest-neighbour distance;")
    print(f"    suggested h range (0.25x to 1x of that): {0.25 * h_unit:.3g} .. {h_unit:.3g}")
    print(f"  T = {t_unit:.3g} per day moves a median-speed cell as far as the population means shift per day")
    print(f"    (if velocity pointed straight along that shift); try e.g. {0.5 * t_unit:.3g}, {t_unit:.3g}, {2 * t_unit:.3g}")
    if args.scales_only:
        return
    if args.T is None or args.h is None:
        raise SystemExit("--T and --h are required (or use --scales_only)")
    out = args.out or f"priors/velocity_walk_T{args.T:g}_h{args.h:g}"
    os.makedirs(out, exist_ok=True)

    def build(i, j):
        d = float(days[j] - days[i])
        n = int(round(d * args.T / args.h))
        if n > 2000:
            print(f"  warning: {n} steps for {days[i]:g}->{days[j]:g}; this will be slow")
        end, steps, stopped = walk(X[rows[i]], V, nn_index, n, args.h, args.knn, stop_dist)
        disp = end - X[rows[i]]
        np.savez_compressed(os.path.join(out, f"walk_{i}_{j}.npz"), cell_ids=ids[i], start=X[rows[i]], end=end,
                            steps=steps, stopped_early=stopped, n_steps=n)
        v0 = V[rows[i]]
        cos_turn = (disp * v0).sum(1) / np.maximum(np.linalg.norm(disp, axis=1) * np.linalg.norm(v0, axis=1), 1e-12)
        print(f"  {days[i]:g}->{days[j]:g}: d = {d:g} days, n = {n} steps of h = {args.h:g}; "
              f"{stopped.mean():.1%} stopped early (median {np.median(steps):.0f} steps taken); "
              f"median displacement {np.median(np.linalg.norm(disp, axis=1)):.3g}; "
              f"median cos(walk direction, starting velocity) {np.median(cos_turn):.2f}", flush=True)
        return cosine_prior(X[rows[i]], disp, X[rows[j]], args.kappa)

    save_method(out, all_pairs(len(days)), build, ids, days,
                description=f"velocity walk prior: T={args.T:g}/day, h={args.h:g}, knn={args.knn}, "
                            f"stop at {args.stop_pct}th pct NN distance; cosine of walk displacement, kappa={args.kappa}")


if __name__ == "__main__":
    main()
