#!/usr/bin/env python
"""
moscot (static optimal transport) baseline -> results/<method>/<model>/flowed/  [run in the `moscot` env]

For each model, moscot's TemporalProblem solves an entropic OT coupling between consecutive TRAINING days
in the same PCA (obsm['X_pca'], 30 PCs) that ContextFlow trains and is evaluated in. Each earlier-day cell
is then "flowed" to the coupling-weighted mean of the later-day cells it is coupled to (barycentric
projection), and the positions are saved in the format evaluate_run.py reads with --flowed_dir.

  2-4          coupling 2->4                       -> pair 2->4
  4-6          coupling 4->6                       -> pair 4->6
  2-6_interp4  coupling 2->6 (day 4 left out)      -> pair 2->6 only: static OT gives no cells at
                                                      an intermediate time, so no interpolated pair
  2-4-6        couplings 2->4 and 4->6             -> pairs 2->4, 4->6, and full flow 2->6 by chaining
                                                      the two couplings (row-normalised T24 @ T46)

Each model folder also gets params_used.json (representation + train/held-out days), which evaluate_run.py
uses to pick the pairs, exactly as for a ContextFlow run. Then, in the rnavelo env:
  python validation/evaluate_run.py --h5ad <h5ad> --run_dir results/moscot/2-4 --flowed_dir results/moscot/2-4/flowed

Usage (repo root):
  python baselines/run_moscot.py --h5ad datasets/h5ad_processed_datasets/LARRY_velocity.h5ad --method moscot
"""
import argparse
import json
import os
import time

import anndata as ad
import numpy as np
import pandas as pd

# same model set and day-index convention as validation/run_method.py
MODELS = {"2-4": ([0, 1], []), "4-6": ([1, 2], []), "2-6_interp4": ([0, 2], [1]), "2-4-6": ([0, 1, 2], [])}


def model_name(key, days):
    tr, te = MODELS[key]
    return "-".join(f"{days[i]:g}" for i in tr) + "".join(f"_interp{days[i]:g}" for i in te)


def solve_pair(a, d0, d1, args):
    """Row-normalised dense coupling (n_d0 x n_d1) from moscot, cells in adata order within each day."""
    from moscot.problems.time import TemporalProblem
    sub = a[a.obs["day"].isin([d0, d1])].copy()
    sub.obs["day"] = pd.Categorical(sub.obs["day"].astype(float))
    tp = TemporalProblem(sub).prepare(time_key="day", joint_attr={"attr": "obsm", "key": "X_pca"})
    solve_kw = dict(epsilon=args.epsilon, tau_a=args.tau_a, tau_b=args.tau_b, scale_cost=args.scale_cost,
                    max_iterations=args.max_iterations)
    if args.batch_size:
        solve_kw["batch_size"] = args.batch_size
    t = time.time()
    tp = tp.solve(**solve_kw)
    (key, sol), = tp.solutions.items()
    T = np.asarray(sol.transport_matrix, dtype=np.float64)
    # moscot keeps each day's cells in adata order; check that the coupling matches our row order
    src = tp[key].adata_src.obs_names
    tgt = tp[key].adata_tgt.obs_names
    if not (list(src) == list(a.obs_names[a.obs["day"] == d0]) and list(tgt) == list(a.obs_names[a.obs["day"] == d1])):
        raise SystemExit(f"moscot cell order differs from the h5ad for {d0}->{d1}")
    rs = T.sum(1, keepdims=True)
    n_zero = int((rs.ravel() <= 0).sum())
    print(f"  {d0:g}->{d1:g}: {T.shape[0]}x{T.shape[1]} coupling | converged {bool(sol.converged)} | "
          f"{time.time() - t:.0f}s | rows with zero mass: {n_zero}", flush=True)
    if not sol.converged:
        print("  WARNING: Sinkhorn did not converge; consider larger --epsilon or --max_iterations", flush=True)
    return T / np.where(rs > 0, rs, 1.0), bool(sol.converged)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default="datasets/h5ad_processed_datasets/LARRY_velocity.h5ad")
    ap.add_argument("--results", default="results")
    ap.add_argument("--method", default="moscot", help="folder name under --results")
    ap.add_argument("--models", default=None, help=f"comma list of {list(MODELS)} (default: all)")
    ap.add_argument("--epsilon", type=float, default=1e-3, help="entropic regularisation (moscot default)")
    ap.add_argument("--tau_a", type=float, default=1.0, help="source marginal: 1 = balanced (no growth)")
    ap.add_argument("--tau_b", type=float, default=1.0, help="target marginal: 1 = balanced")
    ap.add_argument("--scale_cost", default="mean", help="moscot cost scaling (default 'mean')")
    ap.add_argument("--max_iterations", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=None, help="compute costs online in batches (memory)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    a = ad.read_h5ad(args.h5ad)
    pcs = np.asarray(a.obsm["X_pca"], dtype=np.float32)   # moscot needs some .X; the PCs are all it uses
    a = ad.AnnData(X=pcs, obs=a.obs[["day"]].copy(), obsm={"X_pca": pcs})
    days = [float(d) for d in sorted(a.obs["day"].unique())]
    if len(days) != 3:
        raise SystemExit(f"model set assumes 3 time points; found {days}")
    X = a.obsm["X_pca"]
    rows = {d: np.where((a.obs["day"] == d).values)[0] for d in days}
    mdir = os.path.join(os.path.abspath(args.results), args.method)
    os.makedirs(mdir, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("force", "models", "results")}
    json.dump({"method": args.method, "description": "moscot TemporalProblem, barycentric projection",
               **settings, "h5ad": os.path.abspath(args.h5ad)}, open(os.path.join(mdir, "method.json"), "w"), indent=2)

    cache = {}   # (i, j) -> coupling, shared between models (same pair = same problem)
    for key in (args.models.split(",") if args.models else MODELS):
        tr, te = MODELS[key]
        name = model_name(key, days)
        out = os.path.join(mdir, name)
        fdir = os.path.join(out, "flowed")
        if os.path.isdir(fdir) and os.listdir(fdir) and not args.force:
            print(f"[{args.method}] {name}: flowed positions exist, skipping (use --force)")
            continue
        os.makedirs(fdir, exist_ok=True)
        print(f"[{args.method}] {name}: train days {[f'{days[i]:g}' for i in tr]}, "
              f"held out {[f'{days[i]:g}' for i in te] or 'none'}")
        Ts, conv = {}, {}
        for i, j in zip(tr[:-1], tr[1:]):
            if (i, j) not in cache:
                cache[(i, j)] = solve_pair(a, days[i], days[j], args)
            Ts[(i, j)], conv[f"{days[i]:g}->{days[j]:g}"] = cache[(i, j)]
        if len(tr) > 2:                                   # chained full flow first -> last
            T = Ts[(tr[0], tr[1])]
            for i, j in zip(tr[1:-1], tr[2:]):
                T = T @ Ts[(i, j)]
            Ts[(tr[0], tr[-1])] = T
        for (i, j), T in Ts.items():
            r0, r1 = rows[days[i]], rows[days[j]]
            np.savez_compressed(os.path.join(fdir, f"flowed_{days[i]:g}_to_{days[j]:g}.npz"),
                                cell_ids=np.asarray(a.obs_names[r0], dtype=str), start=X[r0],
                                end=(T @ X[r1]).astype(np.float32))
        json.dump({"representation": "pca", "method": args.method, "converged": conv,
                   "cli": {"train_idx": tr, "test_idx": te}},
                  open(os.path.join(out, "params_used.json"), "w"), indent=2)
        print(f"  wrote {fdir} ({len(Ts)} pairs)", flush=True)


if __name__ == "__main__":
    main()
