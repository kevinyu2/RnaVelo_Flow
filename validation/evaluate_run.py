#!/usr/bin/env python
"""
Evaluate ONE trained ContextFlow run against LARRY lineage barcodes.

The run's model (neural_ode_model.pth) is reloaded and real cells are flowed from an earlier time point to a
later one. Time is the day index used in training (sorted unique obs['day']: LARRY day 2 = 0, day 4 = 1,
day 6 = 2). Pairs are chosen from what the model trained on (params_used.json), unless --pairs is given:
  trained       each consecutive training pair             (2->4 model: 2->4;  2+4+6 model: 2->4 and 4->6)
  full_flow     first -> last training day, if > 2 days     (2+4+6 model: 2->6)
  interpolated  first training day -> each held-out day in between, scored against the REAL held-out cells
                (2->6 model with day 4 held out: 2->4)
For each pair, in the 30-PC space the model was trained in:

  d_mean      for every earlier-day cell with >= 1 clone-mate at the later day: distance from its flowed
              position to the MEAN position of its clone-mates at the later day
  d_nearest   distance from its flowed position to its NEAREST clone-mate at the later day
  w2_exact    exact 2-Wasserstein distance between ALL flowed earlier-day cells and ALL real later-day cells
              (optimal transport with squared Euclidean cost; subsampled to --max_w2_source / --max_w2_target
              cells for memory, with a fixed seed). On an "interpolated" pair this is the interpolation score.
  w2_sliced   ContextFlow's own sliced approximation, for reference

Baselines that are not ContextFlow models (moscot, TrajectoryNet) write their flowed positions themselves;
pass that folder as --flowed_dir and the same pairs and metrics are computed from it.

Outputs in <run_dir>/validation/ (or --out):
  lineage_cells.csv   one row per (pair, cell): pair_type, cell_id, n_mates, d_mean, d_nearest
  summary.json        per pair: pair_type, means/medians, w2_exact, w2_sliced, cell counts
  flowed_<pair>.npz   flowed positions of all earlier-day cells (cell_ids, start, end)

Usage (from the repo root):
  python validation/evaluate_run.py --h5ad datasets/h5ad_processed_datasets/LARRY_velocity.h5ad \
      --run_dir experiment_figures/prior_test/use_all_data_False_LARRY/no_prior/larry_EOT
"""
import argparse
import json
import os
import sys

import anndata as ad
import numpy as np
import ot
import pandas as pd
import torch
from scipy import sparse
from torchdyn.core import NeuralODE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from src.ode_helper_functions import ConditionalODEVectorField                      # noqa: E402
from torchcfm.models import MLP, GradModel, Graph_like_transformer                  # noqa: E402

MODEL_REGISTRY = {"mlp": MLP, "graph_like_transformer": Graph_like_transformer, "gradmodel": GradModel}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True, help="the h5ad the run was trained on")
    ap.add_argument("--run_dir", required=True, help="folder with neural_ode_model.pth and params_used.json")
    ap.add_argument("--pairs", default=None, help="override automatic pairs, e.g. '0-1,1-2,0-2'")
    ap.add_argument("--out", default=None, help="default: <run_dir>/validation")
    ap.add_argument("--max_w2_source", type=int, default=5000)
    ap.add_argument("--max_w2_target", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=100, help="ODE time points per pair (only the endpoint is used)")
    ap.add_argument("--batch", type=int, default=4096, help="cells integrated at once")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flowed_dir", default=None,
                    help="score precomputed positions instead of a ContextFlow model (baselines such as moscot): "
                         "a folder of flowed_<a>_to_<b>.npz (cell_ids, start, end); pairs without a file are "
                         "skipped. --run_dir still needs params_used.json (representation, cli.train_idx/test_idx)")
    return ap.parse_args()


def load_model(run_dir, dim, device):
    params = json.load(open(os.path.join(run_dir, "params_used.json")))
    if params.get("use_celltype_conditional", False):
        raise SystemExit("celltype-conditional runs are not supported by this script")
    model = MODEL_REGISTRY[params["cfm_model"].lower()](dim=dim, out_dim=dim, time_varying=params["time_varying"],
                                                         w=params["w"]).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "neural_ode_model.pth"), map_location=device))
    model.eval()
    node = NeuralODE(ConditionalODEVectorField(model, 0, dim), solver="dopri5", sensitivity="adjoint")
    return node, params


def flow(node, X, t0, t1, steps, batch, device):
    out = np.empty_like(X, dtype=np.float32)
    t_span = torch.linspace(float(t0), float(t1), steps)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            x = torch.from_numpy(X[s:s + batch]).float().to(device)
            out[s:s + batch] = node.trajectory(x, t_span=t_span)[-1].cpu().numpy()
    return out


def exact_w2(A, B, rng, max_a, max_b):
    a = A if len(A) <= max_a else A[rng.choice(len(A), max_a, replace=False)]
    b = B if len(B) <= max_b else B[rng.choice(len(B), max_b, replace=False)]
    M = ot.dist(a.astype(np.float64), b.astype(np.float64), metric="sqeuclidean")
    cost = ot.emd2(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)), M, numItermax=10_000_000)
    return float(np.sqrt(cost)), len(a), len(b)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    out = args.out or os.path.join(args.run_dir, "validation")
    os.makedirs(out, exist_ok=True)

    a = ad.read_h5ad(args.h5ad)
    days = sorted(a.obs["day"].unique())
    rows = [np.where((a.obs["day"] == d).values)[0] for d in days]
    rep = json.load(open(os.path.join(args.run_dir, "params_used.json")))["representation"]
    X = np.asarray(a.obsm[f"X_{rep}"], dtype=np.float32)
    if args.flowed_dir:
        node, params = None, json.load(open(os.path.join(args.run_dir, "params_used.json")))
    else:
        node, params = load_model(args.run_dir, X.shape[1], device)
    if "X_clone" not in a.obsm:
        raise SystemExit("obsm['X_clone'] missing: lineage metrics need clone barcodes")
    C = a.obsm["X_clone"]
    C = ((sparse.csr_matrix(C) if not sparse.issparse(C) else C.tocsr()) > 0).astype(np.float32)
    cli = params.get("cli", {})
    train_idx = sorted(cli.get("train_idx") or range(len(days)))
    held_out = sorted(cli.get("test_idx") or [])
    if args.pairs:
        pair_list = [(tuple(int(x) for x in p.split("-")), "manual") for p in args.pairs.split(",")]
    else:
        pair_list = [((a_, b_), "trained") for a_, b_ in zip(train_idx[:-1], train_idx[1:])]
        if len(train_idx) > 2:
            pair_list.append(((train_idx[0], train_idx[-1]), "full_flow"))
        pair_list += [((train_idx[0], h), "interpolated") for h in held_out if train_idx[0] < h < train_idx[-1]]
    print(f"run: {args.run_dir}\ndevice: {device}; days {[float(d) for d in days]} -> time index {list(range(len(days)))}; "
          f"trained on {train_idx}, held out {held_out or 'none'}")

    cell_rows, summary = [], {}
    for (i, j), ptype in pair_list:
        name = f"{days[i]:g}->{days[j]:g}"
        r0, r1 = rows[i], rows[j]
        if node is None:
            f = os.path.join(args.flowed_dir, f"flowed_{days[i]:g}_to_{days[j]:g}.npz")
            if not os.path.exists(f):
                print(f"  {name} [{ptype}]: no {os.path.basename(f)} in --flowed_dir, skipped")
                continue
            z = np.load(f, allow_pickle=False)
            if not np.array_equal(z["cell_ids"].astype(str), a.obs_names[r0].astype(str).values):
                raise SystemExit(f"{f}: cell_ids do not match the day-{days[i]:g} cells of the h5ad")
            end = np.asarray(z["end"], dtype=np.float32)
        else:
            end = flow(node, X[r0], i, j, args.steps, args.batch, device)
        np.savez_compressed(os.path.join(out, f"flowed_{days[i]:g}_to_{days[j]:g}.npz"),
                            cell_ids=a.obs_names[r0].astype(str).values, start=X[r0], end=end)

        M = (C[r0] @ C[r1].T).tocsr()             # clone-mates of each earlier cell among later cells
        M.data[:] = 1.0
        n_mates = np.asarray(M.sum(1)).ravel().astype(int)
        has = np.where(n_mates > 0)[0]
        Xb = X[r1]
        d_mean = np.empty(len(has))
        d_near = np.empty(len(has))
        for k, rr in enumerate(has):
            mates = M.indices[M.indptr[rr]:M.indptr[rr + 1]]
            diff = Xb[mates] - end[rr]
            d = np.sqrt((diff ** 2).sum(1))
            d_near[k] = d.min()
            d_mean[k] = np.linalg.norm(Xb[mates].mean(0) - end[rr])
        cell_rows.append(pd.DataFrame({"pair": name, "cell_id": a.obs_names[r0[has]].astype(str),
                                       "n_mates": n_mates[has], "d_mean": d_mean, "d_nearest": d_near}))

        w2, n_a, n_b = exact_w2(end, Xb, rng, args.max_w2_source, args.max_w2_target)
        w2s = float(ot.sliced.sliced_wasserstein_distance(end, Xb, n_projections=200, p=2, seed=args.seed))
        summary[name] = {
            "time_indices": [i, j], "pair_type": ptype, "later_day_held_out": j in held_out,
            "n_cells_with_clone_mates": int(len(has)), "n_earlier_cells": int(len(r0)),
            "mean_d_mean": float(d_mean.mean()), "median_d_mean": float(np.median(d_mean)),
            "mean_d_nearest": float(d_near.mean()), "median_d_nearest": float(np.median(d_near)),
            "w2_exact": w2, "w2_exact_n_flowed": n_a, "w2_exact_n_real": n_b, "w2_sliced": w2s,
        }
        s = summary[name]
        print(f"  {name} [{ptype}]: {len(has)} cells with clone-mates | "
              f"mean d_mean {s['mean_d_mean']:.3f} | mean d_nearest {s['mean_d_nearest']:.3f} | "
              f"W2 exact {w2:.3f} (sliced {w2s:.3f})")

    cells = pd.concat(cell_rows, ignore_index=True)
    cells.insert(1, "pair_type", cells["pair"].map({k: v["pair_type"] for k, v in summary.items()}))
    cells.to_csv(os.path.join(out, "lineage_cells.csv"), index=False)
    json.dump({"run_dir": os.path.abspath(args.run_dir), "h5ad": os.path.abspath(args.h5ad), "pairs": summary},
              open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(f"wrote {out}/lineage_cells.csv and summary.json")


if __name__ == "__main__":
    main()
