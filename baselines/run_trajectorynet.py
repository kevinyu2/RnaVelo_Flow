#!/usr/bin/env python
"""
TrajectoryNet baseline (Tong et al. 2020) for ONE model -> results/<method>/<model>/flowed/  [`trajectorynet` env]

TrajectoryNet is a continuous normalizing flow trained by maximum likelihood on all time points at once. With
--vecint W it adds its RNA-velocity regulariser: -W * mean cosine(flow direction, velocity) at observed cells.
It runs in the same 30-PC space (obsm['X_pca'], no whitening) that ContextFlow is trained and evaluated in.

Steps (each skipped if already done, unless --force):
  1. input   <run>/tnet/input.npz: pcs = X_pca of the model's days, sample_labels = 0..K-1 (consecutive days),
             delta_pcs = obsm[--velocity_key] (only with --vecint)
  2. train   python -m TrajectoryNet.main ...   (checkpoint <run>/tnet/checkpt.pth, log <run>/tnet/logs)
  3. flow    real earlier-day cells pushed forward with the trained flow, saved as
             <run>/flowed/flowed_<a>_to_<b>.npz, plus <run>/params_used.json for evaluate_run.py --flowed_dir

Models (same as validation/run_method.py):
  2-4, 4-6      two days, labels 0,1
  2-4-6         three days: pairs 2->4, 4->6 and the full flow 2->6
  2-6_interp4   all three days with --leaveout_timepoint 1, TrajectoryNet's own hold-out: day 4 keeps its time
                slot, its likelihood term gets weight 0. Its velocity term would still use day-4 cells, so the
                day-4 velocities are set to zero in the input (cosine with a zero vector is 0: no signal).
                Pairs: 2->6 and the interpolated 2->4.

Direction: TrajectoryNet integrates data backwards to its base distribution; moving cells forward from day
label a to b applies its sampling steps for int_tps[a+1..b] (as its own sample_fn does from the base).

Usage (repo root, trajectorynet env, GPU node):
  python baselines/run_trajectorynet.py --model 2-4 --method trajectorynet
  python baselines/run_trajectorynet.py --model 2-4 --method trajectorynet_velo_w1 --vecint 1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

REVERSE = True   # forward in biological time (training maps later -> earlier with reverse=False)
MODELS = {"2-4": ([0, 1], []), "4-6": ([1, 2], []), "2-6_interp4": ([0, 2], [1]), "2-4-6": ([0, 1, 2], [])}


def train_argv(args, npz, save, leaveout):
    argv = ["--dataset", npz, "--embedding_name", "pcs", "--max_dim", str(args.max_dim),
            "--niters", str(args.niters), "--batch_size", str(args.batch_size), "--lr", str(args.lr),
            "--save", save, "--val_freq", str(args.val_freq), "--save_freq", str(args.niters),
            "--viz_freq", str(10 ** 9)]
    if leaveout is not None:
        argv += ["--leaveout_timepoint", str(leaveout)]
    if args.vecint:
        argv += ["--vecint", str(args.vecint)]
    return argv + args.extra


def flow_cells(argv, X0, a, b, device, batch):
    """Push X0 (cells at day label a) forward to label b with the trained model in argv['--save']."""
    import torch
    from TrajectoryNet import dataset
    from TrajectoryNet.parse import parser
    from TrajectoryNet.train_misc import build_model_tabular, create_regularization_fns, set_cnf_options
    targs = parser.parse_args(argv)
    targs.data = dataset.SCData.factory(targs.dataset, targs)
    targs.timepoints = targs.data.get_unique_times()
    targs.int_tps = (np.arange(max(targs.timepoints) + 1) + 1.0) * targs.time_scale
    reg_fns, _ = create_regularization_fns(targs)
    model = build_model_tabular(targs, targs.data.get_shape()[0], reg_fns).to(device)
    set_cnf_options(targs, model)
    state = torch.load(os.path.join(targs.save, "checkpt.pth"), map_location=device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    out = np.empty_like(X0, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X0), batch):
            x = torch.from_numpy(X0[s:s + batch]).float().to(device)
            logp = torch.zeros(len(x), 1, device=device)   # without it TrajectoryNet ignores integration_times
            for k in range(a + 1, b + 1):
                it = float(targs.int_tps[k])
                x, logp = model(x, logp, integration_times=torch.tensor([it - targs.time_scale, it]).float().to(device),
                                reverse=REVERSE)
            out[s:s + batch] = x.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--method", default="trajectorynet", help="folder name under --results")
    ap.add_argument("--h5ad", default="datasets/h5ad_processed_datasets/LARRY_velocity.h5ad")
    ap.add_argument("--results", default="results")
    ap.add_argument("--vecint", type=float, default=None, help="velocity regularisation weight (omit: none)")
    ap.add_argument("--velocity_key", default="velocity_pca", help="obsm key of velocity in the PCA space")
    ap.add_argument("--niters", type=int, default=10000, help="TrajectoryNet default")
    ap.add_argument("--batch_size", type=int, default=1000, help="cells per time point per step (default)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_freq", type=int, default=100, help="checkpt.pth is rewritten at every validation")
    ap.add_argument("--flow_batch", type=int, default=4096)
    ap.add_argument("--force", action="store_true", help="retrain and reflow")
    ap.add_argument("extra", nargs="*", help="after --: passed to TrajectoryNet.main unchanged")
    args = ap.parse_args()

    import anndata as ad
    a = ad.read_h5ad(args.h5ad)
    days = [float(d) for d in sorted(a.obs["day"].unique())]
    if len(days) != 3:
        raise SystemExit(f"model set assumes 3 time points; found {days}")
    tr, te = MODELS[args.model]
    use = sorted(tr + te)                                  # days in the input file (held-out day keeps its slot)
    name = "-".join(f"{days[i]:g}" for i in tr) + "".join(f"_interp{days[i]:g}" for i in te)
    run = os.path.join(os.path.abspath(args.results), args.method, name)
    tdir = os.path.join(run, "tnet")
    os.makedirs(tdir, exist_ok=True)
    X = np.asarray(a.obsm["X_pca"], dtype=np.float32)
    args.max_dim = X.shape[1]
    dayv = a.obs["day"].astype(float).values
    rows = {i: np.where(dayv == days[i])[0] for i in use}
    label = {i: k for k, i in enumerate(use)}               # day index -> TrajectoryNet label 0..K-1
    leaveout = label[te[0]] if te else None

    # 1. input
    npz = os.path.join(tdir, "input.npz")
    if args.force or not os.path.exists(npz):
        order = np.concatenate([rows[i] for i in use])
        z = {"pcs": X[order], "sample_labels": np.concatenate([np.full(len(rows[i]), label[i]) for i in use])}
        if args.vecint:
            V = np.asarray(a.obsm[args.velocity_key], dtype=np.float32)[order].copy()
            if V.shape[1] != X.shape[1]:
                raise SystemExit(f"{args.velocity_key} has {V.shape[1]} dims, X_pca has {X.shape[1]}")
            for i in te:                                    # no held-out velocity information
                V[z["sample_labels"] == label[i]] = 0.0
            z["delta_pcs"] = V
        np.savez(npz, **z)
        print(f"[{args.method}] {name}: input {npz} | days {[days[i] for i in use]} -> labels "
              f"{[label[i] for i in use]} | held out label {leaveout} | velocity {'yes' if args.vecint else 'no'}",
              flush=True)

    # 2. train
    argv = train_argv(args, npz, tdir, leaveout)
    done = os.path.join(tdir, "train_done.json")
    if args.force or not os.path.exists(done):
        cmd = [sys.executable, "-m", "TrajectoryNet.main", *argv]
        print(f"[{args.method}] {name}: training: {' '.join(cmd)}", flush=True)
        t = time.time()
        subprocess.run(cmd, check=True)
        json.dump({"argv": argv, "seconds": time.time() - t}, open(done, "w"), indent=2)
        print(f"[{args.method}] {name}: trained in {(time.time() - t) / 3600:.2f} h", flush=True)
    else:
        print(f"[{args.method}] {name}: model exists, not retraining")

    # 3. flow: trained consecutive pairs, full flow, interpolated held-out day
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = list(zip(tr[:-1], tr[1:]))
    if len(tr) > 2:
        pairs.append((tr[0], tr[-1]))
    pairs += [(tr[0], h) for h in te if tr[0] < h < tr[-1]]
    fdir = os.path.join(run, "flowed")
    os.makedirs(fdir, exist_ok=True)
    for i, j in pairs:
        t = time.time()
        end = flow_cells(argv, X[rows[i]], label[i], label[j], device, args.flow_batch)
        np.savez_compressed(os.path.join(fdir, f"flowed_{days[i]:g}_to_{days[j]:g}.npz"),
                            cell_ids=np.asarray(a.obs_names[rows[i]], dtype=str), start=X[rows[i]], end=end)
        s = end.mean(0) - X[rows[i]].mean(0)
        r = X[rows[j]].mean(0) - X[rows[i]].mean(0)
        print(f"  flowed {days[i]:g}->{days[j]:g}: {len(end)} cells, {time.time() - t:.0f}s | mean shift "
              f"{np.linalg.norm(s):.3f} vs real {np.linalg.norm(r):.3f} | cosine(shift, real shift) "
              f"{s @ r / (np.linalg.norm(s) * np.linalg.norm(r) + 1e-12):+.2f}  (should be clearly > 0)", flush=True)
    json.dump({"representation": "pca", "method": args.method, "vecint": args.vecint,
               "cli": {"train_idx": tr, "test_idx": te}, "trajectorynet_argv": argv},
              open(os.path.join(run, "params_used.json"), "w"), indent=2)
    print(f"[{args.method}] {name}: wrote {fdir}")


if __name__ == "__main__":
    main()
