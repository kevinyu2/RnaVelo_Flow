#!/usr/bin/env python
"""
Train and evaluate every model for ONE matrix method, into  <results>/<method>/<model>/ .

Models (time index = position in sorted obs['day']; LARRY: day 2 = 0, day 4 = 1, day 6 = 2):
  2-4            trains on days 2, 4            -> needs prior pair 0->1
  4-6            trains on days 4, 6            -> needs prior pair 1->2
  2-6_interp4    trains on days 2, 6, day 4 held out (interpolation) -> needs prior pair 0->2
  2-4-6          trains on days 2, 4, 6         -> needs prior pairs 0->1 and 1->2
Each model folder gets the trained model and ContextFlow's own outputs, then validation/ from evaluate_run.py.

Matrix method = a prior folder written with src.custom_prior.save_prior (one matrix per time pair). A model
whose pairs are missing from the folder is skipped with a message. Leave out --prior_dir for the no-prior
baseline (run it once as its own method, e.g. --method no_prior).

Standalone:
  python validation/run_method.py --method reverse_pc1 --prior_dir priors/reverse_pc1
  python validation/run_method.py --method no_prior
From a matrix-building script: build the folder, then call run_method(...) from this module.

Existing results are reused: a model with neural_ode_model.pth is not retrained, and one with
validation/summary.json is not re-evaluated, unless --force.
"""
import argparse
import json
import os
import subprocess
import sys

import anndata as ad

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src.custom_prior import CustomPrior  # noqa: E402

# name template -> (train_idx, test_idx); names use day labels from the h5ad
MODELS = {
    "2-4": ([0, 1], []),
    "4-6": ([1, 2], []),
    "2-6_interp4": ([0, 2], [1]),
    "2-4-6": ([0, 1, 2], []),
}


def model_name(key, days):
    tr, te = MODELS[key]
    name = "-".join(f"{days[i]:g}" for i in tr)
    return name + "".join(f"_interp{days[i]:g}" for i in te)


def run_method(method, prior_dir=None, h5ad="datasets/h5ad_processed_datasets/LARRY_velocity.h5ad",
               results="results", models=None, prior_power=1.0, n_epochs=None, force=False,
               config_dir="train_configs/larry", seed=0):
    h5ad = os.path.abspath(h5ad)
    prior_dir = os.path.abspath(prior_dir) if prior_dir else None
    results = os.path.abspath(results)
    config_dir = config_dir if os.path.isabs(config_dir) else os.path.join(REPO, config_dir)
    a = ad.read_h5ad(h5ad, backed="r")
    days = sorted(a.obs["day"].unique())
    if len(days) != 3:
        raise SystemExit(f"model set assumes 3 time points; found days {days}")
    prior = CustomPrior(prior_dir) if prior_dir else None
    mdir = os.path.join(results, method)
    os.makedirs(mdir, exist_ok=True)
    json.dump({"method": method, "prior_dir": os.path.abspath(prior_dir) if prior_dir else None,
               "prior_power": prior_power, "description": prior.meta.get("description") if prior else "no prior",
               "h5ad": os.path.abspath(h5ad)}, open(os.path.join(mdir, "method.json"), "w"), indent=2)

    done = []
    for key in (models or list(MODELS)):
        tr, te = MODELS[key]
        name = model_name(key, days)
        out = os.path.join(mdir, name)
        needed = list(zip(tr[:-1], tr[1:]))
        if prior is not None and not all(prior.has_pair(i, j) for i, j in needed):
            print(f"[{method}] skip {name}: prior has no matrix for {[f'{i}->{j}' for i, j in needed]}")
            continue
        if force or not os.path.exists(os.path.join(out, "neural_ode_model.pth")):
            cmd = [sys.executable, os.path.join(REPO, "main.py"), "--config_dir", config_dir,
                   "--h5ad_path", h5ad, "--interpolation", "True", "--out_dir", out, "--seed", str(seed),
                   "--train_idx", *map(str, tr)]
            if te:
                cmd += ["--test_idx", *map(str, te)]
            if prior is None:
                cmd += ["--train_config", "larry_EOT"]
            else:
                cmd += ["--train_config", "larry_REOT_custom", "--custom_prior_dir", prior_dir,
                        "--prior_power", str(prior_power)]
            if n_epochs:
                cmd += ["--n_epochs", str(n_epochs)]
            print(f"[{method}] training {name}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True, cwd=REPO)
        else:
            print(f"[{method}] {name}: model exists, not retraining")
        if force or not os.path.exists(os.path.join(out, "validation", "summary.json")):
            subprocess.run([sys.executable, os.path.join(REPO, "validation", "evaluate_run.py"),
                            "--h5ad", h5ad, "--run_dir", out], check=True, cwd=REPO)
        else:
            print(f"[{method}] {name}: already evaluated")
        done.append(name)
    print(f"[{method}] done: {done} in {mdir}")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="folder name under --results (e.g. no_prior, reverse_pc1)")
    ap.add_argument("--prior_dir", default=None, help="prior folder (save_prior); omit for the no-prior baseline")
    ap.add_argument("--h5ad", default="datasets/h5ad_processed_datasets/LARRY_velocity.h5ad")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", default=None, help=f"comma list of {list(MODELS)} (default: all)")
    ap.add_argument("--prior_power", type=float, default=1.0)
    ap.add_argument("--n_epochs", type=int, default=None, help="override the config (e.g. for a quick test)")
    ap.add_argument("--force", action="store_true", help="retrain and re-evaluate even if results exist")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_method(args.method, args.prior_dir, args.h5ad, args.results,
               args.models.split(",") if args.models else None, args.prior_power, args.n_epochs, args.force,
               seed=args.seed)


if __name__ == "__main__":
    main()
