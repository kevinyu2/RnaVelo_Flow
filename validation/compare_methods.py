#!/usr/bin/env python
"""
Compare every matrix method against the baseline method, model by model.

Finds  <results>/<method>/<model>/validation/summary.json  (written by run_method.py / evaluate_run.py).
For each model (2-4, 4-6, 2-6_interp4, 2-4-6), the methods that have it are compared with the baseline
method (default: no_prior) using validation/compare_runs.py:

  <results>/_comparison/<model>/distributions.png      distance distributions, every method
  <results>/_comparison/<model>/scatter_<method>.png   per cell: x = baseline, y = method, y = x line
  <results>/_comparison/<model>/comparison.csv
  <results>/_comparison/all_models.csv                 everything in one table (also printed)

Usage:
  python validation/compare_methods.py --results results --baseline no_prior
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_runs import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline", default="no_prior")
    ap.add_argument("--methods", default=None, help="comma list to include (default: all found)")
    args = ap.parse_args()

    found = {}
    for path in sorted(glob.glob(os.path.join(args.results, "*", "*", "validation", "summary.json"))):
        method = path.split(os.sep)[-4]
        model = path.split(os.sep)[-3]
        if method.startswith("_") or (args.methods and method not in args.methods.split(",")):
            continue
        found.setdefault(model, {})[method] = os.path.dirname(path)
    if not found:
        raise SystemExit(f"no evaluated runs under {args.results}/<method>/<model>/validation/")

    tables = []
    out_root = os.path.join(args.results, "_comparison")
    for model, methods in sorted(found.items()):
        if args.baseline in methods:
            order = [args.baseline] + sorted(m for m in methods if m != args.baseline)
        else:
            order = sorted(methods)
            print(f"\n!! baseline '{args.baseline}' missing for model {model}; using '{order[0]}' as baseline")
        print(f"\n===== model {model}: {', '.join(order)} =====")
        t = compare([(m, methods[m]) for m in order], os.path.join(out_root, model), title_prefix=f"[{model}] ")
        t.insert(0, "model", model)
        tables.append(t)
    allt = pd.concat(tables, ignore_index=True)
    allt.to_csv(os.path.join(out_root, "all_models.csv"), index=False)
    print(f"\nwrote {out_root}/all_models.csv and one folder per model in {out_root}/")


if __name__ == "__main__":
    main()
