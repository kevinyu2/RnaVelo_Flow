#!/usr/bin/env python
"""
Summary bar plots across matrix methods (and other methods, e.g. moscot / TrajectoryNet, once their runs have
validation/ folders in the same format).

Reads  <results>/<method>/<model>/validation/{summary.json, lineage_cells.csv}  for every method folder that
passes --include / --exclude, and draws three figures, one subplot per (model, pair) panel:

  <out>_pct_closer.png     % of cells the method puts CLOSER to their clone than the baseline does
                           (mean clone-mate and nearest clone-mate), per method
  <out>_distance.png       mean distance to clone-mates' mean and to the nearest clone-mate, per method,
                           baseline included (dashed lines mark the baseline's values)
  <out>_w2.png             exact W2 to the real cells at the later time point, per method, baseline included
  <out>_table.csv          every number plotted

Panels are every (model, pair) found, e.g. the 2-4, 4-6, 2-4-6 and 2-6_interp4 models' pairs; the
interpolated pair (day 4 predicted by the 2->6 model) is its own panel. A method without a panel (e.g. moscot
has no interpolation) shows "n.d." in that panel instead of an empty slot.

"% closer" uses the same rule as compare_runs.py: changes under 0.1% of the baseline's median distance are
numerical noise and count as unchanged. It is computed here from the per-cell files, so no comparison run is
needed first.

Selecting methods (fnmatch patterns, comma-separated, matched against the method folder names):
  --include 'no_prior,velocity_cosine_*'      only these (the baseline is always kept)
  --exclude 'reverse_pc1,uniform'             drop these
  --label 'velocity_cosine_scvelo_p10=cosine (p10)'   display names (repeatable)

Usage (from the repo root):
  python validation/plot_metrics.py --results results --out results/_plots/all
"""
import argparse
import fnmatch
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_COLORS = {"d_mean": "#257de0", "d_nearest": "#f47230"}       # one colour per metric, fixed
BASE_TINTS = {"d_mean": "#a9cdf5", "d_nearest": "#f9c3a4"}          # the baseline: lighter shade of each
METRIC_NAMES = {"d_mean": "clone-mates' mean", "d_nearest": "nearest clone-mate"}
W2_COLOR, BASE_COLOR, TEXT2, GRID = "#257de0", "#9a9a9a", "#555555", "#e6e6e6"
MODEL_ORDER = ["2-4", "4-6", "2-4-6", "2-6_interp4"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline", default="no_prior")
    ap.add_argument("--include", default=None, help="comma-separated fnmatch patterns of method folders to keep")
    ap.add_argument("--exclude", default=None, help="comma-separated fnmatch patterns of method folders to drop")
    ap.add_argument("--label", action="append", default=[], help="FOLDER=display name (repeatable)")
    ap.add_argument("--panels", default=None,
                    help="comma list of model:pair panels to keep, e.g. '2-4:2->4,2-6_interp4:2->4' (default: all)")
    ap.add_argument("--out", default="results/_plots/metrics", help="output path prefix")
    ap.add_argument("--title", default=None, help="text prepended to each figure's title")
    return ap.parse_args()


def natural(name):
    """Sort key that orders p3 before p10 and T0.5 before T2."""
    return [float(t) if re.fullmatch(r"\d+(\.\d+)?", t) else t for t in re.split(r"(\d+(?:\.\d+)?)", name)]


def pick_methods(results, baseline, include, exclude):
    found = sorted((d for d in os.listdir(results)
                   if os.path.isdir(os.path.join(results, d)) and not d.startswith("_")
                   and glob.glob(os.path.join(results, d, "*", "validation", "summary.json"))), key=natural)
    inc = [p.strip() for p in include.split(",")] if include else None
    exc = [p.strip() for p in exclude.split(",")] if exclude else []
    keep = [m for m in found if (inc is None or any(fnmatch.fnmatch(m, p) for p in inc))
            and not any(fnmatch.fnmatch(m, p) for p in exc)]
    if baseline not in found:
        raise SystemExit(f"baseline '{baseline}' not found in {results}")
    keep = [baseline] + [m for m in keep if m != baseline]
    if inc:                                                  # keep the order the patterns were given in
        rank = {m: min([i for i, p in enumerate(inc) if fnmatch.fnmatch(m, p)] or [len(inc)]) for m in keep}
        keep = [baseline] + sorted(keep[1:], key=lambda m: (rank[m], natural(m)))
    return keep


def load(results, methods, baseline):
    """Rows: method, model, pair, pair_type, metrics (+ % closer vs the baseline's cells)."""
    rows, base_cells = [], {}
    for method in methods:
        for vdir in sorted(glob.glob(os.path.join(results, method, "*", "validation"))):
            model = vdir.split(os.sep)[-2]
            summ = json.load(open(os.path.join(vdir, "summary.json")))["pairs"]
            cpath = os.path.join(vdir, "lineage_cells.csv")
            cells = pd.read_csv(cpath) if os.path.exists(cpath) else None
            for pair, s in summ.items():
                r = {"method": method, "model": model, "pair": pair, "pair_type": s.get("pair_type", ""),
                     "n_cells": s.get("n_cells_with_clone_mates"), "mean_d_mean": s.get("mean_d_mean"),
                     "mean_d_nearest": s.get("mean_d_nearest"), "w2_exact": s.get("w2_exact")}
                key = (model, pair)
                c = cells[cells["pair"] == pair] if cells is not None else None
                if method == baseline:
                    base_cells[key] = c
                elif c is not None and base_cells.get(key) is not None:
                    j = base_cells[key].merge(c, on="cell_id", suffixes=("_b", "_m"))
                    for m in ("d_mean", "d_nearest"):
                        x, y = j[f"{m}_b"].values, j[f"{m}_m"].values
                        tol = 1e-3 * np.median(x)
                        r[f"pct_closer_{m}"] = 100 * float(np.mean(y < x - tol))
                        r[f"pct_farther_{m}"] = 100 * float(np.mean(y > x + tol))
                rows.append(r)
    return pd.DataFrame(rows)


def panel_title(model, pair, ptype):
    a, b = pair.split("->")
    if ptype == "interpolated":
        return f"Interpolated day {b}\n({a}→{model.split('_')[0].split('-')[-1]} model,\nday {b} held out)"
    name = {"2-4": "2→4 model", "4-6": "4→6 model", "2-4-6": "2+4+6 model",
            "2-6_interp4": "2→6 model\n(day 4 held out)"}.get(model, f"{model} model")
    return f"{name}\nday {a} → {b}" + (" (full flow)" if ptype == "full_flow" else "")


def grid(n_panels, n_methods, bars_per_method):
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    h_panel = 0.55 + 0.2 * n_methods * bars_per_method
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, h_panel * nrows + 0.6),
                             squeeze=False, sharey=True)
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def draw(df, methods, labels, panels, out, title_prefix, kind):
    disp = [labels.get(m, m) for m in methods]
    if kind == "pct":
        methods_k, disp_k = methods[1:], disp[1:]          # the baseline is 0% by definition
        metrics, bpm = ["d_mean", "d_nearest"], 2
    elif kind == "dist":
        methods_k, disp_k, metrics, bpm = methods, disp, ["d_mean", "d_nearest"], 2
    else:
        methods_k, disp_k, metrics, bpm = methods, disp, ["w2"], 1
    if not methods_k:
        return None
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titlelocation": "left",
                         "axes.edgecolor": "#888888", "xtick.color": TEXT2, "ytick.color": "#222222"})
    fig, axes = grid(len(panels), len(methods_k), bpm)
    height = 0.8 / bpm
    y = np.arange(len(methods_k))[::-1]                     # first method at the top
    for ax, (model, pair, ptype) in zip(axes.flat, panels):
        sub = df[(df["model"] == model) & (df["pair"] == pair)].set_index("method")
        vmax = 0
        for b, m in enumerate(metrics):
            off = (b - (bpm - 1) / 2) * height
            for k, meth in enumerate(methods_k):
                yy = y[k] - off
                col = {"pct": f"pct_closer_{m}", "dist": f"mean_{m}", "w2": "w2_exact"}[kind if kind != "w2" else "w2"]
                if meth not in sub.index or pd.isna(sub.loc[meth].get(col, np.nan)):
                    ax.text(0, yy, " n.d.", va="center", ha="left", fontsize=6.5, color=TEXT2)
                    continue
                v = float(sub.loc[meth, col])
                is_base = meth == methods[0] and kind != "pct"
                if kind == "w2":
                    color = BASE_COLOR if is_base else W2_COLOR
                else:
                    color = BASE_TINTS[m] if is_base else METRIC_COLORS[m]
                ax.barh(yy, v, height=height * 0.92, color=color, lw=0)
                txt = f"{v:.0f}%" if kind == "pct" else f"{v:.3f}"
                ax.text(v, yy, f" {txt}", va="center", ha="left", fontsize=6.5, color=TEXT2, zorder=3,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
                vmax = max(vmax, v)
            if kind != "pct" and methods[0] in sub.index:       # baseline reference line
                bcol = {"dist": f"mean_{m}", "w2": "w2_exact"}[kind]
                ax.axvline(float(sub.loc[methods[0], bcol]), color=BASE_COLOR if kind == "w2" else METRIC_COLORS[m],
                           ls="--", lw=0.8, zorder=0)
        if kind == "pct":
            ax.axvline(50, color=BASE_COLOR, ls=":", lw=0.8, zorder=0)
            ax.set_xlim(0, 100)
        else:
            ax.set_xlim(0, vmax * 1.22 if vmax else 1)
        ax.set_title(panel_title(model, pair, ptype), fontsize=7.5)
        style_ax(ax)
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels(disp_k)
    xlab = {"pct": "cells closer to their clone than with no prior (%)",
            "dist": "mean distance to clone (PCA units, lower = better)",
            "w2": "W2 to real cells (PCA units, lower = better)"}[kind]
    n_leg_rows = {"pct": 1, "dist": 2, "w2": 0}[kind]
    fig.supxlabel(xlab, fontsize=8, y=0.03 + 0.035 * n_leg_rows)
    heading = {"pct": "Share of cells moved closer to their clone, vs no prior (dotted line = 50%)",
               "dist": "Distance from flowed cells to their clone at the later day (dashed = no prior)",
               "w2": "Distribution distance (exact W2) to the real later-day cells (dashed = no prior)"}[kind]
    fig.suptitle((title_prefix + ": " if title_prefix else "") + heading, x=0.01, ha="left", fontsize=9)
    if kind != "w2":
        handles = [plt.Rectangle((0, 0), 1, 1, color=METRIC_COLORS[m]) for m in metrics]
        names = [f"to {METRIC_NAMES[m]}" for m in metrics]
        if kind == "dist":
            handles += [plt.Rectangle((0, 0), 1, 1, color=BASE_TINTS[m]) for m in metrics]
            names += [f"{disp[0]} (baseline), {METRIC_NAMES[m]}" for m in metrics]
        fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06 + 0.035 * n_leg_rows, 1, 0.96))
    path = f"{out}_{ {'pct': 'pct_closer', 'dist': 'distance', 'w2': 'w2'}[kind] }.png"
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    args = parse_args()
    methods = pick_methods(args.results, args.baseline, args.include, args.exclude)
    labels = dict(spec.split("=", 1) for spec in args.label)
    df = load(args.results, methods, args.baseline)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    ptype_rank = {"trained": 0, "full_flow": 1, "interpolated": 2}
    panels = (df[["model", "pair", "pair_type"]].drop_duplicates()
              .assign(r1=lambda d: d["model"].map(lambda m: order.get(m, 99)),
                      r2=lambda d: d["pair_type"].map(lambda t: ptype_rank.get(t, 3)))
              .sort_values(["r2", "r1", "pair"]))
    panels = [tuple(x) for x in panels[["model", "pair", "pair_type"]].values]
    if args.panels:
        want = [p.split(":") for p in args.panels.split(",")]
        panels = [p for p in panels if [p[0], p[1]] in want]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"methods ({len(methods)}): {', '.join(labels.get(m, m) for m in methods)}")
    print(f"panels ({len(panels)}): {', '.join(f'{m}:{p}' for m, p, _ in panels)}")
    for kind in ("pct", "dist", "w2"):
        path = draw(df, methods, labels, panels, args.out, args.title, kind)
        if path:
            print("wrote", path)
    df.assign(label=df["method"].map(lambda m: labels.get(m, m))).to_csv(f"{args.out}_table.csv", index=False)
    print("wrote", f"{args.out}_table.csv")


if __name__ == "__main__":
    main()
