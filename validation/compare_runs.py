#!/usr/bin/env python
"""
Compare evaluated runs (output folders of validation/evaluate_run.py). The FIRST --run is the baseline
(e.g. no prior); every other run is compared with it.

Writes to --out:
  distributions.png        per pair (rows) and metric (columns): histograms of d_mean / d_nearest for every run,
                           dashed line at each run's mean
  scatter_<run>.png        per non-baseline run: each dot is one earlier-day cell; x = its distance under the
                           baseline, y = under this run. Below the y = x line = this run put the cell CLOSER to
                           its clone. Title gives % of cells closer / farther (changes under 0.1% of the typical
                           distance count as unchanged: numerical noise) and the mean change.
  comparison.csv           per pair and run: mean d_mean, mean d_nearest, W2 exact, % closer / farther / unchanged

Usage:
  python validation/compare_runs.py \
      --run no_prior=experiment_figures/.../no_prior/larry_EOT/validation \
      --run uniform=experiment_figures/.../uniform_prior/larry_REOT_custom/validation \
      --run reverse_pc1=experiment_figures/.../reverse_prior/larry_REOT_custom/validation \
      --out experiment_figures/prior_test/comparison
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# fixed order, one per run (baseline first). Beyond these, colors are drawn from a colormap so any number of
# methods works; with that many lines, prefer --methods in compare_methods.py to compare a subset.
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#8a63d2",
              "#1f9bb4", "#c0392b", "#7f8c8d", "#2ecc71", "#a0522d", "#34495e"]


def run_color(k):
    if k < len(RUN_COLORS):
        return RUN_COLORS[k]
    return matplotlib.colors.to_hex(plt.get_cmap("tab20")(k % 20))


TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("d_mean", "Distance to clone-mates' mean"), ("d_nearest", "Distance to nearest clone-mate")]


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def compare(run_specs, out, title_prefix=""):
    """run_specs: list of (name, validation_folder); the first is the baseline. Returns the comparison table."""
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT})

    runs = []
    for name, path in run_specs:
        runs.append((name, pd.read_csv(os.path.join(path, "lineage_cells.csv")),
                     json.load(open(os.path.join(path, "summary.json")))["pairs"]))
    base_name, base_cells, _ = runs[0]
    pairs = list(dict.fromkeys(base_cells["pair"]))

    # ---- distributions ----
    fig, axes = plt.subplots(len(pairs), 2, figsize=(11, 3.2 * len(pairs)), squeeze=False)
    for r, pair in enumerate(pairs):
        for c, (m, label) in enumerate(METRICS):
            ax = axes[r][c]
            allv = np.concatenate([cells.loc[cells["pair"] == pair, m].values for _, cells, _ in runs])
            bins = np.linspace(0, np.percentile(allv, 99.5), 60)
            for k, (name, cells, _) in enumerate(runs):
                v = cells.loc[cells["pair"] == pair, m].values
                ax.hist(v, bins=bins, histtype="step", lw=2, color=run_color(k), density=True,
                        label=f"{name} (mean {v.mean():.2f})")
                ax.axvline(v.mean(), color=run_color(k), lw=1.5, ls="--")
            ptype = runs[0][2][pair].get("pair_type", "")
            ax.set_title(f"Day {pair.replace('->', ' → ')} [{ptype}]: {label.lower()}", loc="left", fontsize=11)
            ax.set_xlabel(f"{label} (PCA units)")
            ax.set_ylabel("Density")
            ax.legend(frameon=False, fontsize=8)
            style(ax)
    fig.suptitle(f"{title_prefix}Flowed cells vs their clone-mates (lower = closer to where the clone actually is)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, "distributions.png"), dpi=150, facecolor="white")
    plt.close(fig)

    # ---- scatter vs baseline + table ----
    table = []
    for k, (name, cells, summ) in enumerate(runs):
        row_base = {"run": name}
        if k > 0:
            fig, axes = plt.subplots(len(pairs), 2, figsize=(9, 4.2 * len(pairs)), squeeze=False)
        for r, pair in enumerate(pairs):
            s = summ[pair]
            entry = {**row_base, "pair": pair, "pair_type": s.get("pair_type", ""),
                     "mean_d_mean": s["mean_d_mean"], "mean_d_nearest": s["mean_d_nearest"],
                     "w2_exact": s["w2_exact"], "w2_sliced": s["w2_sliced"]}
            if k > 0:
                j = base_cells[base_cells["pair"] == pair].merge(cells[cells["pair"] == pair], on="cell_id",
                                                                    suffixes=("_base", "_run"))
                for c, (m, label) in enumerate(METRICS):
                    x, y = j[f"{m}_base"].values, j[f"{m}_run"].values
                    # changes smaller than 0.1% of the typical distance are numerical noise (ODE solver / float32):
                    # identical models differ by ~1e-4 relative, real prior effects are orders of magnitude larger
                    tol = 1e-3 * np.median(x)
                    improved, worse = float(np.mean(y < x - tol)), float(np.mean(y > x + tol))
                    entry[f"pct_improved_{m}"] = 100 * improved
                    entry[f"pct_worse_{m}"] = 100 * worse
                    entry[f"pct_unchanged_{m}"] = 100 * (1 - improved - worse)
                    entry[f"mean_change_{m}"] = float(np.mean(y - x))
                    ax = axes[r][c]
                    lim = [0, np.percentile(np.concatenate([x, y]), 99.5)]
                    ax.plot(lim, lim, color="#8a8a8a", lw=1.2, zorder=1)
                    ax.scatter(x, y, s=4, lw=0, alpha=min(0.5, 800 / len(x)), color=run_color(k), rasterized=True,
                               zorder=2)
                    ax.set_xlim(lim)
                    ax.set_ylim(lim)
                    ax.set_aspect("equal")
                    ax.set_title(f"Day {pair.replace('->', ' → ')}: {improved:.0%} closer, {worse:.0%} farther\n"
                                 f"mean change {np.mean(y - x):+.3f}", loc="left", fontsize=10)
                    ax.set_xlabel(f"{base_name}: {label.lower()}")
                    ax.set_ylabel(f"{name}: {label.lower()}")
                    style(ax)
            table.append(entry)
        if k > 0:
            fig.suptitle(f"{title_prefix}{name} vs {base_name}, per cell (below the line = closer to its clone under {name})",
                         x=0.01, ha="left", fontsize=11, color=TEXT)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(os.path.join(out, f"scatter_{name}.png"), dpi=150, facecolor="white")
            plt.close(fig)

    t = pd.DataFrame(table)
    t.to_csv(os.path.join(out, "comparison.csv"), index=False)
    cols = ["pair", "pair_type", "run", "mean_d_mean", "mean_d_nearest", "w2_exact"] + \
           [c for c in t.columns if c.startswith("pct_improved") or c.startswith("pct_worse")]
    print(t[cols].sort_values(["pair", "run"], key=lambda s: s.map({p: i for i, p in enumerate(pairs)})
                              if s.name == "pair" else s.map({n: i for i, (n, _, _) in enumerate(runs)}))
          .round(3).to_string(index=False))
    held = [p for p in pairs if runs[0][2][p].get("pair_type") == "interpolated"]
    if held:
        print(f"(interpolated pair: {', '.join(held)} -> its W2 is the interpolation score)")
    print(f"wrote {out}/distributions.png, scatter_<run>.png, comparison.csv")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=path/to/validation_folder (first = baseline)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    compare([tuple(spec.split("=", 1)) for spec in args.run], args.out)


if __name__ == "__main__":
    main()
