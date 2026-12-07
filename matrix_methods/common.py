"""
Shared helpers for matrix methods.

A matrix method writes a prior folder (src.custom_prior.save_prior) with one non-negative matrix per time pair:
rows = cells of the earlier time point, columns = cells of the later one, both in the training h5ad's order.
validation/run_method.py then trains and evaluates every model that the folder's pairs support.
"""
import os
import sys

import anndata as ad
import numpy as np
from scipy import sparse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from src.custom_prior import save_prior  # noqa: E402

DEFAULT_H5AD = "datasets/h5ad_processed_datasets/LARRY_velocity.h5ad"
DEFAULT_VELOCITY_H5AD = "../data/larry/velocity/larry_invitro_adata_sub_raw_velocity.h5ad"


def load_cells(h5ad, representation="pca"):
    """Training cells: returns (adata, days, rows_by_time, cell_ids_by_time, X)."""
    a = ad.read_h5ad(h5ad)
    days = sorted(a.obs["day"].unique())
    rows = [np.where((a.obs["day"] == d).values)[0] for d in days]
    ids = {k: a.obs_names[r].astype(str).values for k, r in enumerate(rows)}
    X = np.asarray(a.obsm[f"X_{representation}"], dtype=np.float64)
    return a, days, rows, ids, X


def all_pairs(n_times):
    """Every consecutive pair plus first -> last: what the four models (2-4, 4-6, 2-6_interp4, 2-4-6) need."""
    return [(k, k + 1) for k in range(n_times - 1)] + ([(0, n_times - 1)] if n_times > 2 else [])


def load_velocity_pca(velocity_h5ad, obs_names, n_pcs, kind="log"):
    """Velocity of each training cell in the training PCA, read from the scVelo output (compute_velocity.py).

    kind="log":   chain-rule ("log-corrected") projection: (v / (1 + Ms)) @ PCs. The PCA was fit on
                  log(1 + expression) but velocity is d(expression)/dt, so each gene's velocity is divided by
                  (1 + its smoothed expression) before projecting. Best direction in the clone checks.
    kind="plain": v @ PCs, as stored in obsm['velocity_pca'].
    Genes scVelo did not fit (NaN velocity) contribute 0.
    """
    v = ad.read_h5ad(velocity_h5ad)
    missing = np.setdiff1d(np.asarray(obs_names, dtype=str), v.obs_names.astype(str))
    if len(missing):
        raise SystemExit(f"{len(missing)} training cells not in {velocity_h5ad} (e.g. {missing[:3]})")
    v = v[np.asarray(obs_names, dtype=str)]
    if kind == "plain":
        return np.asarray(v.obsm["velocity_pca"][:, :n_pcs], dtype=np.float64)
    V = np.nan_to_num(np.asarray(v.layers["velocity"], dtype=np.float64))
    Ms = v.layers["Ms"]
    Ms = Ms.toarray() if sparse.issparse(Ms) else np.asarray(Ms, dtype=np.float64)
    return (V / (1.0 + Ms)) @ np.asarray(v.varm["PCs"][:, :n_pcs], dtype=np.float64)


def save_method(out, pairs, build_fn, ids, days, description):
    """build_fn(i, j) -> (n_i x n_j) non-negative matrix; saved for every pair into the prior folder `out`."""
    for i, j in pairs:
        Q = build_fn(i, j)
        save_prior(out, Q, i, j, cell_ids_by_time=ids, days=days, description=description)
        nbytes = Q.data.nbytes if sparse.issparse(Q) else Q.nbytes
        print(f"  saved {days[i]:g}->{days[j]:g}: shape {Q.shape}, {nbytes / 1e9:.2f} GB", flush=True)
    print(f"wrote prior folder {out}")
