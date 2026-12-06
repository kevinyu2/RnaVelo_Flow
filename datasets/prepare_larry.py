#!/usr/bin/env python
"""
Turn the scVelo output for LARRY (compute_velocity.py's *_velocity.h5ad) into a ContextFlow input h5ad.

Keeps only what training/evaluation/prior-building need (no gene matrix, so the file is small):
  obs['day']            integer day (2, 4, 6); time index = position in the sorted unique days
  obs['celltype']       from obs['state_info'] (ContextFlow's cell_type_key)
  obs['velocity_confidence']
  obsm['X_pca']         the PCA the velocity was computed in (ContextFlow trains in this space)
  obsm['velocity_pca']  linear projection of velocity into that PCA (carried along for later; unused by training)
  obsm['X_clone']       LARRY clone barcodes (cells x clones), used by fate_report and the clone prior

Usage:
  python datasets/prepare_larry.py --input ../data/larry/velocity/larry_invitro_adata_sub_raw_velocity.h5ad \
      --output datasets/h5ad_processed_datasets/LARRY_velocity.h5ad
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="datasets/h5ad_processed_datasets/LARRY_velocity.h5ad")
    p.add_argument("--celltype-key", default="state_info")
    p.add_argument("--n-pcs", type=int, default=None, help="keep only the first n PCs (default: all)")
    args = p.parse_args()

    a = ad.read_h5ad(args.input)
    n = args.n_pcs or a.obsm["X_pca"].shape[1]
    obs = pd.DataFrame(index=pd.Index([str(i) for i in a.obs_names], dtype=object))
    obs["day"] = a.obs["day"].astype(float).round().astype(int).values
    obs["celltype"] = a.obs[args.celltype_key].astype(str).values
    if "velocity_confidence" in a.obs:
        obs["velocity_confidence"] = a.obs["velocity_confidence"].values.astype(float)

    obsm = {"X_pca": np.asarray(a.obsm["X_pca"][:, :n], dtype=np.float32),
            "velocity_pca": np.asarray(a.obsm["velocity_pca"][:, :n], dtype=np.float32)}
    if "X_clone" in a.obsm:
        C = a.obsm["X_clone"]
        obsm["X_clone"] = (sparse.csr_matrix(C) if not sparse.issparse(C) else C.tocsr()).astype(np.float32)

    out = ad.AnnData(X=sparse.csr_matrix((a.n_obs, 0), dtype=np.float32), obs=obs, obsm=obsm)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.write_h5ad(args.output, compression="gzip")
    days = sorted(obs["day"].unique())
    print(f"Wrote {args.output}: {out.n_obs} cells, {n} PCs, obsm={list(obsm)}")
    for i, d in enumerate(days):
        print(f"  time index {i} = day {d}: {(obs['day'] == d).sum()} cells")


if __name__ == "__main__":
    main()
