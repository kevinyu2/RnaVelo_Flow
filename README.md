# ContextFlow Training and Evaluation Steps

This repository contains code and instructions for processing spatiotemporal omics datasets and running experiments with ContextFlow framework.

The guide explains how to train and evaluate trajectory inference models using ContextFlow.

## Prerequisites

Complete Steps 1-2 from the datasets README to download and preprocess data.

## Overview

### 1. Download and Preprocess Datasets

Follow the instructions in the `datasets/` folder README to:
- Download raw datasets
- Preprocess and generate `.h5ad` files

### 2. Compute Celltype Encoder (for Weighted Wasserstein)

Generate the celltype encoder required for computing weighted Wasserstein distances:

```bash
python src/create_celltype_encoder.py --h5ad_path <file_from_step1.h5ad>
```

**Example:**
```bash
python src/create_celltype_encoder.py --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad
```

> `<file_from_step1.h5ad>` refers to the preprocessed `.h5ad` file created in Step 1 (e.g., `GSE232025_stereoseq_g_10000_nzp_0.1.h5ad`)

### 3. Train and Evaluate Models

#### Model Variants

- **CTF-H**: ContextFlow with entropic regularization
- **MOTFM**: Minibatch-OT Flow Matching (baseline)

#### Parameters

- `--train_config`: Model configuration specifying OT coupling type and hyperparameters (see `train_configs/README.md` for details)
- `--h5ad_path`: Path to the preprocessed dataset file
- `--new_experiment`: Experiment/folder name for saving validation metrics and trained models
- `--interpolation`: Set to `True` for interpolation tasks
- `--train_idx`: Indices of time points for training
- `--test_idx`: Index of held-out time point for testing

---

## Training Commands

### CTF-H (λ = 1)

#### Interpolation
```bash
python main.py \
    --train_config vi_pca_C_g_REOT1_mc \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_interp_post_prior_correction_REOT_w_C_g_reg_mc_ti2 \
    --interpolation True \
    --train_idx 0 1 3 4 \
    --test_idx 2
```

#### Extrapolation
```bash
python main.py \
    --train_config vi_pca_C_g_REOT1_mc \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_post_prior_correction_REOT_w_C_g_reg_mc
```

---

### CTF-H (λ = 0)

#### Interpolation
```bash
python main.py \
    --train_config vi_pca_C_g_REOT1_lr \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_interp_post_prior_correction_REOT_w_C_g_reg_lr_ti2 \
    --interpolation True \
    --train_idx 0 1 3 4 \
    --test_idx 2
```

#### Extrapolation
```bash
python main.py \
    --train_config vi_pca_C_g_REOT1_lr \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_post_prior_correction_REOT_w_C_g_reg_lr
```

---

### MOTFM (Baseline)

#### Interpolation
```bash
python main.py \
    --train_config vi_pca_C_g_EOT \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_interp_post_prior_correction_EOT_w_g_ti2 \
    --interpolation True \
    --train_idx 0 1 3 4 \
    --test_idx 2
```

#### Extrapolation
```bash
python main.py \
    --train_config vi_pca_C_g_EOT \
    --h5ad_path GSE232025_stereoseq_g_10000_nzp_0.1.h5ad \
    --new_experiment v_post_prior_correction_EOT_w_g
```

---

## Configuration Details

For detailed information about training configurations and hyperparameters, refer to `train_configs/README.md`.

## Output

Trained models and validation metrics are saved in directories named according to the `--new_experiment` parameter.

## License

[MIT License](LICENSE)
---

## Custom transition priors (RNA-velocity fork)

Supply your own cell-to-cell prior matrix per time pair; training then uses relative-entropy OT toward it:
each minibatch plan is `argmin <pi, M> + eps * KL(pi || Q^power)` (the matrix acts like adding `-eps*power*log Q`
to the cost; scaling whole rows/columns of Q changes nothing).

1. Build any non-negative `(n_i x n_j)` matrix: rows = cells of time i, columns = cells of time j, both in h5ad
   order within each day (time index = position in the sorted unique `obs['day']`). Save it as a plain file:
   `np.save("my_prior.npy", Q)` (dense) or `scipy.sparse.save_npz("my_prior.npz", Q)` (sparse).
2. Train with `--train_config larry_REOT_custom --prior_matrix my_prior.npy` (`--prior_power` sets the strength;
   `--prior_pair i-j` if it is not the first->last training pair). `--prior_matrix uniform` (all ones, no file)
   reproduces the no-prior baseline `larry_EOT` exactly. For several time pairs at once, write a folder with
   `src.custom_prior.save_prior` and pass `--custom_prior_dir` instead.
3. Check it: `check_prior_obedience.py` (coupling check without training; endpoint check from
   `trajectory_points.npz`, which every run now saves). End-to-end test on LARRY:
   `sbatch shell_scripts_cluster/larry_test_prior.sh`.

Fixes made in this fork (they affect any config):
- minibatches were re-seeded every step (`np.random.seed(42)` inside `get_batch*`), so every training step saw
  the same cells; now seeded once (`--seed`), old behaviour via `"legacy_fixed_batches": true`
- interpolation runs integrated the ODE over `len(train)+len(test)-1` time units, so with `--train_idx 0 ...`
  held-out times were evaluated at the wrong time; now `0..T-1`
- live `pdb.set_trace()` calls in evaluation/batching (hang batch jobs) replaced by errors/messages
- hardcoded `/Users/...` paths (classifier, configs) made optional/configurable; weighted Wasserstein is
  skipped when no classifier exists; MMD/energy subsample real cells to 5,000 (O(n^2) memory)
- spatial / microenvironment / LR features are optional (not needed for scRNA-only data)
- vendored POT's compiled `emd_wrap` is gitignored; falls back to an installed `pot`
- trajectories start from a random subset of time-0 cells (was the first 1000 rows)
