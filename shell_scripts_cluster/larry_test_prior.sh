#!/usr/bin/env bash
#SBATCH --job-name=larry_prior_test
#SBATCH --output=larry_prior_test_%j.out
#SBATCH --error=larry_prior_test_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Sanity test of the custom-prior hook on LARRY (interpolation: train on day 2 & 6, hold out day 4).
#   1) convert the scVelo output into ContextFlow's input
#   2) write a test prior matrix for day 2 -> day 6: reverse_pc1 (nonsense on purpose); 'uniform' needs no file
#   3) coupling check: does the OT plan follow each prior? (seconds)
#   4) train three models: no prior, uniform prior, reverse_pc1 prior
#   5) endpoint check: do the trained flows follow the prior?
# Submit from the repo root:  sbatch shell_scripts_cluster/larry_test_prior.sh

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
conda activate rnavelo
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

VELO_H5AD="${VELO_H5AD:-../data/larry/velocity/larry_invitro_adata_sub_raw_velocity.h5ad}"
H5AD=datasets/h5ad_processed_datasets/LARRY_velocity.h5ad
OUT=experiment_figures/prior_test

python datasets/prepare_larry.py --input "$VELO_H5AD" --output "$H5AD"
python make_test_priors.py --h5ad "$H5AD" --out priors
python check_prior_obedience.py --h5ad "$H5AD" --config train_configs/larry/larry_REOT_custom.json \
    --prior uniform priors/reverse_pc1.npz --powers 1,5

COMMON=(--config_dir train_configs/larry --h5ad_path "$H5AD" --interpolation True --train_idx 0 2 --test_idx 1 --fig_root "$OUT")
python main.py "${COMMON[@]}" --train_config larry_EOT         --new_experiment no_prior
python main.py "${COMMON[@]}" --train_config larry_REOT_custom --new_experiment uniform_prior --prior_matrix uniform
python main.py "${COMMON[@]}" --train_config larry_REOT_custom --new_experiment reverse_prior --prior_matrix priors/reverse_pc1.npz

python check_prior_obedience.py --h5ad "$H5AD" --prior priors/reverse_pc1.npz \
    --run_dirs $(dirname $(find "$OUT" -name trajectory_points.npz | sort))
