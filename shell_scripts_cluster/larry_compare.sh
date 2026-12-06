#!/usr/bin/env bash
#SBATCH --job-name=larry_compare
#SBATCH --output=larry_compare_%j.out
#SBATCH --error=larry_compare_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# Compare every method in results/ against the no_prior baseline, model by model -> results/_comparison/
# Submit from the repo root:  sbatch shell_scripts_cluster/larry_compare.sh

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
conda activate rnavelo
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

python validation/compare_methods.py --results results --baseline no_prior
