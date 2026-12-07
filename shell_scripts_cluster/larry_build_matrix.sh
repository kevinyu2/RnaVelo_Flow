#!/usr/bin/env bash
#SBATCH --job-name=build_matrix
#SBATCH --output=build_matrix_%x_%j.out
#SBATCH --error=build_matrix_%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# Build a prior folder with any matrix method in matrix_methods/.
# Submit from the repo root:
#   sbatch shell_scripts_cluster/larry_build_matrix.sh velocity_cosine --out priors/velocity_cosine_scvelo
# Everything after the method name goes to matrix_methods/<method>.py.

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
conda activate rnavelo
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

METHOD="${1:?usage: larry_build_matrix.sh METHOD [args for matrix_methods/METHOD.py]}"
shift
python "matrix_methods/${METHOD}.py" "$@"
