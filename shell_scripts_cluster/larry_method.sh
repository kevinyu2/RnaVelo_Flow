#!/usr/bin/env bash
#SBATCH --job-name=larry_method
#SBATCH --output=larry_method_%x_%j.out
#SBATCH --error=larry_method_%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
##SBATCH --gres=gpu:1                    # optional; the MLP is small and fine on CPU
# Train + evaluate all four models (2-4, 4-6, 2-6_interp4, 2-4-6) for ONE matrix method -> results/<method>/<model>/
# Submit from the repo root:
#   sbatch -J no_prior    shell_scripts_cluster/larry_method.sh no_prior
#   sbatch -J reverse_pc1 shell_scripts_cluster/larry_method.sh reverse_pc1 priors/reverse_pc1
# Extra arguments after the prior folder go to validation/run_method.py (e.g. --prior_power 3, --models 2-4,4-6).
# Already trained / evaluated models are skipped, so resubmitting after a timeout picks up where it stopped.

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
conda activate rnavelo
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

METHOD="${1:?usage: larry_method.sh METHOD [PRIOR_DIR] [extra run_method.py args]}"
shift
PRIOR=()
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then PRIOR=(--prior_dir "$1"); shift; fi

python validation/run_method.py --method "$METHOD" ${PRIOR[@]+"${PRIOR[@]}"} --results results "$@"
