#!/usr/bin/env bash
#SBATCH --job-name=larry_moscot
#SBATCH --output=larry_moscot_%x_%j.out
#SBATCH --error=larry_moscot_%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# moscot baseline: couplings + flowed positions (moscot env), then the usual scoring (rnavelo env)
# -> results/<METHOD>/<model>/validation/ , readable by compare_runs.py and plot_metrics.py
# Submit from the repo root:
#   sbatch -J moscot_eps1e-3 shell_scripts_cluster/larry_moscot.sh moscot_eps1e-3 --epsilon 1e-3
# Extra arguments go to baselines/run_moscot.py (--epsilon, --tau_a, --tau_b, --max_iterations, --batch_size, --force).

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

METHOD="${1:?usage: larry_moscot.sh METHOD [run_moscot.py args]}"
shift
H5AD=datasets/h5ad_processed_datasets/LARRY_velocity.h5ad

conda activate moscot
python baselines/run_moscot.py --h5ad "$H5AD" --results results --method "$METHOD" "$@"

conda activate rnavelo
for run in results/"$METHOD"/*/; do
    run="${run%/}"
    [ -d "$run/flowed" ] || continue
    python validation/evaluate_run.py --h5ad "$H5AD" --run_dir "$run" --flowed_dir "$run/flowed"
done
