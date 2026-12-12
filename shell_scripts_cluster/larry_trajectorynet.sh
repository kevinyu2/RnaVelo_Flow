#!/usr/bin/env bash
#SBATCH --job-name=larry_tnet
#SBATCH --output=larry_tnet_%x_%j.out
#SBATCH --error=larry_tnet_%x_%j.err
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# TrajectoryNet baseline for ONE model: train + flow (trajectorynet env), then the usual scoring (rnavelo env)
# -> results/<METHOD>/<model>/validation/ , readable by compare_runs.py and plot_metrics.py
# Submit from the repo root:
#   sbatch -J tnet_2-4      shell_scripts_cluster/larry_trajectorynet.sh trajectorynet 2-4
#   sbatch -J tnetv1_2-4    shell_scripts_cluster/larry_trajectorynet.sh trajectorynet_velo_w1 2-4 --vecint 1
# Extra arguments go to baselines/run_trajectorynet.py (--vecint, --niters, --batch_size, --force, ...).
# Reruns skip training if <run>/tnet/train_done.json exists (use --force to retrain).

export PYTHONNOUSERSITE=1
source /n/fs/ragr-research/users/ky8418/miniconda3/etc/profile.d/conda.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

METHOD="${1:?usage: larry_trajectorynet.sh METHOD MODEL [run_trajectorynet.py args]}"
MODEL="${2:?model: 2-4, 4-6, 2-6_interp4 or 2-4-6}"
shift 2
H5AD=datasets/h5ad_processed_datasets/LARRY_velocity.h5ad
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU visible"

conda activate trajectorynet
python baselines/run_trajectorynet.py --h5ad "$H5AD" --results results --method "$METHOD" --model "$MODEL" "$@"

conda activate rnavelo
RUN="results/$METHOD/$MODEL"
python validation/evaluate_run.py --h5ad "$H5AD" --run_dir "$RUN" --flowed_dir "$RUN/flowed"
