#!/usr/bin/env bash
# Run on the LOGIN node (bash, not sbatch), from the repo root:
#   bash shell_scripts_cluster/submit_velocity_cosine.sh
# 1) one job builds priors/velocity_cosine_scvelo (scVelo velocity, log-corrected, kappa = 1)
# 2) once it succeeds, one job per strength trains + evaluates all four models:
#      results/velocity_cosine_scvelo_p1, _p3, _p10
# Afterwards (when those finish): sbatch shell_scripts_cluster/larry_compare.sh
set -euo pipefail
PRIOR=priors/velocity_cosine_scvelo
POWERS="${POWERS:-1 3 10}"

BUILD=$(sbatch --parsable -J velocity_cosine shell_scripts_cluster/larry_build_matrix.sh velocity_cosine --out "$PRIOR")
echo "build job: $BUILD"
for p in $POWERS; do
  JOB=$(sbatch --parsable --dependency=afterok:"$BUILD" -J "velocity_cosine_p$p" \
        shell_scripts_cluster/larry_method.sh "velocity_cosine_scvelo_p$p" "$PRIOR" --prior_power "$p")
  echo "power $p: job $JOB (starts after $BUILD)"
done
