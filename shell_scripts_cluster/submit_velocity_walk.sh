#!/usr/bin/env bash
# Run on the LOGIN node (bash, not sbatch), from the repo root.
# For every (T, h) in the grid: one job builds priors/velocity_walk_T<T>_h<h>, then (after it succeeds) one job
# trains + evaluates all four models at prior power 30 -> results/velocity_walk_T<T>_h<h>_p30.
#
# T and h are in velocity's own units, so look at your data's scales first (one quick job; read its .out):
#   sbatch -J walk_scales shell_scripts_cluster/larry_build_matrix.sh velocity_walk --scales_only
# then choose the grid and submit, e.g.:
#   TS="0.5 1 2" HS="0.05 0.1 0.2" bash shell_scripts_cluster/submit_velocity_walk.sh
# Afterwards (when the method jobs finish): sbatch shell_scripts_cluster/larry_compare.sh
set -euo pipefail
: "${TS:?set TS, e.g. TS=\"0.5 1 2\" (walk time per day)}"
: "${HS:?set HS, e.g. HS=\"0.05 0.1 0.2\" (step size)}"
POWER="${POWER:-30}"

for T in $TS; do
  for H in $HS; do
    NAME="velocity_walk_T${T}_h${H}"
    BUILD=$(sbatch --parsable -J "build_${NAME}" shell_scripts_cluster/larry_build_matrix.sh velocity_walk \
            --T "$T" --h "$H" --out "priors/${NAME}")
    JOB=$(sbatch --parsable --dependency=afterok:"$BUILD" -J "${NAME}_p${POWER}" \
          shell_scripts_cluster/larry_method.sh "${NAME}_p${POWER}" "priors/${NAME}" --prior_power "$POWER")
    echo "T=$T h=$H: build $BUILD -> train/evaluate $JOB"
  done
done
