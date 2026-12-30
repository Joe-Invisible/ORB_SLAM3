#!/bin/bash
# Submits several runs of one or more KITTI sequences, one job per run.
#
# Usage, on an NSCC login node:
#   submit_kitti_runs.sh LABEL RUNS SEQUENCE...
#
# Example, five runs each of 05 and 06:
#   submit_kitti_runs.sh baseline 5 05 06
#
# Results: ~/slam/experiment_results/nscc/LABEL_SEQUENCE_runN
# Job logs: ~/slam/experiment_results/nscc/logs

set -euo pipefail

if [ "$#" -lt 3 ]; then
    sed -n '2,11p' "$0"
    exit 1
fi

LABEL="$1"
RUNS="$2"
shift 2

JOB_SCRIPT="$(dirname "$(realpath "$0")")/run_kitti.pbs"
RESULTS="$HOME/slam/experiment_results/nscc"

# PBS writes each job's log to the folder the job was submitted from.
mkdir -p "$RESULTS/logs"
cd "$RESULTS/logs"

for sequence in "$@"; do
    for run in $(seq 1 "$RUNS"); do
        qsub \
            -P "personal-$USER" \
            -N "${LABEL}_${sequence}_r${run}" \
            -v "SEQUENCE=$sequence,RUN=$run,LABEL=$LABEL" \
            "$JOB_SCRIPT"
    done
done
