#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 RTSP_URL" >&2
    exit 1
fi
script_dir="$(dirname -- "$(readlink -f -- "$0")")"
orb_root="$(cd "$script_dir/../../.." && pwd)"
results_root="${SLAM_RESULTS_ROOT:-$orb_root/../experiment_results}"
run_dir="${OUTPUT_DIR:-$results_root/mono_live_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$run_dir"
cd "$run_dir"
exec "$script_dir/mono_live" "$orb_root/Vocabulary/ORBvoc.txt" \
    "$script_dir/../../config/mono_live_iPhone.yaml" "$1"
