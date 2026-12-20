#!/usr/bin/env bash
#
# Semantic feature rejection benchmark over the sequences listed in a
# manifest. Generalises run_bonn_semantic.sh (kept unchanged for the results
# it produced) to datasets that need per-sequence settings, other sensor
# modes, or Sim(3) alignment.
#
# Usage:
#   RESULT_ROOT=DIR ./run_semantic_benchmark.sh MANIFEST
#
# MANIFEST is a whitespace-separated table, one sequence per line; lines
# starting with # are comments:
#
#   name  dataset_dir  settings_yaml  sensor  alignment  t_max_diff_s
#
#   sensor      rgbd | mono | mono-imu (as accepted by orbslam_dataset_player;
#               mono-imu also needs IMU.T_b_c1 in the settings file)
#   alignment   se3 (evo --align) | sim3 (evo --align --correct_scale)
#   t_max_diff  ground-truth association window in seconds
#
# Each dataset directory needs camera.csv and groundtruth.txt (TUM format).
#
# Configurations (CONFIGS, space-separated) are defined in config_flags
# below. By default all filtered configurations use the YOLO11n-seg 320x320
# model and the player's default policy (confidence 0.20, IoU 0.70,
# dilation 2) with FILTER_THREADS inference threads (default 2); they differ
# in mode and class list.
#
# Override, for example:
#   CONFIGS="off sync" RUNS=1 RESULT_ROOT=... ./run_semantic_benchmark.sh m.txt
#   MODEL=.../yolo11n-seg.onnx FILTER_THREADS=4 RESULT_ROOT=... ./run_semantic_benchmark.sh m.txt

set -u
set -o pipefail

# ============================================================
# Configuration
# ============================================================

ORB_ROOT="${ORB_ROOT:-$HOME/slam/ORB_SLAM3}"
RESULT_ROOT="${RESULT_ROOT:?Set RESULT_ROOT to the output directory}"
EVO_APE="${EVO_APE:-$HOME/slam/evo-env/bin/evo_ape}"
EVO_PYTHON="${EVO_PYTHON:-$(dirname "$EVO_APE")/python}"   # has numpy
MODEL="${MODEL:-$HOME/slam/model_assets/segmentation/yolo11n-seg-320.onnx}"
FILTER_THREADS="${FILTER_THREADS:-2}"

CONFIGS="${CONFIGS:-off sync async}"
RUNS="${RUNS:-3}"

# COCO classes that move in road scenes: person, bicycle, car, motorcycle,
# bus, truck.
MOVER_CLASSES="0,1,2,3,5,7"

PLAYER="$ORB_ROOT/project/apps/orbslam_dataset_player"
VOCAB="$ORB_ROOT/Vocabulary/ORBvoc.txt"

MANIFEST="${1:?Usage: run_semantic_benchmark.sh MANIFEST}"

# ============================================================
# Helpers
# ============================================================

fail()
{
    echo "ERROR: $*" >&2
    exit 1
}

config_flags()
{
    case "$1" in
        off)          echo "" ;;
        sync)         echo "--semantic-model $MODEL --filter-threads $FILTER_THREADS" ;;
        async)        echo "--semantic-model $MODEL --filter-threads $FILTER_THREADS --async-semantics" ;;
        sync_movers)  echo "--semantic-model $MODEL --filter-threads $FILTER_THREADS --filter-classes $MOVER_CLASSES" ;;
        async_movers) echo "--semantic-model $MODEL --filter-threads $FILTER_THREADS --async-semantics --filter-classes $MOVER_CLASSES" ;;
        *)            fail "Unknown configuration: $1" ;;
    esac
}

alignment_flags()
{
    case "$1" in
        se3)  echo "--align" ;;
        sim3) echo "--align --correct_scale" ;;
        *)    fail "Unknown alignment: $1" ;;
    esac
}

# ============================================================
# Basic checks
# ============================================================

[[ -x "$PLAYER" ]]   || fail "Player not found: $PLAYER"
[[ -f "$VOCAB" ]]    || fail "Vocabulary not found: $VOCAB"
[[ -f "$MODEL" ]]    || fail "Model not found: $MODEL"
[[ -x "$EVO_APE" ]]  || fail "evo_ape not found: $EVO_APE"
[[ -f "$MANIFEST" ]] || fail "Manifest not found: $MANIFEST"

SEQUENCE_LINES=()
while read -r name data settings sensor alignment t_max_diff; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -f "$data/camera.csv" ]]      || fail "$name: no camera.csv in $data"
    [[ -f "$data/groundtruth.txt" ]] || fail "$name: no groundtruth.txt in $data"
    [[ -f "$settings" ]]             || fail "$name: settings not found: $settings"
    alignment_flags "$alignment" > /dev/null
    SEQUENCE_LINES+=("$name $data $settings $sensor $alignment $t_max_diff")
done < "$MANIFEST"

for config in $CONFIGS; do
    config_flags "$config" > /dev/null
done

mkdir -p "$RESULT_ROOT"
cp "$MANIFEST" "$RESULT_ROOT/manifest.txt"

# Record what produced these results.
{
    echo "date: $(date --iso-8601=seconds)"
    echo "commit: $(git -C "$ORB_ROOT" rev-parse HEAD)"
    echo "uncommitted changes:"
    git -C "$ORB_ROOT" status --short
    echo "model: $MODEL"
    echo "model sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
    echo "configs: $CONFIGS"
    for config in $CONFIGS; do
        echo "  $config: $(config_flags "$config")"
    done
    echo "runs: $RUNS"
    echo "manifest: see manifest.txt"
} > "$RESULT_ROOT/benchmark_info.txt"

# ============================================================
# Runs
# ============================================================

for line in "${SEQUENCE_LINES[@]}"; do
    read -r name data settings sensor alignment t_max_diff <<< "$line"

    for config in $CONFIGS; do
        for run in $(seq 1 "$RUNS"); do
            out="$RESULT_ROOT/$name/${config}_run$run"

            if [[ -f "$out/ape.txt" ]]; then
                echo "skip   $name $config run$run (already done)"
                continue
            fi
            mkdir -p "$out"

            # The player writes feature logs to the working directory.
            (
                cd "$out" || exit 1
                # shellcheck disable=SC2046
                "$PLAYER" "$VOCAB" "$settings" "$data" \
                    --sensor "$sensor" --absolute-timestamps --no-viewer \
                    --output-dir "$out" $(config_flags "$config") \
                    > console.log 2>&1
            ) || echo "WARNING: player failed for $name $config run$run"

            # Monocular replays export CameraTrajectory.txt with the EuRoC
            # exporter: timestamps in nanoseconds, only the largest map's
            # frames. Convert the timestamps to seconds for evo's TUM reader.
            trajectory="$out/CameraTrajectory.txt"
            if [[ "$sensor" == mono && -f "$trajectory" ]]; then
                awk '{ printf "%.9f", $1 / 1e9; for (i = 2; i <= NF; i++) printf " %s", $i; print "" }' \
                    "$trajectory" > "$out/CameraTrajectory_seconds.txt"
                trajectory="$out/CameraTrajectory_seconds.txt"
            fi

            # Inertial replays export IMU-body poses (T_w_b), also in
            # nanoseconds; convert them to camera poses with IMU.T_b_c1.
            if [[ "$sensor" == mono-imu && -f "$trajectory" ]]; then
                "$EVO_PYTHON" "$ORB_ROOT/project/analysis/benchmarks/imu_body_to_camera.py" \
                    "$trajectory" "$settings" "$out/CameraTrajectory_seconds.txt"
                trajectory="$out/CameraTrajectory_seconds.txt"
            fi

            if [[ -f "$trajectory" ]]; then
                # shellcheck disable=SC2046
                "$EVO_APE" tum "$data/groundtruth.txt" "$trajectory" \
                    $(alignment_flags "$alignment") --t_max_diff "$t_max_diff" \
                    --save_results "$out/ape.zip" \
                    > "$out/ape.txt" 2>&1
                # Per-map segments, for runs that lost tracking and started a
                # new map (see evaluate_tracked_segments.py).
                "$EVO_PYTHON" "$ORB_ROOT/project/analysis/benchmarks/evaluate_tracked_segments.py" \
                    "$out" "$data/groundtruth.txt" "$alignment" "$t_max_diff" \
                    > "$out/segments.txt" 2>&1
            else
                echo "no trajectory" > "$out/ape.txt"
            fi

            rmse=$(awk '$1 == "rmse" { print $2 }' "$out/ape.txt")
            echo "done   $name $config run$run  ATE rmse ${rmse:-n/a} m"
        done
    done
done
