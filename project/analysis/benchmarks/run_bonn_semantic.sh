#!/usr/bin/env bash
#
# Semantic feature rejection on the Bonn RGB-D Dynamic Dataset (RGB-D mode).
#
# Runs each sequence under three configurations, RUNS times each:
#   off    unfiltered ORB-SLAM3 RGB-D
#   sync   synchronous person-mask rejection (every frame, before tracking)
#   async  asynchronous semantics with per-point beliefs
# Both filtered configurations use the YOLO11n-seg 320x320 model with the
# player's default filter policy (class 0, confidence 0.20, IoU 0.70,
# dilation 2, two threads), matching the TUM walking_xyz experiments.
#
# Prepare each sequence once with
#   project/tools/prepare_tum_rgbd.py rgbd_bonn_<name> \
#       --output "$DATA_ROOT/<name>" --skip-missing-images
# Every Bonn archive omits a few depth images that depth.txt lists.
#
# ATE: evo_ape with SE(3) Umeyama alignment and a 20 ms association window.
# Bonn ground truth is about 30 Hz and offset 8-25 ms from the image
# timestamps, so evo's default 10 ms window drops about 40% of the poses.
# groundtruth.txt is used unchanged, as in published Bonn results. It is the
# mocap marker body, not the camera. Its orientation is rotated about 172 deg
# from the camera frame, which does not change ATE. The published 1.9 cm
# marker-to-camera offset changed filtered ATE by at most 1.3 mm in a check
# on person_tracking.
#
# Override, for example:
#   SEQUENCES="crowd crowd2" CONFIGS="off sync" RUNS=1 ./run_bonn_semantic.sh

set -u
set -o pipefail

# ============================================================
# Configuration
# ============================================================

ORB_ROOT="${ORB_ROOT:-$HOME/slam/ORB_SLAM3}"
DATA_ROOT="${DATA_ROOT:-$HOME/slam/datasets/bonn_ready}"
RESULT_ROOT="${RESULT_ROOT:-$HOME/slam/experiment_results/bonn_semantic}"
EVO_APE="${EVO_APE:-$HOME/slam/evo-env/bin/evo_ape}"
MODEL="${MODEL:-$HOME/slam/model_assets/segmentation/yolo11n-seg-320.onnx}"

SEQUENCES="${SEQUENCES:-balloon balloon2 crowd crowd2 person_tracking person_tracking2 moving_nonobstructing_box moving_nonobstructing_box2}"
CONFIGS="${CONFIGS:-off sync async}"
RUNS="${RUNS:-3}"

PLAYER="$ORB_ROOT/project/apps/orbslam_dataset_player"
VOCAB="$ORB_ROOT/Vocabulary/ORBvoc.txt"
SETTINGS="$ORB_ROOT/project/config/Bonn_RGBD.yaml"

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
        off)   echo "" ;;
        sync)  echo "--semantic-model $MODEL" ;;
        async) echo "--semantic-model $MODEL --async-semantics" ;;
        *)     fail "Unknown configuration: $1" ;;
    esac
}

# ============================================================
# Basic checks
# ============================================================

[[ -x "$PLAYER" ]]   || fail "Player not found: $PLAYER"
[[ -f "$VOCAB" ]]    || fail "Vocabulary not found: $VOCAB"
[[ -f "$SETTINGS" ]] || fail "Settings not found: $SETTINGS"
[[ -f "$MODEL" ]]    || fail "Model not found: $MODEL"
[[ -x "$EVO_APE" ]]  || fail "evo_ape not found: $EVO_APE"

for sequence in $SEQUENCES; do
    [[ -f "$DATA_ROOT/$sequence/camera.csv" ]] || fail "Sequence not prepared: $DATA_ROOT/$sequence"
done

mkdir -p "$RESULT_ROOT"

# Record what produced these results.
{
    echo "date: $(date --iso-8601=seconds)"
    echo "commit: $(git -C "$ORB_ROOT" rev-parse HEAD)"
    echo "uncommitted changes:"
    git -C "$ORB_ROOT" status --short
    echo "settings: $SETTINGS"
    echo "model: $MODEL"
    echo "model sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
    echo "sequences: $SEQUENCES"
    echo "configs: $CONFIGS"
    echo "runs: $RUNS"
} > "$RESULT_ROOT/benchmark_info.txt"

# ============================================================
# Runs
# ============================================================

for sequence in $SEQUENCES; do
    data="$DATA_ROOT/$sequence"

    for config in $CONFIGS; do
        for run in $(seq 1 "$RUNS"); do
            out="$RESULT_ROOT/$sequence/${config}_run$run"

            if [[ -f "$out/ape.txt" ]]; then
                echo "skip   $sequence $config run$run (already done)"
                continue
            fi
            mkdir -p "$out"

            # The player writes feature logs to the working directory.
            (
                cd "$out" || exit 1
                # shellcheck disable=SC2046
                "$PLAYER" "$VOCAB" "$SETTINGS" "$data" \
                    --sensor rgbd --absolute-timestamps --no-viewer \
                    --output-dir "$out" $(config_flags "$config") \
                    > console.log 2>&1
            ) || echo "WARNING: player failed for $sequence $config run$run"

            if [[ -f "$out/CameraTrajectory.txt" ]]; then
                "$EVO_APE" tum "$data/groundtruth.txt" "$out/CameraTrajectory.txt" \
                    --align --t_max_diff 0.02 \
                    --save_results "$out/ape.zip" \
                    > "$out/ape.txt" 2>&1
            else
                echo "no trajectory" > "$out/ape.txt"
            fi

            rmse=$(awk '$1 == "rmse" { print $2 }' "$out/ape.txt")
            echo "done   $sequence $config run$run  ATE rmse ${rmse:-n/a} m"
        done
    done
done
