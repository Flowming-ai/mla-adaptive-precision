#!/bin/bash
# Smoke pipeline: every experiment script once, with tiny settings, in about
# ten minutes.  It answers three questions before a long job is queued: do the
# kernels pass their tests on this GPU, does the real checkpoint load, and how
# long does a calibration window or a serving run take here.  Its numbers go to
# results/smoke/ and are never used as measurements.
FORCE=1  # a smoke run always runs everything
source "$(dirname "$0")/common.sh"

# The stages are inside a function because bash reads a script while it runs
# it: a function is read completely before it starts, so a job is not disturbed
# when this file is replaced under it (which ended the first jobs of this
# project silently, in the middle of their stage lists).
pipeline() {
    MODEL=models/DeepSeek-V2-Lite
    export MLAKV_RESULTS=$ROOT/repo/results/smoke
    mkdir -p "$MLAKV_RESULTS"
    S=$MLAKV_RESULTS/sensitivity_deepseek-v2-lite_g512.json

    stage tests    $PY -m pytest tests -p no:cacheprovider
    stage ref_check $PY experiments/reference_check.py --model $MODEL --windows 1 --length 512
    stage calib    $PY experiments/calibrate.py --model $MODEL --content-group 0 --windows 2 --length 2048 \
        --additivity-plans 3
    need $S && stage static  $PY experiments/static_quality.py --model $MODEL --content-group 0 --sensitivity $S \
        --windows 2
    need $S && stage serving $PY experiments/serving.py --model $MODEL --sensitivity $S --trace dips \
        --requests 16 --seeds 0 --policies bf16 static-C4R4 adaptive@C4R4
    stage kernels  $PY experiments/kernel_latency.py --content-group 512 --tag _g512 \
        --contexts 4096 32768 --batches 8 --reps 10
    stage e2e      $PY experiments/e2e_decode.py --model $MODEL --contexts 4096 --batches 8 --steps 10
    finish
}
pipeline; exit
