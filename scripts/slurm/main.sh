#!/bin/bash
# Main pipeline on DeepSeek-V2-Lite, one GPU.  Order = importance: the tests
# and the experiments behind the central claim come first.
source "$(dirname "$0")/common.sh"
MODEL=models/DeepSeek-V2-Lite
TAG=deepseek-v2-lite
S512=results/sensitivity_${TAG}_g512.json
S64=results/sensitivity_${TAG}_g64.json

stage tests          $PY -m pytest tests -p no:cacheprovider

# The released checkpoint in our implementation against the reference
# implementation (float32, real text): the basis of everything below.
stage ref_check      $PY experiments/reference_check.py --model $MODEL --windows 4 --length 1024

# One scale per token (the configuration with the fast read kernel).
stage calib_g512     $PY experiments/calibrate.py --model $MODEL --content-group 0 --windows 16 --length 2048
need $S512 && stage static_g512   $PY experiments/static_quality.py --model $MODEL --content-group 0 --sensitivity $S512 --windows 48
need $S512 && stage serving_dips  $PY experiments/serving.py --model $MODEL --sensitivity $S512 --trace dips

# Eight scales per token (finer quantiser, slower read): quality side only.
stage calib_g64      $PY experiments/calibrate.py --model $MODEL --content-group 64 --windows 16 --length 2048
need $S64 && stage static_g64     $PY experiments/static_quality.py --model $MODEL --content-group 64 --sensitivity $S64 --windows 48

# Other budget traces: random walk, no pressure at all, constant pressure.
need $S512 && stage serving_walk  $PY experiments/serving.py --model $MODEL --sensitivity $S512 --trace walk
need $S512 && stage serving_const $PY experiments/serving.py --model $MODEL --sensitivity $S512 --trace constant \
    --seeds 0 --policies bf16 static-C4R4 adaptive@C4R4 adaptive@C2R4
need $S512 && stage serving_tight $PY experiments/serving.py --model $MODEL --sensitivity $S512 --trace tight \
    --seeds 0 1 --policies bf16 static-C8R8 static-C4R8 static-C4R4 static-C2R4 static-opt@C4R4 adaptive@C4R4 adaptive@C2R4
finish
