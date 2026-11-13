#!/bin/bash
# Main pipeline on DeepSeek-V2-Lite, one GPU.  Order = importance: the tests
# and the experiments behind the central claims come first, extensions of the
# same experiments (more seeds, other budget levels) last.
source "$(dirname "$0")/common.sh"
MODEL=models/DeepSeek-V2-Lite
TAG=deepseek-v2-lite
S512=results/sensitivity_${TAG}_g512.json
S64=results/sensitivity_${TAG}_g64.json
SERVE="$PY experiments/serving.py --model $MODEL --sensitivity $S512"
CORE="bf16 static-C4R4 static-C2R4 static-opt@C4R4 adaptive@C4R4 adaptive@C2R4"

stage tests          $PY -m pytest tests -p no:cacheprovider

# The released checkpoint in our implementation against the reference
# implementation (float32, real text): the basis of everything below.
stage ref_check      $PY experiments/reference_check.py --model $MODEL --windows 4 --length 1024

# Quality of fixed configurations.  One scale per token is the configuration
# with the fast read kernel; eight scales per token is the finer quantiser.
stage calib_g512     $PY experiments/calibrate.py --model $MODEL --content-group 0 --windows 16 --length 2048
need $S512 && stage static_g512   $PY experiments/static_quality.py --model $MODEL --content-group 0 --sensitivity $S512 --windows 48
stage calib_g64      $PY experiments/calibrate.py --model $MODEL --content-group 64 --windows 16 --length 2048
need $S64 && stage static_g64     $PY experiments/static_quality.py --model $MODEL --content-group 64 --sensitivity $S64 --windows 48

# Serving under a budget with periodic dips: all policies and ablations.
# 200 requests span about 30 service times, i.e. five dips per run.
need $S512 && stage serving_dips  $SERVE --trace dips --requests 200 --seeds 0 1 2

# Constant pressure (static policies at their best), a random-walk budget,
# and no pressure at all (overhead of the mechanism).  All further serving
# experiments take their time scale from the one above (--service-from), so
# that the arrival processes are the same.
DIPS=results/serving_${TAG}_dips.csv
SAME="--service-from $DIPS"
need $S512 $DIPS && stage serving_tight $SERVE $SAME --trace tight --seeds 0 1 \
    --policies bf16 static-C8R8 static-C4R8 static-C4R4 static-C2R4 static-opt@C4R4 adaptive@C4R4 adaptive@C2R4
need $S512 $DIPS && stage serving_walk  $SERVE $SAME --trace walk --requests 200 --seeds 0 1 2 --policies $CORE
need $S512 $DIPS && stage serving_const $SERVE $SAME --trace constant --seeds 0 \
    --policies bf16 static-C4R4 adaptive@C4R4 adaptive@C2R4

# Ablation of the confidence bound: allocators that take the measured
# sensitivities at face value (z = 0) instead of the upper bound (z = 2).
need $S512 && stage static_z0     $PY experiments/static_quality.py --model $MODEL --content-group 0 --sensitivity $S512 \
    --windows 48 --z 0 --tag _z0 --configs bf16 opt@C8R8 ladder@C8R8 opt@C4R8 ladder@C4R8 opt@C4R4 ladder@C4R4 opt@C2R4 ladder@C2R4

# Extensions.  More seeds for the dips experiment: the same command with a
# longer seed list continues the stage above (same measured time scale).
need $S512 && after serving_dips && stage serving_dips_more $SERVE --trace dips --requests 200 --seeds 0 1 2 3 4 5
# Depth of the dips: where does on-demand demotion start to matter?
for LOW in 0.2 0.5 0.7; do
    need $S512 $DIPS && stage serving_low_$LOW $SERVE $SAME --trace dips --requests 200 --seeds 0 1 \
        --low $LOW --tag _low$LOW --policies $CORE
done

# Design study of the storage format (simulation only; independent of the stages above).
stage codec_study $PY experiments/codec_study.py --model $MODEL
finish
