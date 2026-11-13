#!/bin/bash
# Second pipeline, independent of the main one: benchmarks on this GPU, the
# small model (trained here, then taken through the whole method), LongBench.
GENERATION=2  # the cache entries are kept in a latent basis from here on (scripts/fit_basis.py)
source "$(dirname "$0")/common.sh"
LITE=models/DeepSeek-V2-Lite
CHAT=models/DeepSeek-V2-Lite-Chat
SMALL=models/mla-small
BASIS_OPTS="--content hadamard"

# Read latency of the kernels and cost of demotion (synthetic cache, one layer).
stage kernels_g512   $PY experiments/kernel_latency.py --content-group 512 --tag _g512 \
    --contexts 1024 2048 4096 8192 16384 32768 65536 131072 --batches 1 8 32
stage kernels_g64    $PY experiments/kernel_latency.py --content-group 64 --tag _g64 \
    --contexts 1024 2048 4096 8192 16384 32768 65536 131072 --batches 1 8 32
stage conversion     $PY experiments/conversion_cost.py --contexts 4096 16384 65536

# LongBench-E with the chat model: its own basis and its own sensitivity table
# for the layer-wise plans.
CS=results/sensitivity_deepseek-v2-lite-chat_g512.json
need $CHAT/REVISION && stage basis_chat $PY scripts/fit_basis.py --model $CHAT $BASIS_OPTS
after basis_chat && stage calib_chat $PY experiments/calibrate.py --model $CHAT --content-group 0 \
    --windows 12 --length 2048 --additivity-plans 6
after calib_chat && stage longbench $PY experiments/longbench_eval.py --model $CHAT \
    --content-group 0 --sensitivity $CS --per-bucket 15 \
    --configs bf16 C8R16 C8R8 C4R8 C4R4 C2R4 snapmla quantmla-rtn-C4R4 quantmla-rtn-C2R4 \
              opt@C4R4 ladder@C4R4 ladder@C2R4

# The small model: train it, then basis, calibration, static quality and
# serving on it.  It is trained on windows of 4,096 tokens and never evaluated
# beyond that context length (rotary position encodings do not extrapolate).
# The stages that use it wait for the end of the training stage (`after`), not
# for the checkpoint file: a second job must not pick up a checkpoint that is
# still being written.
# Training does not involve the cache: a checkpoint trained by the first
# generation of this pipeline is kept.
[ -e "$ROOT/done/side/train_small" ] && touch "$DONE/train_small"
stage train_small    $PY scripts/train_small.py --tokenizer $LITE --out $SMALL --length 4096 --batch 8 --steps 12000
SS=results/sensitivity_mla-small_g128.json
after train_small && stage basis_small   $PY scripts/fit_basis.py --model $SMALL $BASIS_OPTS
after basis_small && stage small_calib   $PY experiments/calibrate.py --model $SMALL --content-group 0 --windows 16 --length 2048
after small_calib && stage small_static  $PY experiments/static_quality.py --model $SMALL --content-group 0 --sensitivity $SS --windows 48
after small_calib && stage small_serving $PY experiments/serving.py --model $SMALL --sensitivity $SS --trace dips \
    --prompt-lengths 1024 2048 3072 --output-length 128
after basis_small && stage small_e2e $PY experiments/e2e_decode.py --model $SMALL \
    --contexts 1024 4096 8192 16384 --batches 1 8 16 --trace-batch 8 --trace-context 4096
finish
