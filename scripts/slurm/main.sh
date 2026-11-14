#!/bin/bash
# Main pipeline on DeepSeek-V2-Lite, one GPU.  Order = importance: the tests
# and the experiments behind the central claims come first, ablations and
# extensions of the same experiments (more seeds, other budget levels) last.
GENERATION=5  # allocation from levels and one pooled layer profile per path; earlier generations: no basis,
              # basis for the content path only, entry-by-entry estimates, every width pooled on its own
source "$(dirname "$0")/common.sh"

# The stages are inside a function because bash reads a script while it runs
# it: a function is read completely before it starts, so a job is not disturbed
# when this file is replaced under it (which ended the first jobs of this
# project silently, in the middle of their stage lists).
pipeline() {
    MODEL=models/DeepSeek-V2-Lite
    TAG=deepseek-v2-lite

    # ---- The storage format (chosen from the design study, results/codec_study_*.csv) ----
    export MLAKV_CODES=rise            # rounding rule of the nested codes in every stage below
    OTHER=tread                        # ... and the other rule, for one ablation
    BASIS_OPTS="--content hadamard --rope hadamard"    # latent basis of the checkpoint (scripts/fit_basis.py)
    G=0;   N=512                       # main configuration: content coordinates per scale (0 = one scale per token)
    GA=64; NA=64                       # ablation: the other granularity
    # --------------------------------------------------------------------------------------
    SENS=results/sensitivity_${TAG}_g$N.json
    SERVE="$PY experiments/serving.py --model $MODEL --content-group $G --sensitivity $SENS"
    CORE="bf16 static-C4R4 static-C2R4 static-opt@C4R4 adaptive@C4R4 adaptive@C2R4"

    # Configurations of the ablation tables: the uniform plans, the reference
    # rows and the layer-wise plans at three budgets.
    FEW="bf16 null-read C8R16 C8R8 C4R8 C4R4 C2R8 C2R4 C2R2 opt@C4R4 ladder@C4R4 opt@C2R8 ladder@C2R8 flat-ladder@C2R8 ladder@C2R4"

    # Stages whose result does not involve the estimator are not repeated for a
    # generation that only changed how the sensitivity table is read.  The
    # calibration stages run again: they find their tables and only rewrite the
    # files derived from them.
    for S in basis ref_check e2e_decode codec_study attention_shift; do
        [ -e "$ROOT/done/main.4/$S" ] && touch "$DONE/$S"
    done

    stage tests          $PY -m pytest tests -p no:cacheprovider
    stage tests_$OTHER   env MLAKV_CODES=$OTHER $PY -m pytest tests -p no:cacheprovider

    # The latent basis of the checkpoint.  Every stage below that is marked
    # `after basis` loads the model with it.
    stage basis          $PY scripts/fit_basis.py --model $MODEL $BASIS_OPTS

    # The released checkpoint in our implementation against the reference
    # implementation (float32, real text), without and with the basis.
    after basis && stage ref_check      $PY experiments/reference_check.py --model $MODEL --windows 4 --length 1024

    # Quality of fixed configurations in the main storage format.  In this
    # format most single demotions cost less than 0.001 nats, so the table that
    # orders them is measured on four times the text of the ablations below.
    # The static stage evaluates every configuration of mlakv.eval.configs
    # (about eighty, half a minute each).
    after basis && stage calib_g$N      $PY experiments/calibrate.py --model $MODEL --content-group $G --windows 64 --length 2048
    after calib_g$N && stage static_g$N $PY experiments/static_quality.py --model $MODEL --content-group $G --sensitivity $SENS --windows 48
    # How the allocators read the table (one layer profile per path, every width
    # pooled on its own with or without the test for differences between layers,
    # entry by entry, not at all): the resulting ladders on held-out windows of
    # the training split.
    after calib_g$N && stage estimator_check $PY experiments/estimator_check.py --model $MODEL --content-group $G --sensitivity $SENS
    # The same ladder budgets on the test split when every width is pooled on its
    # own (the reading that needs the entries of all widths).
    LADDERS="ladder@C8R16 ladder@C8R8 ladder@f40 ladder@f33 ladder@C4R8 ladder@C4R4 ladder@f22 ladder@f19 ladder@C2R8 ladder@f16 ladder@C2R4"
    after calib_g$N && stage static_perwidth $PY experiments/static_quality.py --model $MODEL --content-group $G --sensitivity $SENS \
        --windows 48 --estimator pooled --tag _perwidth --configs bf16 null-read $LADDERS

    # Full decode step and the share spent reading the cache, with profiler traces.
    after basis && stage e2e_decode     $PY experiments/e2e_decode.py --model $MODEL --content-group $G \
        --contexts 1024 4096 8192 16384 32768 --batches 1 8 16 --trace-batch 8 --trace-context 8192

    # Design study of the storage format (simulation, in the reference basis): the
    # measurements behind the choices at the top of this file ...
    stage codec_study    $PY experiments/codec_study.py --model $MODEL
    # ... and what the candidate formats do to the attention of each layer.
    stage attention_shift $PY experiments/attention_shift.py --model $MODEL

    # Serving under a budget with periodic dips: all policies and ablations.
    # 200 requests span about 30 service times, i.e. five dips per run.
    after calib_g$N && stage serving_dips  $SERVE --trace dips --requests 200 --seeds 0 1 2

    # Constant pressure (static policies at their best), a random-walk budget,
    # and no pressure at all (overhead of the mechanism).  All further serving
    # experiments take their time scale from the one above (--service-from), so
    # that the arrival processes are the same.
    DIPS=results/serving_${TAG}_dips.csv
    SAME="--service-from $DIPS"
    after calib_g$N && need $DIPS && stage serving_tight $SERVE $SAME --trace tight --seeds 0 1 \
        --policies bf16 static-C8R8 static-C4R8 static-C4R4 static-C2R4 static-opt@C4R4 adaptive@C4R4 adaptive@C2R4
    after calib_g$N && need $DIPS && stage serving_walk  $SERVE $SAME --trace walk --requests 200 --seeds 0 1 2 --policies $CORE
    after calib_g$N && need $DIPS && stage serving_const $SERVE $SAME --trace constant --seeds 0 \
        --policies bf16 static-C4R4 adaptive@C4R4 adaptive@C2R4

    # Ablation: the other scale granularity.
    after basis && stage calib_g$NA      $PY experiments/calibrate.py --model $MODEL --content-group $GA --windows 16 --length 2048
    after calib_g$NA && stage static_g$NA $PY experiments/static_quality.py --model $MODEL --content-group $GA \
        --sensitivity results/sensitivity_${TAG}_g$NA.json --windows 48 --configs $FEW

    # Ablation: the other rounding rule, in the main basis and granularity.
    after basis && stage calib_$OTHER    env MLAKV_CODES=$OTHER $PY experiments/calibrate.py --model $MODEL --content-group $G \
        --windows 16 --length 2048 --tag _$OTHER
    after calib_$OTHER && stage static_$OTHER env MLAKV_CODES=$OTHER $PY experiments/static_quality.py --model $MODEL \
        --content-group $G --sensitivity results/sensitivity_${TAG}_g${N}_$OTHER.json --windows 48 --tag _$OTHER \
        --configs $FEW

    # Ablation: no latent basis (the cache entries of the reference model), both
    # granularities.  MLAKV_NO_BASIS makes the scripts ignore the basis file.
    REF=_refbasis
    for X in "$G $N" "$GA $NA"; do
        set -- $X
        stage calib_ref_g$2  env MLAKV_NO_BASIS=1 $PY experiments/calibrate.py --model $MODEL --content-group $1 \
            --windows 16 --length 2048 --tag $REF
        after calib_ref_g$2 && stage static_ref_g$2 env MLAKV_NO_BASIS=1 $PY experiments/static_quality.py --model $MODEL \
            --content-group $1 --sensitivity results/sensitivity_${TAG}_g$2$REF.json --windows 48 --tag $REF \
            --configs $FEW
    done

    # Extensions.  More seeds for the dips experiment: the same command with a
    # longer seed list continues the stage above (same measured time scale).
    after serving_dips && stage serving_dips_more $SERVE --trace dips --requests 200 --seeds 0 1 2 3 4 5
    # Depth of the dips: where does on-demand demotion start to matter?
    for LOW in 0.2 0.5 0.7; do
        after calib_g$N && need $DIPS && stage serving_low_$LOW $SERVE $SAME --trace dips --requests 200 --seeds 0 1 \
            --low $LOW --tag _low$LOW --policies $CORE
    done
    finish
}
pipeline; exit
