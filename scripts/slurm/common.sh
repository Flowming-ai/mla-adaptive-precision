# Shared set-up of the cluster pipelines (sourced, not executed).
#
# A pipeline script keeps its stage list inside a function and ends with
# `pipeline; exit`.  Bash reads a script while it runs it; without this, a
# pipeline whose file is replaced while a job runs (a synchronisation of the
# repository is enough) stops at the next stage boundary, with exit status 0.
#
# A pipeline is a list of *stages*.  Every stage runs in its own process with
# its own log file and its exit code is recorded; a failing stage does not stop
# the stages after it, because most of them are independent and the queue of
# the GPU partition is hours long.  A stage that needs a file produced by an
# earlier stage states so with `need`, and is skipped if the file is missing.
#
# A stage that finished with exit code 0 leaves a marker in done/<pipeline>/,
# and is not run again: a job that is resubmitted after a time limit or a node
# failure continues where the previous one stopped.  To repeat a stage, remove
# its marker; FORCE=1 ignores all markers.  ONLY="a b" restricts a run to the
# named stages, so FORCE=1 ONLY="a" repeats stage a and nothing else.  A
# pipeline script sets GENERATION when its stages no longer mean what they
# meant (a new version of the method): the markers of earlier generations are
# then ignored.
#
# Two jobs may work on the same pipeline at the same time, for example a
# second job submitted as a continuation of the first.  A stage is locked while
# a job runs it; another job skips it ("BUSY") and goes on with the next
# unfinished stage.  A lock whose job no longer exists is ignored.
#
# While the file PAUSE_<pipeline> exists no further stage is started; the
# stages that are passed over count as unfinished, so the job then waits for
# RETRY_<pipeline> like after a failure.  It is how a pipeline is held after a
# stage whose result decides how the later stages are configured.
#
# A stage that waits (`after`) for a stage another job is running right now will
# become runnable.  A job that has nothing else to do then walks the stage list
# again after a pause instead of giving its GPU back to the queue.
#
# `finish` ends a pipeline.  If stages failed, it waits a limited time for the
# file RETRY_<pipeline> (created by hand after the cause was fixed and the code
# was synchronised) and then starts another pass, in which only the unfinished
# stages run.  If the only unfinished stages are being run by another job, it
# exits at once instead of holding a GPU.
ROOT=${MLAKV_ROOT:-/dpc/kuin0164/fangming/cosc738}
PIPELINE=${PIPELINE:-$(basename "$0" .sh)}
PASS=${PASS:-1}
cd "$ROOT/repo" || exit 1
# Use node-local /tmp for the Triton compile cache by default so parallel jobs
# on a shared Lustre/GPFS filesystem never race on cached .source/.cubin files.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache_${SLURM_JOB_ID:-$$}}
export HF_HOME=$ROOT/cache/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=.venv/bin/python
LOG=$ROOT/logs/${SLURM_JOB_NAME:-local}_${SLURM_JOB_ID:-0}
DONE=$ROOT/done/$PIPELINE${GENERATION:+.$GENERATION}
mkdir -p "$LOG" "$DONE"
FAILED=""   # stages that ran and ended with a non-zero exit code
PAUSED=""   # set when a stage was held back by PAUSE_<pipeline>: the job then waits for RETRY
WAITING=""  # stages that wait for a stage another job is running at the moment
WALK=${WALK:-1}
SKIPPED=""  # stages whose inputs were missing
BUSY=""     # stages that another job is running
JOB=${SLURM_JOB_ID:-$$}
echo "pipeline $PIPELINE, pass $PASS, walk $WALK, logs in $LOG"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.cuda.is_available())"

alive() {  # alive <job>: does that job (Slurm job id, or process id outside Slurm) still exist?
    [ -n "$1" ] || return 1
    if command -v squeue > /dev/null 2>&1; then
        squeue -h -j "$1" -o %i 2>/dev/null | grep -qx "$1"
    else
        kill -0 "$1" 2>/dev/null
    fi
}

stage() {  # stage <name> <command...>
    local name=$1; shift
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then
        return 0
    fi
    if [ -e "$ROOT/PAUSE_$PIPELINE" ] && [ ! -e "$DONE/$name" ]; then
        echo "=== PAUSED $name ($ROOT/PAUSE_$PIPELINE exists)"
        SKIPPED="$SKIPPED paused:$name"
        PAUSED=1
        return 0
    fi
    if [ -z "$FORCE" ] && [ -e "$DONE/$name" ]; then
        echo "=== DONE  $name (finished earlier; remove $DONE/$name to repeat it)"
        return 0
    fi
    local lock="$DONE/$name.lock" owner
    if ! (set -o noclobber; echo "$JOB" > "$lock") 2> /dev/null; then
        owner=$(cat "$lock" 2> /dev/null)
        if [ "$owner" != "$JOB" ] && alive "$owner"; then
            echo "=== BUSY  $name (job $owner is running it)"
            BUSY="$BUSY $name"
            return 0
        fi
        echo "$JOB" > "$lock"  # the lock was left behind by a job that no longer exists
    fi
    echo "=== $(date '+%F %T') START $name: $*"
    "$@" > "$LOG/$name.pass$PASS.log" 2>&1
    local rc=$?
    echo "=== $(date '+%F %T') END   $name rc=$rc"
    echo "$name pass$PASS $rc" >> "$LOG/status.txt"
    if [ $rc -eq 0 ]; then touch "$DONE/$name"; else FAILED="$FAILED $name"; fi
    rm -f "$lock"
    return 0
}

need() {  # need <file...>: succeeds only if all files exist
    local f
    for f in "$@"; do
        if [ ! -e "$f" ]; then
            echo "=== SKIP: required input $f is missing"
            SKIPPED="$SKIPPED $(basename "$f")"
            return 1
        fi
    done
}

after() {  # after <stage...>: succeeds only if those stages have finished
    local s owner
    for s in "$@"; do
        if [ ! -e "$DONE/$s" ]; then
            echo "=== SKIP: stage $s has not finished yet"
            SKIPPED="$SKIPPED after:$s"
            owner=$(cat "$DONE/$s.lock" 2> /dev/null)
            if [ -n "$owner" ] && [ "$owner" != "$JOB" ] && alive "$owner"; then
                WAITING="$WAITING $s"
            fi
            return 1
        fi
    done
}

finish() {  # summary; another pass over the unfinished stages if one is requested in time
    echo "=== pass $PASS finished $(date '+%F %T')"
    cat "$LOG/status.txt" 2> /dev/null
    [ -n "$ONLY" ] && SKIPPED=""  # in a restricted run the inputs of the other stages do not matter
    if [ -z "$FAILED$SKIPPED$BUSY" ]; then
        echo "=== all stages finished"
        exit 0
    fi
    echo "=== failed:${FAILED:- none}; inputs missing:${SKIPPED:- none}; run by another job:${BUSY:- none}"
    if [ -z "$FAILED" ] && [ -z "$PAUSED" ] && [ -n "$WAITING" ] && [ "$WALK" -lt "${MAX_WALKS:-120}" ]; then
        echo "=== stages wait for$WAITING (run by another job): walking the list again in ${WALK_WAIT:-120} s"
        sleep "${WALK_WAIT:-120}"
        export PIPELINE PASS WALK=$((WALK + 1))
        exec bash "$ROOT/repo/scripts/slurm/$PIPELINE.sh"
    fi
    if [ -z "$FAILED" ] && [ -n "$BUSY" ] && [ -z "$PAUSED" ]; then
        echo "=== another job is working on this pipeline; this one ends here"
        exit 0
    fi
    if [ "$PASS" -ge "${MAX_PASSES:-6}" ]; then
        exit 1
    fi
    local wait_min=${RETRY_WAIT_MIN:-60} i
    echo "=== waiting up to $wait_min min for $ROOT/RETRY_$PIPELINE"
    for i in $(seq 1 $((wait_min * 2))); do
        if [ -e "$ROOT/RETRY_$PIPELINE" ]; then
            rm -f "$ROOT/RETRY_$PIPELINE"
            export PIPELINE PASS=$((PASS + 1)) WALK=1
            exec bash "$ROOT/repo/scripts/slurm/$PIPELINE.sh"
        fi
        sleep 30
    done
    echo "=== no retry was requested"
    exit 1
}
