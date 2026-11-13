#!/bin/bash
# Slurm entry point.  It only hands over to a pipeline script inside the
# repository, so that the pipeline can still be corrected while the job waits
# in the queue (the queue of the GPU partition is several hours long).
#
#   PIPELINE=main sbatch --job-name=mla-main --time=30:00:00 scripts/slurm/submit_wrapper.sh
#
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=/dpc/kuin0164/fangming/cosc738/logs/%x_%j.out
ROOT=${MLAKV_ROOT:-/dpc/kuin0164/fangming/cosc738}
PIPELINE=${PIPELINE:?set PIPELINE to the name of a script in scripts/slurm (without .sh)}
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date), pipeline=$PIPELINE"
if [ ! -f "$ROOT/READY_$PIPELINE" ]; then
    echo "marker $ROOT/READY_$PIPELINE is missing: the pipeline was not released, nothing is run"
    exit 3
fi
exec bash "$ROOT/repo/scripts/slurm/$PIPELINE.sh"
