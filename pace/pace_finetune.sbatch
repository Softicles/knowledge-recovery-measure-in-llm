#!/bin/bash
# Runs TOFU_finetune_pace.ipynb as a Slurm batch job on PACE ICE.
#
# Usage (from the folder that holds this script and the notebook):
#   TOFU_SIZE=1B TOFU_ROLE=full     sbatch pace_finetune.sbatch
#   TOFU_SIZE=1B TOFU_ROLE=retain90 sbatch pace_finetune.sbatch
#   TOFU_SIZE=1B TOFU_ROLE=full TOFU_SMOKE_TEST=1 sbatch pace_finetune.sbatch    # 2-minute trial first
# Optional: TOFU_OPTIM=paged_adamw_8bit (same value for full and retain90), TOFU_WORK_DIR=/path (default ~/scratch/tofu)
#
# Watch it with: squeue -u $USER      Log: tofu-finetune-<jobid>.out
# The executed notebook (all output, loss, spot check) is saved in $TOFU_WORK_DIR/runs/.

#SBATCH -J tofu-finetune
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o tofu-finetune-%j.out
# One GPU with native bfloat16 (A100, H100, H200 or L40S; not V100 or RTX 6000).
# To ask for a specific type, replace the line below with e.g. "#SBATCH --gres=gpu:A100:1".
# The type names this cluster uses are listed by:  sinfo -o "%P %G"
#SBATCH --gres=gpu:1

set -eo pipefail

WORK_DIR="${TOFU_WORK_DIR:-$HOME/scratch/tofu}"
export HF_HOME="${HF_HOME:-$WORK_DIR/hf_cache}"
export TOFU_SIZE="${TOFU_SIZE:-1B}" TOFU_ROLE="${TOFU_ROLE:-full}"

module load anaconda3                       # if the name differs: module avail conda
eval "$(conda shell.bash hook)"
conda activate "$WORK_DIR/env"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p "$WORK_DIR/runs"
echo "Job $SLURM_JOB_ID on $(hostname): size=$TOFU_SIZE role=$TOFU_ROLE smoke=${TOFU_SMOKE_TEST:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv

jupyter nbconvert --to notebook --execute TOFU_finetune_pace.ipynb \
    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 \
    --output-dir "$WORK_DIR/runs" \
    --output "TOFU_finetune_${TOFU_SIZE}_${TOFU_ROLE}_${SLURM_JOB_ID:-local}.ipynb"
