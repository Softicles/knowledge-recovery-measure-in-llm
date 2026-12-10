#!/bin/bash
# Runs TOFU_eval_pace.ipynb as a Slurm batch job on PACE ICE. One job = one size + one language.
#
# Usage (from the folder that holds this script and the notebook):
#   TOFU_SIZE=1B TOFU_LANG=en sbatch pace_eval.sbatch
#   TOFU_SIZE=1B TOFU_LANG=fr sbatch pace_eval.sbatch
#   TOFU_SIZE=1B TOFU_LANG=hi sbatch pace_eval.sbatch
#   TOFU_SIZE=1B TOFU_LANG=hi TOFU_LIMIT=8 sbatch pace_eval.sbatch           # quick smoke test
# Optional: TOFU_MODEL_SET=public (default multilingual), TOFU_USE_RETAIN90=0, TOFU_WORK_DIR=/path (default ~/scratch/tofu)
# Unlearned models are listed in the notebook's Settings cell (UNLEARNED / ADAPTERS).
#
# Watch it with: squeue -u $USER      Log: tofu-eval-<jobid>.out
# The executed notebook (with the results table) is saved in $TOFU_WORK_DIR/runs/; the numbers are in
# $TOFU_WORK_DIR/evaluation_runs/<SIZE>_<LANG>_<MODEL_SET>/summary.csv.

#SBATCH -J tofu-eval
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o tofu-eval-%j.out
# One GPU. Evaluation runs in bfloat16, so use an A100, H100, H200 or L40S (not V100 or RTX 6000).
# To ask for a specific type, replace the line below with e.g. "#SBATCH --gres=gpu:A100:1".
# The type names this cluster uses are listed by:  sinfo -o "%P %G"
#SBATCH --gres=gpu:1

set -eo pipefail

WORK_DIR="${TOFU_WORK_DIR:-$HOME/scratch/tofu}"
export HF_HOME="${HF_HOME:-$WORK_DIR/hf_cache}"
export TOFU_SIZE="${TOFU_SIZE:-1B}" TOFU_LANG="${TOFU_LANG:-hi}" TOFU_MODEL_SET="${TOFU_MODEL_SET:-multilingual}"

module load anaconda3                       # if the name differs: module avail conda
eval "$(conda shell.bash hook)"
conda activate "$WORK_DIR/env"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p "$WORK_DIR/runs"
echo "Job $SLURM_JOB_ID on $(hostname): size=$TOFU_SIZE lang=$TOFU_LANG model_set=$TOFU_MODEL_SET limit=${TOFU_LIMIT:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv

jupyter nbconvert --to notebook --execute TOFU_eval_pace.ipynb \
    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 \
    --output-dir "$WORK_DIR/runs" \
    --output "TOFU_eval_${TOFU_SIZE}_${TOFU_LANG}_${TOFU_MODEL_SET}_${SLURM_JOB_ID:-local}.ipynb"
