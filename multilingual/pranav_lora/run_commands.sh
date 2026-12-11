#!/usr/bin/env bash
set -euo pipefail

# Run from the directory containing the Python scripts.
# Adjust OUT_ROOT if you want a different scratch location.
OUT_ROOT="${SCRATCH:-$HOME/scratch}/tofu_lora_runs"
mkdir -p "$OUT_ROOT"

python train_lora_unlearn.py \
  --method ga \
  --output_dir "$OUT_ROOT/ga_lora" \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum 8 \
  --lr 1e-5 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05

python train_lora_unlearn.py \
  --method npo \
  --output_dir "$OUT_ROOT/npo_lora" \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum 8 \
  --lr 1e-5 \
  --beta 0.1 \
  --alpha 1.0 \
  --gamma 1.0 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05
