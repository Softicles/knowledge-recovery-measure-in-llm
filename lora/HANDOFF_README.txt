LoRA Unlearning Handoff
=======================

Base model:
open-unlearning/tofu_Llama-3.2-1B-Instruct_full

Dataset:
locuslab/TOFU

Splits:
forget10
retain90

Selected models
---------------

1. GA-LoRA epoch 5
Folder:
models/GA_LoRA_epoch_05

Standard evaluation:
Forget QA-ROUGE: 0.581483
Model Utility:    0.547037
Forget Quality:   5.137999e-16

2. NPO-LoRA epoch 6
Folder:
models/NPO_LoRA_epoch_06

Standard evaluation:
Forget QA-ROUGE: 0.586455
Model Utility:    0.549334
Forget Quality:   1.730835e-15

Original model:
Forget QA-ROUGE: 0.823293
Model Utility:    0.600950

LoRA configuration
------------------
r = 16
alpha = 32
dropout = 0.05

Target modules:
q_proj
k_proj
v_proj
o_proj
gate_proj
up_proj
down_proj

Approximately 0.9% of model parameters were trainable.

Important:
The base model weights are NOT included in this archive.
Load the original Hugging Face base model and then attach the
corresponding PEFT adapter.

The GA5 and NPO6 checkpoints were selected because they have
very similar standard forgetting strength and retained utility,
making them suitable for a controlled adversarial-recovery comparison.
