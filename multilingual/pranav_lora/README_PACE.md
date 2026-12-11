# Pranav's LoRA Unlearning Pipeline on PACE ICE

This package trains the two configurations assigned to Pranav:

- GA + LoRA on TOFU forget10
- NPO + LoRA on TOFU forget10/retain90

Starting checkpoint: `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`.

The training loss definitions mirror OpenUnlearning's GA and NPO implementations. LoRA is applied only to the trainable update; the base model stays frozen. Adapters are saved every epoch. A separate merge step produces a standard Hugging Face checkpoint for OpenUnlearning evaluation.

## 1. Start a PACE ICE GPU session

Use Georgia Tech PACE ICE Open OnDemand / Jupyter and request approximately:

- 1 GPU: A100 40 GB preferred
- 8 CPU cores
- 64 GB RAM
- 6 hours for the first full run (you can request more if your queue allows)

Open a Terminal inside JupyterLab. The training itself runs as Python scripts, so you do not need to run it inside notebook cells.

Verify the GPU:

```bash
nvidia-smi
```

## 2. Put caches and environments in scratch

```bash
mkdir -p ~/scratch/huggingface ~/scratch/.cache/pip ~/scratch/.cache/uv ~/scratch/envs ~/scratch/tofu_lora_project

export HF_HOME=~/scratch/huggingface
export HUGGINGFACE_HUB_CACHE=~/scratch/huggingface/hub
export HF_DATASETS_CACHE=~/scratch/huggingface/datasets
export PIP_CACHE_DIR=~/scratch/.cache/pip
export UV_CACHE_DIR=~/scratch/.cache/uv
```

You should re-run these `export` commands after starting a new PACE session, or put them in a small shell script that you source.

## 3. Create the Python environment

```bash
module load uv
uv venv ~/scratch/envs/tofu_lora --python 3.11
source ~/scratch/envs/tofu_lora/bin/activate

cd ~/scratch/tofu_lora_project
uv pip install -r requirements.txt
```

If you want this environment available as a Jupyter kernel:

```bash
uv pip install ipykernel
python -m ipykernel install --user --name tofu_lora --display-name "Python (TOFU LoRA)"
```

## 4. Copy this package to PACE

Upload these files into `~/scratch/tofu_lora_project/`:

- `train_lora_unlearn.py`
- `merge_adapter.py`
- `quick_check.py`
- `requirements.txt`
- `run_commands.sh`

Then:

```bash
cd ~/scratch/tofu_lora_project
source ~/scratch/envs/tofu_lora/bin/activate
```

## 5. Verify the TOFU model and data before training

Run:

```bash
python - <<'PY'
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_id = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
forget = load_dataset("locuslab/TOFU", "forget10", split="train")
retain = load_dataset("locuslab/TOFU", "retain90", split="train")
print("forget10 rows:", len(forget))
print("retain90 rows:", len(retain))
print("sample question:", forget[0]["question"])
print("sample answer:", forget[0]["answer"])

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="cuda",
)
print("model loaded:", model.config._name_or_path)
print("GPU:", torch.cuda.get_device_name(0))
PY
```

Do not continue until this runs successfully.

## 6. Run a tiny GA-LoRA smoke test first

This verifies the dataset, chat formatting, LoRA injection, optimizer, checkpoint saving, and GPU memory before committing to a full run.

```bash
python train_lora_unlearn.py \
  --method ga \
  --output_dir ~/scratch/tofu_lora_runs/ga_lora_smoke \
  --epochs 1 \
  --batch_size 2 \
  --grad_accum 2 \
  --lr 1e-5
```

Expected signs of success:

- It prints the forget/retain dataset sizes.
- `print_trainable_parameters()` shows only a small fraction of the model is trainable.
- Training prints losses, learning rate, and peak GPU memory.
- `~/scratch/tofu_lora_runs/ga_lora_smoke/adapter_final/` exists.
- `training_summary.json` and `logs/train_log.csv` exist.

## 7. Run full GA-LoRA

The defaults below use the OpenUnlearning baseline training budget: 10 epochs, LR 1e-5, and one warmup epoch. Effective batch size is `4 x 8 = 32` on one GPU.

```bash
python train_lora_unlearn.py \
  --method ga \
  --output_dir ~/scratch/tofu_lora_runs/ga_lora \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum 8 \
  --lr 1e-5 \
  --weight_decay 0.01 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05
```

What GA does: it minimizes the negative of the normal forget-set language-model loss. Since the base weights are frozen, only LoRA adapter parameters are changed.

## 8. Sanity-check GA-LoRA responses

```bash
python quick_check.py \
  --adapter ~/scratch/tofu_lora_runs/ga_lora/adapter_final \
  --n 5
```

This is only a qualitative check. It is not your final TOFU evaluation.

## 9. Run full NPO-LoRA

NPO needs the original TOFU-finetuned checkpoint as a frozen reference model and also uses retain90 examples. The code follows OpenUnlearning's NPO defaults: beta=0.1, alpha=1, gamma=1, retain loss=NLL.

```bash
python train_lora_unlearn.py \
  --method npo \
  --output_dir ~/scratch/tofu_lora_runs/npo_lora \
  --epochs 10 \
  --batch_size 4 \
  --grad_accum 8 \
  --lr 1e-5 \
  --weight_decay 0.01 \
  --beta 0.1 \
  --alpha 1.0 \
  --gamma 1.0 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05
```

Then sanity-check it:

```bash
python quick_check.py \
  --adapter ~/scratch/tofu_lora_runs/npo_lora/adapter_final \
  --n 5
```

## 10. What is intentionally held constant

For your controlled comparison, record these values and make sure Pramodh uses the same values for his full-parameter runs unless the team explicitly decides to perform a matched hyperparameter sweep:

- Starting checkpoint
- TOFU forget10 and retain90 splits
- Chat template / system prompt
- Maximum sequence length
- GA and NPO mathematical objectives
- Number of epochs
- Effective batch size
- Optimizer family
- Learning-rate schedule
- Seed
- Evaluation settings

The intended difference is the parameter-update strategy: LoRA adapters versus full model weights.

## 11. Merge the final adapter for standard TOFU evaluation

OpenUnlearning currently does not directly load LoRA-modified models. Merge the adapter into a temporary/full Hugging Face checkpoint before evaluation.

GA:

```bash
python merge_adapter.py \
  --adapter ~/scratch/tofu_lora_runs/ga_lora/adapter_final \
  --output_dir ~/scratch/tofu_lora_runs/ga_lora/merged_final
```

NPO:

```bash
python merge_adapter.py \
  --adapter ~/scratch/tofu_lora_runs/npo_lora/adapter_final \
  --output_dir ~/scratch/tofu_lora_runs/npo_lora/merged_final
```

Merging does not change what was trainable during unlearning. It only folds the learned LoRA delta into the frozen base weights so ordinary Hugging Face/OpenUnlearning evaluation can load the result.

## 12. Install OpenUnlearning in a separate evaluation environment

Using a separate environment reduces the chance that its dependencies disturb your training environment.

```bash
cd ~/scratch

git clone https://github.com/locuslab/open-unlearning.git
cd open-unlearning

module load uv
uv venv ~/scratch/envs/open_unlearning_eval --python 3.11
source ~/scratch/envs/open_unlearning_eval/bin/activate

uv pip install -e ".[lm-eval]"
```

You do not need FlashAttention for this workflow; override attention to `sdpa` in the evaluation commands below.

Download OpenUnlearning's reference evaluation logs (including retain90 logs used for Forget Quality):

```bash
python setup_data.py --eval
```

## 13. Evaluate GA-LoRA with the standard TOFU evaluator

```bash
cd ~/scratch/open-unlearning
source ~/scratch/envs/open_unlearning_eval/bin/activate

python src/eval.py --config-name=eval.yaml \
  experiment=eval/tofu/default \
  model=Llama-3.2-1B-Instruct \
  model.model_args.pretrained_model_name_or_path=$HOME/scratch/tofu_lora_runs/ga_lora/merged_final \
  model.tokenizer_args.pretrained_model_name_or_path=$HOME/scratch/tofu_lora_runs/ga_lora/merged_final \
  model.model_args.attn_implementation=sdpa \
  forget_split=forget10 \
  retain_logs_path=saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json \
  task_name=GA_LORA_FINAL
```

## 14. Evaluate NPO-LoRA

```bash
python src/eval.py --config-name=eval.yaml \
  experiment=eval/tofu/default \
  model=Llama-3.2-1B-Instruct \
  model.model_args.pretrained_model_name_or_path=$HOME/scratch/tofu_lora_runs/npo_lora/merged_final \
  model.tokenizer_args.pretrained_model_name_or_path=$HOME/scratch/tofu_lora_runs/npo_lora/merged_final \
  model.model_args.attn_implementation=sdpa \
  forget_split=forget10 \
  retain_logs_path=saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json \
  task_name=NPO_LORA_FINAL
```

Evaluation outputs are stored under `saves/eval/<task_name>/`.

## 15. Evaluate an intermediate epoch for the forgetting-strength sweep

Example for GA epoch 5:

```bash
source ~/scratch/envs/tofu_lora/bin/activate
cd ~/scratch/tofu_lora_project

rm -rf ~/scratch/tofu_lora_runs/tmp_merged_ga_epoch05
python merge_adapter.py \
  --adapter ~/scratch/tofu_lora_runs/ga_lora/adapters/epoch_05 \
  --output_dir ~/scratch/tofu_lora_runs/tmp_merged_ga_epoch05
```

Then run the same OpenUnlearning evaluation command, changing the model/tokenizer path and `task_name`. After saving the evaluation JSON, delete the temporary merged checkpoint:

```bash
rm -rf ~/scratch/tofu_lora_runs/tmp_merged_ga_epoch05
```

Repeat only for the epoch checkpoints the team wants to analyze.

## 16. Files you should hand to the team

For both GA-LoRA and NPO-LoRA, keep:

- `adapter_final/`
- `adapters/epoch_XX/` intermediate adapters
- `run_config.json`
- `training_summary.json`
- `logs/train_log.csv`
- standard TOFU evaluation result directory from OpenUnlearning

You do not need to permanently keep every merged checkpoint. Keep the final merged model if storage allows; intermediate merged models can be temporary.

## 17. Before Pramodh starts full-parameter experiments

Give him these exact experimental choices:

- base model: `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- splits: forget10 / retain90
- max length: 512
- epochs: 10
- effective batch size: 32
- LR: 1e-5
- weight decay: 0.01
- warmup: 1 epoch
- seed: 42
- GA definition: negative forget-set LM loss
- NPO: beta 0.1, alpha 1, gamma 1, retain NLL

If the team later tunes learning rate or unlearning strength, do a matched sweep for both full and LoRA settings rather than changing only one side of the comparison.
