# GA / NPO with LoRA

From `lora_handoff.zip` in the team Drive (original note: [HANDOFF_README.txt](HANDOFF_README.txt)).
The archive has no training code: only logs, results and the 2 selected adapters.

**LoRA:** freeze the model, train only a small low-rank add-on next to each layer
- Settings ([adapter_config.json](adapter_config.json)): r = 16, alpha = 32, dropout = 0.05
- Added to all 7 projection layers: q, k, v, o (attention) + gate, up, down (MLP)
- ⇒ about 0.9% of the weights are trainable
- Starts from `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`, forgets `forget10`, keeps `retain90`

## WHAT'S HERE

```
logs/ga_lora_train_log.csv       GA loss per optimizer step (+ GPU memory)
logs/npo_lora_train_log.csv      NPO loss per step: forget loss + retain loss
results/lora_evaluation_summary.csv   TOFU metrics for every epoch (GA 3–7, NPO 1–10)
results/openunlearning/*.json    full open-unlearning output for the original model, GA epoch 5, NPO epoch 6
```

## SELECTED CHECKPOINTS

| Model | Forget ROUGE | Model Utility | Forget Quality |
|---|---|---|---|
| Original (before unlearning) | 0.82 | 0.60 | 1.9e-22 |
| GA-LoRA epoch 5 | 0.58 | 0.55 | 5.1e-16 |
| NPO-LoRA epoch 6 | 0.59 | 0.55 | 1.7e-15 |

- Why these 2? → they forgot about the same amount *and* kept about the same utility
  - ⇒ a fair comparison: if one leaks more facts under other prompts, it's the method, not the strength
- Note: later epochs forget more, but cost usefulness
  - Ex: GA epoch 7 → Forget ROUGE 0.40, but Utility drops to 0.29

## NOT INCLUDED

- `adapter_model.safetensors` (45 MB each) and tokenizer copies (17 MB each) → model files stay in the team Drive
- To use an adapter: load the base model from Hugging Face, then attach the adapter with PEFT
