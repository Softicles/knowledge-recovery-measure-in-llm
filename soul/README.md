# SOUL experiments (Joshua George)

**SOUL:** GA / NPO unlearning trained with the second-order optimizer SophiaG instead of AdamW

Notebooks, in the order they were made:

| Notebook | What it does |
|---|---|
| `Josh_SOUL_Colab.ipynb` | First version: SOUL-GA / SOUL-NPO + AdamW controls on forget10 / retain90 |
| `Josh_SOUL__Template.ipynb` | 1B SOUL GA / NPO, following the team's LoRA notebook template |
| `Josh_SOUL_Evaluation_Fixed.ipynb` | One-epoch pilot results, after fixing the evaluation |
| `Josh_SOUL_10Epoch_LoRA.ipynb` | 10-epoch GA and NPO LoRA runs, checkpoint every epoch |
| `Josh_SOUL_GA_6_vs_10_Epochs.md` | Note: epoch 6 keeps more utility than epoch 10 |
| `Josh_SOUL_All_Epoch_Evaluation.ipynb` | Official evaluation of all 20 saved LoRA checkpoints (no training) |
| `Josh_SOUL_Drive_Baseline_v2.ipynb` | SOUL starting from the raw Llama 3.2 weights in Drive |
| `Josh_SOUL_Existing_TOFU_v3.ipynb` | SOUL starting from an already TOFU-trained checkpoint |
| `Josh_SOUL_Multilingual_Evaluation.ipynb` | English-trained SOUL models tested in French / Hindi (no training) |
| `Josh_SOUL_Multilingual_Checkpoint_Sweep.ipynb` | Same, for every saved checkpoint |
| `Josh_SOUL_French_Hindi_Training.ipynb` | SOUL trained directly in French / Hindi, from the multilingual full model |
| `Josh_SOUL_French_Hindi_6Epoch_Checkpoints.ipynb` | Same, 6 epochs, 8 models (GA/NPO × Full/LoRA × fr/hi) |

Note: `Drive_Baseline_v2` and `Existing_TOFU_v3` carry their helper code as a base64 zip inside one cell,
so they run without extra files. The trained adapters stay in the team Drive (too big for GitHub).
