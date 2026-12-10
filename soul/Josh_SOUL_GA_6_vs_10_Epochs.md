# Reduced-epoch comparison: SOUL-GA LoRA

Saved epoch-6 weights give better utility and output stability than epoch 10. No GPU was restarted and no training was repeated. The guarded and fixed-budget epoch-6 checkpoint fingerprints are identical, so the existing official evaluation applies to the same weights.

| GA checkpoint | Forget Quality | Forget QA-ROUGE (lower = less overlap) | Model Utility | Forget answers with repeated-word loops | Retain answers with repeated-word loops |
|---|---:|---:|---:|---:|---:|
| Epoch 6, 78 updates | 1.02724e-14 | 0.582876 | 0.508924 | 0/400 | 0/400 |
| Epoch 10, 130 updates | 0.036570 | 0.348477 | 0.087165 | 45/400 | 45/400 |

Original baseline utility: 0.599414. A repeated-word loop means at least five identical consecutive word tokens, with punctuation ignored. Epoch 6 also had zero repeated-phrase flags under the definition in repetition_audit.json; its maximum identical-word run was two. Empty/punctuation-only responses were absent in both evaluated sets.

The six-epoch checkpoint is substantially better for utility and repetition, with weaker forgetting. It still correctly outputs the forgotten author name Hsiao Yun-Hwa on the example name question, so it is not evidence of complete unlearning. No claim is made that six is the optimal epoch among all saved checkpoints.

GA epoch-6 checkpoint: https://drive.google.com/drive/folders/1pKa4l8KNqD7EdEHNJvtNLqPWucRCmpK5

For context, NPO at six epochs had utility 0.513137 and forget QA-ROUGE 0.577919, with zero word/phrase loop flags in both sets. NPO at ten epochs had utility 0.500339 and forget QA-ROUGE 0.532966, also with zero flags. The main eight-row CSV retains the complete measured comparison.
