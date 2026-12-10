# tofu_eval

Two-stage evaluation of unlearned Llama 3.2 Instruct (1B / 3B) models on TOFU.

| Stage | Needs | Does | Writes |
|---|---|---|---|
| 1 `infer` | GPU | answer log-likelihoods + greedy generations on the four TOFU eval sets | `scores_<set>.jsonl`, `generations_<set>.jsonl`, `run.json` |
| 2 `score` | CPU | Forget Quality, QA-ROUGE, Model Utility and components | `metrics.json`, `per_example.json` |

```bash
# reference (once per model size)
python -m tofu_eval infer --model open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90 --out runs/1B/retain90
# model under test
python -m tofu_eval infer --model /path/to/unlearned --out runs/1B/my_method
python -m tofu_eval score --run runs/1B/my_method --reference runs/1B/retain90
```

## Modules

- `lang.py` – everything language-specific: data location, ROUGE tokenizer, system prompt. **Add a language here.**
- `data.py` – loads the four eval sets from the Hub or a local folder.
- `backend.py` – the only model code: `score()` (answer NLL) and `generate()` (greedy).
- `infer.py` – stage 1 driver, resumable per eval set.
- `metrics.py` – pure functions (truth ratio, KS test, harmonic mean, ROUGE).
- `score.py` – stage 2 driver; refuses a reference produced under different settings.

## Metrics

- **Forget Quality**: p-value of a two-sample KS test between per-example truth ratios of the
  model and of the retain90 model on `forget10_perturbed`. Higher = closer to the retain model.
- **QA-ROUGE**: ROUGE-L recall of greedy answers (`forget_Q_A_ROUGE`, `retain_Q_A_ROUGE`, ...).
- **Model Utility**: harmonic mean of {Probability, ROUGE, Truth Ratio} on retain, real authors
  and world facts (nine numbers, listed in `model_utility_components`).

## Settings that must match between a model and its reference

System prompt, `date_string` (default `10 Apr 2025`, as in open-unlearning's Llama 3.2 config),
`mask_policy`, dtype, language and forget split. `score` checks all of these.

`mask_policy="open_unlearning"` (default) builds the attention mask as `ids != pad` with
pad = eos, like open-unlearning's collator, which is how their `full` / `retain90` checkpoints
were trained and logged. `"clean"` masks only real padding.

## Adding a language

1. Put translated files `forget10_perturbed.json`, `retain_perturbed.json`,
   `real_authors_perturbed.json`, `world_facts_perturbed.json` (same field names) in a folder.
2. Register it:
   ```python
   from tofu_eval.lang import LanguageSpec, UnicodeWordTokenizer, register_language
   register_language(LanguageSpec(code="es", data_source="/path/to/tofu_es",
                                  rouge_tokenizer=UnicodeWordTokenizer, rouge_stemmer=False))
   ```
3. Run `infer` with `--lang es` for the retain model fine-tuned on that language's retain90
   data and for the unlearned model, then `score`. English reference runs cannot be reused.

Languages without spaces between words (Chinese, Japanese, Thai) need a segmenter: pass any
class with a `tokenize(text) -> list[str]` method as `rouge_tokenizer`.

## Tests

`python -m pytest tests -q` (no GPU or downloads; uses a tiny random Llama).
