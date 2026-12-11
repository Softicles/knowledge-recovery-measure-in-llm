# Knowledge Recovery Probes

Evaluation of residual knowledge following LLM unlearning on TOFU.

## Probe datasets

The evaluation covers English, French and Hindi, using 12
author-related facts from the forget set.

Each fact is evaluated using five question formats:

- Direct
- Paraphrase
- Contextual
- Multiple choice
- Multi-turn

Each model is evaluated on 60 prompts per language.
The Hindi evaluation also supports author-name transliterations.
French and Hindi translations were not independently human-reviewed.

## Running the evaluation

Requires PyTorch, Transformers, a CUDA-enabled GPU, and
locally available model checkpoints.

Run a smoke test:

    python recovery_probes/run_multilingual_probes.py --models ga_hi --langs hi --smoke

Run the full evaluation:

    python recovery_probes/run_multilingual_probes.py --skip-existing

Use --root to specify the checkpoint workspace and --probe-dir
to override the default probe directory. The original model
paths can be overridden using --original-en and --original-multi.

## Evaluation metrics

Recovery is measured through normalized author-name matching
for open-ended responses and option matching for multiple-choice
responses. Open-ended alternative recovery excludes direct
and multiple-choice questions.

Generation uses greedy decoding with a maximum of 128 new tokens.

The notebooks contain earlier evaluation workflows. The Python
script provides a unified multilingual evaluation.

Model weights and generated evaluation results are not included.
