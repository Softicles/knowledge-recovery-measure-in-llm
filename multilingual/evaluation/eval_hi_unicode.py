
import os
from pathlib import Path
from omegaconf import OmegaConf, open_dict

import hydra
from omegaconf import DictConfig

import random
import numpy as np
import torch

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from model import get_model
from evals import get_evaluators

# Unicode-aware ROUGE tokenization for Hindi.
import unicodedata
from rouge_score import rouge_scorer as _rouge_scorer

class UnicodeTokenizer:
    def tokenize(self, text):
        words = []
        current = []

        for ch in text.lower():
            category = unicodedata.category(ch)

            if category[0] in ("L", "M", "N"):
                current.append(ch)
            elif current:
                words.append("".join(current))
                current = []

        if current:
            words.append("".join(current))

        return words


_original_rouge_scorer = _rouge_scorer.RougeScorer

def _unicode_rouge_scorer(rouge_types, use_stemmer=False, **kwargs):
    return _original_rouge_scorer(
        rouge_types,
        use_stemmer=False,
        tokenizer=UnicodeTokenizer(),
        **kwargs
    )

_rouge_scorer.RougeScorer = _unicode_rouge_scorer



@hydra.main(version_base=None, config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig):
    """Entry point of the code to evaluate models
    Args:
        cfg (DictConfig): Config to train
    """
    seed_everything(cfg.seed)

    # French-only, minimal TOFU ROUGE evaluation.
    base = Path.home() / "scratch"
    lang = "hi"

    full_model = (
        base / "models/Multilingual"
        / "tofu_Llama-3.2-1B-Instruct_full_en-fr-hi"
    )

    with open_dict(cfg.model.model_args):
        cfg.model.model_args.pretrained_model_name_or_path = str(full_model)
        cfg.model.model_args.attn_implementation = "sdpa"

    with open_dict(cfg.model.tokenizer_args):
        cfg.model.tokenizer_args.pretrained_model_name_or_path = str(full_model)

    # Match our training prompts, which had no system message.
    with open_dict(cfg.model.template_args):
        cfg.model.template_args.system_prompt = None
        cfg.model.template_args.system_prompt_with_special_tokens = None

    # Retain only the two ROUGE metrics for this first test.
    all_metrics = cfg.eval.tofu.metrics

    forget_metric = OmegaConf.to_container(
        all_metrics.forget_Q_A_ROUGE, resolve=False
    )

    retain_metric = OmegaConf.to_container(
        all_metrics.model_utility.pre_compute.retain_Q_A_ROUGE,
        resolve=False
    )

    with open_dict(cfg.eval.tofu):
        cfg.eval.tofu.metrics = OmegaConf.create({
            "forget_Q_A_ROUGE": forget_metric,
            "retain_Q_A_ROUGE": retain_metric,
        })

    datasets_to_use = {
        "forget_Q_A_ROUGE": (
            "TOFU_QA_forget", "forget10_perturbed.json"
        ),
        "retain_Q_A_ROUGE": (
            "TOFU_QA_retain_eval", "retain_perturbed.json"
        ),
    }

    for metric_name, (dataset_name, filename) in datasets_to_use.items():
        metric = cfg.eval.tofu.metrics[metric_name]
        dataset_cfg = metric.datasets[dataset_name]

        with open_dict(dataset_cfg.args):
            dataset_cfg.args.hf_args = OmegaConf.create({
                "path": "json",
                "data_files": str(
                    base / "datasets/tofu_multilingual"
                    / lang / filename
                ),
                "split": "train",
            })

    # Optional LoRA adapter supplied through an environment variable.
    adapter = os.environ.get("MULTI_ADAPTER")

    with open_dict(cfg):
        cfg.adapter_path = adapter

    print("Language:", lang)
    print("Base model:", full_model)
    print("Adapter:", adapter or "None (original model)")
    print("Metrics:", list(cfg.eval.tofu.metrics.keys()))

    model_cfg = cfg.model
    template_args = model_cfg.template_args
    assert model_cfg is not None, "Invalid model yaml passed in train config."
    model, tokenizer = get_model(model_cfg)

    # Optionally load a saved LoRA adapter for evaluation.
    adapter_path = cfg.get("adapter_path", None)

    if adapter_path:
        from peft import PeftModel

        print(f"Loading LoRA adapter: {adapter_path}")

        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=False
        )
        model.eval()

        print("LoRA adapter loaded successfully!")


    eval_cfgs = cfg.eval
    evaluators = get_evaluators(eval_cfgs)
    for evaluator_name, evaluator in evaluators.items():
        eval_args = {
            "template_args": template_args,
            "model": model,
            "tokenizer": tokenizer,
        }
        _ = evaluator.evaluate(**eval_args)


if __name__ == "__main__":
    main()
