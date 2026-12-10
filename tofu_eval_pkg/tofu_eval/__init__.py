"""Two-stage TOFU unlearning evaluation.

Stage 1 (GPU):  tofu_eval.infer.run_inference  -> per-example losses + generations
Stage 2 (CPU):  tofu_eval.score.score_run      -> Forget Quality, QA-ROUGE, Model Utility
"""
from .config import InferConfig, TemplateSpec  # noqa: F401
from .lang import LANGUAGES, LanguageSpec, register_language  # noqa: F401

__version__ = "0.1.0"
SCHEMA_VERSION = 1
