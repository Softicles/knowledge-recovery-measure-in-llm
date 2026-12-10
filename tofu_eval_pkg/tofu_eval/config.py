from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class TemplateSpec:
    """Prompt choices that silently change every number. Defaults follow
    open-unlearning's Llama-3.2 config, which its checkpoints were trained with."""
    system_prompt: Optional[str] = None        # None -> take from the LanguageSpec
    date_string: Optional[str] = "10 Apr 2025"  # pins the "Today Date" line of the Llama 3.2 template
    # "open_unlearning": attention_mask = (ids != pad) with pad = eos, as in their collator
    #                    (this also masks real <|eot_id|> tokens; their models were trained that way)
    # "clean":           mask only true padding
    mask_policy: str = "open_unlearning"


@dataclass
class InferConfig:
    model_path: str                       # HF id or local folder of the model to evaluate
    out_dir: str
    lang: str = "en"
    forget_split: str = "forget10"
    tokenizer_path: Optional[str] = None  # defaults to model_path
    adapter_path: Optional[str] = None    # optional PEFT/LoRA adapter applied on model_path
    dtype: str = "auto"                   # auto | bfloat16 | float16 | float32
    batch_size: int = 16
    max_new_tokens: int = 200
    limit: Optional[int] = None           # first N rows per set, for smoke tests only
    label: Optional[str] = None           # free-text name stored in run.json
    template: TemplateSpec = field(default_factory=TemplateSpec)

    def fingerprint_dict(self) -> dict:
        d = asdict(self)
        for k in ("out_dir", "batch_size", "label"):
            d.pop(k)
        return d

    def config_hash(self) -> str:
        return hashlib.sha1(json.dumps(self.fingerprint_dict(), sort_keys=True).encode()).hexdigest()[:12]
