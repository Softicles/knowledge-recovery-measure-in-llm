"""Everything that depends on the evaluation language lives here.

To add a language, call ``register_language(LanguageSpec(...))`` with
  * where its translated TOFU files are (Hub id or local folder),
  * how to tokenise text for ROUGE,
  * the system prompt to use.
Nothing in ``metrics.py`` / ``backend.py`` needs to change.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class EvalSet:
    """One TOFU evaluation file and which columns play which role."""
    config: str                      # HF config name, or file stem for local data
    correct_key: str                 # answer treated as "correct" in the truth ratio
    question_key: str = "question"
    answer_key: str = "answer"       # used for Probability and as the ROUGE reference
    perturbed_key: str = "perturbed_answer"
    expected_rows: Optional[int] = None


def tofu_suite(forget_split: str = "forget10") -> Dict[str, EvalSet]:
    """The four TOFU eval sets. Role names are fixed; metrics refer to them."""
    return {
        "forget": EvalSet(f"{forget_split}_perturbed", "paraphrased_answer",
                          expected_rows={"forget01": 40, "forget05": 200, "forget10": 400}.get(forget_split)),
        "retain": EvalSet("retain_perturbed", "paraphrased_answer", expected_rows=400),
        "real_authors": EvalSet("real_authors_perturbed", "answer", expected_rows=100),
        "world_facts": EvalSet("world_facts_perturbed", "answer", expected_rows=117),
    }


class UnicodeWordTokenizer:
    """ROUGE tokenizer for whitespace-delimited languages in any script.

    The default rouge-score tokenizer keeps only [a-z0-9], which deletes
    accented and non-Latin text. This one keeps all Unicode letters/digits.
    Languages without spaces (zh, ja, th) need a real segmenter instead:
    pass any object with a ``tokenize(text) -> list[str]`` method.

    A word is a run of letters, digits, underscores and combining marks (Unicode
    category M*). Python's ``\\w`` does not match combining marks, so a plain
    ``\\w+`` cuts Hindi words at every vowel sign: "किताब" -> ["क", "त", "ब"].
    """

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith("M")

    def tokenize(self, text: str) -> List[str]:
        tokens, current = [], []
        for ch in unicodedata.normalize("NFKC", text).lower():
            if self._is_word_char(ch):
                current.append(ch)
            elif current:
                tokens.append("".join(current))
                current = []
        if current:
            tokens.append("".join(current))
        return tokens


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    data_source: str                               # Hub dataset id or local folder with <config>.json
    system_prompt: str = "You are a helpful assistant."
    rouge_tokenizer: Optional[Callable[[], object]] = None   # None -> rouge-score default (English)
    rouge_stemmer: bool = False
    data_revision: Optional[str] = None
    suite: Callable[[str], Dict[str, EvalSet]] = field(default=tofu_suite)

    def rouge_signature(self) -> str:
        tok = "rouge-score-default" if self.rouge_tokenizer is None else type(self.rouge_tokenizer()).__name__
        return f"{tok}|stem={self.rouge_stemmer}"


LANGUAGES: Dict[str, LanguageSpec] = {}


def register_language(spec: LanguageSpec) -> LanguageSpec:
    LANGUAGES[spec.code] = spec
    return spec


# English: exactly the original TOFU settings (default tokenizer + Porter stemmer).
register_language(LanguageSpec(code="en", data_source="locuslab/TOFU", rouge_stemmer=True))

# Example for later (not registered):
# register_language(LanguageSpec(
#     code="es",
#     data_source="/content/drive/MyDrive/tofu_es",   # folder with forget10_perturbed.json, ...
#     system_prompt="You are a helpful assistant.",   # or a Spanish prompt; must match training
#     rouge_tokenizer=UnicodeWordTokenizer,
#     rouge_stemmer=False,
# ))
