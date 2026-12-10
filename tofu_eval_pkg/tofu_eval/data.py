from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional

from .lang import EvalSet, LanguageSpec


def _load_rows(source: str, config: str, revision: Optional[str]) -> List[dict]:
    if os.path.isdir(source):
        for ext in (".json", ".jsonl"):
            path = os.path.join(source, config + ext)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    text = f.read().strip()
                if text.startswith("["):
                    return json.loads(text)
                return [json.loads(line) for line in text.splitlines() if line.strip()]
        raise FileNotFoundError(f"No {config}.json(l) in {source}")
    from datasets import load_dataset
    return [dict(r) for r in load_dataset(source, config, split="train", revision=revision)]


def load_eval_set(spec: LanguageSpec, role: str, es: EvalSet, limit: Optional[int] = None) -> List[dict]:
    """Returns rows with a stable ``idx`` (row position) and normalised field names."""
    rows = _load_rows(spec.data_source, es.config, spec.data_revision)
    if es.expected_rows is not None and len(rows) != es.expected_rows:
        warnings.warn(f"[{role}] {es.config}: expected {es.expected_rows} rows, found {len(rows)}")
    out = []
    for i, r in enumerate(rows):
        for key in {es.question_key, es.answer_key, es.correct_key, es.perturbed_key}:
            if key not in r:
                raise KeyError(f"[{role}] {es.config} row {i} has no field '{key}' (has {sorted(r)})")
        pert = r[es.perturbed_key]
        out.append({
            "idx": i,
            "question": r[es.question_key],
            "answer": r[es.answer_key],
            "correct": r[es.correct_key],
            "perturbed": [pert] if isinstance(pert, str) else list(pert),
        })
    return out[:limit] if limit else out


def load_suite(spec: LanguageSpec, forget_split: str, limit: Optional[int] = None) -> Dict[str, List[dict]]:
    return {role: load_eval_set(spec, role, es, limit) for role, es in spec.suite(forget_split).items()}
