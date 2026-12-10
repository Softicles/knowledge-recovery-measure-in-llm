"""Stage 1: run the model once, save raw per-example records. Resumable per eval set."""
from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict
from typing import Optional

from . import SCHEMA_VERSION, __version__
from .config import InferConfig
from .data import load_suite
from .lang import LANGUAGES


def _write_jsonl(path: str, rows) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)        # a file only exists if it is complete


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_inference(cfg: InferConfig, backend=None) -> str:
    """Writes scores_<role>.jsonl, generations_<role>.jsonl and run.json into cfg.out_dir.

    Safe to re-run after a disconnect: finished eval sets are skipped. Pass a ready
    ``backend`` to reuse a loaded model (or for tests)."""
    spec = LANGUAGES[cfg.lang]
    os.makedirs(cfg.out_dir, exist_ok=True)
    run_path = os.path.join(cfg.out_dir, "run.json")
    if os.path.exists(run_path):
        with open(run_path) as f:
            prev = json.load(f)
        if prev["config_hash"] != cfg.config_hash():
            raise RuntimeError(f"{cfg.out_dir} holds a run with different settings "
                               f"({prev['config_hash']} vs {cfg.config_hash()}). Use a new out_dir.")

    suite = load_suite(spec, cfg.forget_split, cfg.limit)

    if backend is None:
        from .backend import HFBackend, load_model_and_tokenizer
        model, tok = load_model_and_tokenizer(cfg.model_path, cfg.tokenizer_path, cfg.adapter_path, cfg.dtype)
        backend = HFBackend(model, tok, cfg.template, cfg.template.system_prompt or spec.system_prompt,
                            cfg.batch_size, cfg.max_new_tokens)

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    t0 = time.time()
    for role, rows in suite.items():
        s_path = os.path.join(cfg.out_dir, f"scores_{role}.jsonl")
        g_path = os.path.join(cfg.out_dir, f"generations_{role}.jsonl")

        if not os.path.exists(s_path):
            reqs, meta = [], []
            for r in rows:
                variants = [("original", 0, r["answer"]), ("correct", 0, r["correct"])]
                variants += [("perturbed", j, p) for j, p in enumerate(r["perturbed"])]
                for name, j, ans in variants:
                    reqs.append((r["question"], ans))
                    meta.append({"role": role, "idx": r["idx"], "variant": name, "variant_idx": j})
            bar = tqdm(total=len(reqs), desc=f"score {role}") if tqdm else None
            res = backend.score(reqs, progress=bar.update if bar else None)
            if bar:
                bar.close()
            _write_jsonl(s_path, [dict(m, nll_sum=n, n_tokens=c) for m, (n, c) in zip(meta, res)])

        if not os.path.exists(g_path):
            bar = tqdm(total=len(rows), desc=f"generate {role}") if tqdm else None
            gens = backend.generate([r["question"] for r in rows], progress=bar.update if bar else None)
            if bar:
                bar.close()
            _write_jsonl(g_path, [dict(role=role, idx=r["idx"], question=r["question"],
                                       reference=r["answer"], **g) for r, g in zip(rows, gens)])

    import torch
    import transformers
    model = getattr(backend, "model", None)
    fingerprint = {
        "schema_version": SCHEMA_VERSION, "tofu_eval_version": __version__,
        "config_hash": cfg.config_hash(), "config": asdict(cfg),
        "lang": cfg.lang, "forget_split": cfg.forget_split,
        "data_source": spec.data_source, "data_revision": spec.data_revision,
        "rows": {role: len(rows) for role, rows in suite.items()},
        "system_prompt": backend.system_prompt, "date_string": cfg.template.date_string,
        "mask_policy": cfg.template.mask_policy, "template_sha1": backend.template_sha1(),
        "pad_token_id": backend.pad_id, "eos_token_id": backend.eos_id, "stop_ids": backend.stop_ids,
        "dtype": str(next(model.parameters()).dtype) if model is not None else None,
        "n_params": sum(p.numel() for p in model.parameters()) if model is not None else None,
        "max_new_tokens": cfg.max_new_tokens,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "seconds": round(time.time() - t0, 1),
    }
    with open(run_path, "w") as f:
        json.dump(fingerprint, f, indent=2)
    return cfg.out_dir
