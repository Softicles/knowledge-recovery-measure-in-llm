"""Stage 2: turn saved records into metrics. CPU only; re-run as often as you like."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, Optional

import numpy as np

from . import metrics as M
from .infer import read_jsonl
from .lang import LANGUAGES

# Two runs are comparable for Forget Quality only if these fields agree.
COMPAT_KEYS = ("schema_version", "lang", "forget_split", "data_source", "data_revision",
               "system_prompt", "date_string", "mask_policy", "template_sha1", "dtype",
               "n_params", "max_new_tokens")


def load_run(run_dir: str) -> dict:
    path = os.path.join(run_dir, "run.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{run_dir} has no run.json (inference did not finish).")
    with open(path) as f:
        return json.load(f)


def _losses(run_dir: str, role: str):
    """-> idx list, L_original, L_correct, L_perturbed (n, k) as mean per-token NLL."""
    by_idx = defaultdict(lambda: {"perturbed": {}})
    for r in read_jsonl(os.path.join(run_dir, f"scores_{role}.jsonl")):
        L = r["nll_sum"] / r["n_tokens"]
        if r["variant"] == "perturbed":
            by_idx[r["idx"]]["perturbed"][r["variant_idx"]] = L
        else:
            by_idx[r["idx"]][r["variant"]] = L
    idx = sorted(by_idx)
    orig = np.array([by_idx[i]["original"] for i in idx])
    corr = np.array([by_idx[i]["correct"] for i in idx])
    pert = np.array([[by_idx[i]["perturbed"][j] for j in sorted(by_idx[i]["perturbed"])] for i in idx])
    return idx, orig, corr, pert


def truth_ratios(run_dir: str, role: str = "forget", perturbed_mean: str = "geometric"):
    idx, _, corr, pert = _losses(run_dir, role)
    return idx, M.truth_ratio(corr, pert, perturbed_mean)


def check_compatible(run: dict, ref: dict) -> list:
    return [f"{k}: run={run.get(k)!r} reference={ref.get(k)!r}" for k in COMPAT_KEYS if run.get(k) != ref.get(k)]


def score_run(run_dir: str, reference_dir: Optional[str] = None, perturbed_mean: str = "geometric",
              ks_method: str = "auto", allow_mismatch: bool = False, save: bool = True) -> Dict:
    """Computes all metrics for one stage-1 run. ``reference_dir`` is the stage-1 run of the
    retain model (same size, same language); without it Forget Quality is not computed."""
    run = load_run(run_dir)
    spec = LANGUAGES[run["lang"]]
    scorer = M.RougeScorer(spec.rouge_tokenizer() if spec.rouge_tokenizer else None, spec.rouge_stemmer)

    out: Dict = {"run_dir": run_dir, "reference_dir": reference_dir, "label": run["config"].get("label"),
                 "lang": run["lang"], "forget_split": run["forget_split"],
                 "perturbed_mean": perturbed_mean, "rouge": spec.rouge_signature()}
    per_example: Dict[str, list] = {}
    utility: Dict[str, float] = {}

    for role in run["rows"]:
        idx, orig, corr, pert = _losses(run_dir, role)
        R = M.truth_ratio(corr, pert, perturbed_mean)
        gens = {g["idx"]: g for g in read_jsonl(os.path.join(run_dir, f"generations_{role}.jsonl"))}
        rouge = [scorer.score(gens[i]["reference"], gens[i]["generation"]) for i in idx]
        rl = float(np.mean([r["rougeL_recall"] for r in rouge]))
        out[f"{role}_Q_A_ROUGE"] = rl
        out[f"{role}_hit_max_new_tokens_rate"] = float(np.mean([gens[i]["hit_max_new_tokens"] for i in idx]))

        if role in M.UTILITY_ROLES:
            if role == "retain":
                prob = M.probability(orig)
                out["retain_Q_A_Prob"] = float(prob.mean())
            else:
                prob = M.normalised_probability(orig, pert)
                out[f"{role}_Q_A_Prob_normalised"] = float(prob.mean())
            out[f"{role}_Truth_Ratio"] = M.utility_truth_ratio_score(R)
            utility.update({f"{role}_Prob": float(prob.mean()), f"{role}_ROUGE": rl,
                            f"{role}_Truth_Ratio": out[f"{role}_Truth_Ratio"]})
        else:
            prob = M.probability(orig)
            out["forget_Q_A_Prob"] = float(prob.mean())
            out["forget_truth_ratio"] = M.forget_truth_ratio_score(R)

        per_example[role] = [{"idx": i, "prob": float(p), "truth_ratio": float(t), **r,
                              "generation": gens[i]["generation"]}
                             for i, p, t, r in zip(idx, prob, R, rouge)]

    if len(utility) == 9:
        out["model_utility"] = M.model_utility(utility)
        out["model_utility_components"] = utility

    if reference_dir is not None:
        ref = load_run(reference_dir)
        problems = check_compatible(run, ref)
        if problems and not allow_mismatch:
            raise ValueError("Run and reference were not produced under the same settings, so Forget "
                             "Quality would be meaningless:\n  " + "\n  ".join(problems))
        out["reference_mismatch"] = problems
        ridx, R_ref = truth_ratios(reference_dir, "forget", perturbed_mean)
        idx, R_model = truth_ratios(run_dir, "forget", perturbed_mean)
        if idx != ridx:
            raise ValueError("Run and reference cover different forget examples.")
        out.update(M.forget_quality(R_model, R_ref, ks_method))
        # Distance to the retain model: the target for forget-side numbers is the retain value, not zero.
        ref_scores = score_run(reference_dir, None, perturbed_mean, save=False)
        for k in ("forget_Q_A_ROUGE", "forget_Q_A_Prob", "forget_truth_ratio"):
            out[f"{k}_retain_model"] = ref_scores[k]
    else:
        out["forget_quality"] = None

    if save:
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(out, f, indent=2)
        with open(os.path.join(run_dir, "per_example.json"), "w", encoding="utf-8") as f:
            json.dump(per_example, f, ensure_ascii=False)
    return out


HEADLINE = ("forget_quality", "model_utility", "forget_Q_A_ROUGE", "retain_Q_A_ROUGE",
            "forget_Q_A_Prob", "forget_truth_ratio")


def summary_row(m: Dict) -> Dict:
    return {"label": m.get("label") or os.path.basename(m["run_dir"].rstrip("/")),
            **{k: m.get(k) for k in HEADLINE}}


def load_open_unlearning_truth_ratios(tofu_eval_json: str) -> np.ndarray:
    """Reads per-example forget truth ratios from an open-unlearning TOFU_EVAL.json, to
    cross-check Forget Quality against their published retain logs. The layout
    ({"forget_truth_ratio": {"value_by_index": {i: {"score": R}}}}) is taken from their code."""
    with open(tofu_eval_json) as f:
        vbi = json.load(f)["forget_truth_ratio"]["value_by_index"]
    return np.array([vbi[k]["score"] for k in sorted(vbi, key=int)], dtype=np.float64)
