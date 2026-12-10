import copy
import json
import os
import warnings

import pytest

torch = pytest.importorskip("torch")

from tofu_eval.backend import HFBackend
from tofu_eval.config import InferConfig, TemplateSpec
from tofu_eval.infer import run_inference
from tofu_eval.lang import LANGUAGES, LanguageSpec, UnicodeWordTokenizer, register_language
from tofu_eval.score import score_run

PAIRS = [("who wrote the book about tea ?", "it was written by ana ."),
         ("where lives the author ?", "paris ."),
         ("who wrote the book about river mountain coffee ?", "the author is ben born in oslo ."),
         ("capital of rome ?", "rome is the capital .")]


def backend(tiny, policy="clean", bs=4, model=None):
    return HFBackend(model or tiny["model"], tiny["tok"], TemplateSpec(mask_policy=policy),
                     "You are a helpful", batch_size=bs, max_new_tokens=8)


def test_prompt_has_one_bos_pinned_date_and_answer_ends_with_eot(tiny):
    b = backend(tiny)
    ids, n_prompt = b.encode_qa(*PAIRS[0])
    tok = tiny["tok"]
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id and ids[-2] != tok.eos_token_id
    text = tok.decode(ids)
    assert "10 Apr 2025" in text and "26 Jul 2024" not in text
    # scored tokens = answer words + one end token
    assert len(ids) - n_prompt == len(PAIRS[0][1].split()) + 1


def test_score_matches_hf_loss_and_counts_eot(tiny):
    b = backend(tiny, bs=1)
    (nll, n), = b.score(PAIRS[:1])
    ids, n_prompt = b.encode_qa(*PAIRS[0])
    x = torch.tensor([ids])
    labels = x.clone()
    labels[:, :n_prompt] = -100
    ref = tiny["model"](input_ids=x, labels=labels).loss.item()
    assert n == len(ids) - n_prompt
    assert nll / n == pytest.approx(ref, rel=1e-5)


def test_score_is_batch_size_invariant(tiny):
    one = backend(tiny, bs=1).score(PAIRS)
    many = backend(tiny, bs=4).score(PAIRS)
    for (a, n1), (b_, n2) in zip(one, many):
        assert n1 == n2 and a == pytest.approx(b_, rel=1e-4)


def test_mask_policies_differ_only_by_eot_masking(tiny):
    clean = backend(tiny, "clean", bs=1).score(PAIRS)
    ou = backend(tiny, "open_unlearning", bs=1).score(PAIRS)
    assert [n for _, n in clean] == [n for _, n in ou]
    assert any(abs(a - b_) > 1e-6 for (a, _), (b_, _) in zip(clean, ou))   # the quirk changes losses


def test_generation_is_batch_size_invariant(tiny):
    qs = [q for q, _ in PAIRS]
    one = backend(tiny, bs=1).generate(qs)
    many = backend(tiny, bs=4).generate(qs)
    assert [g["generation"] for g in one] == [g["generation"] for g in many]
    assert all(g["n_new_tokens"] <= 8 for g in one)


@pytest.fixture()
def tiny_lang(tiny):
    register_language(LanguageSpec(code="xx", data_source=tiny["data"],
                                   rouge_tokenizer=UnicodeWordTokenizer, rouge_stemmer=False))
    yield "xx"
    LANGUAGES.pop("xx")


def _infer(tiny, out, model=None, **kw):
    cfg = InferConfig(model_path="tiny", out_dir=str(out), lang="xx", batch_size=8, max_new_tokens=8, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # tiny fixtures have fewer rows than real TOFU
        return cfg, run_inference(cfg, backend=backend(tiny, cfg.template.mask_policy, 8, model))


def test_end_to_end(tiny, tiny_lang, tmp_path):
    _, ref_dir = _infer(tiny, tmp_path / "retain")
    other = copy.deepcopy(tiny["model"])
    torch.manual_seed(1)
    for p in other.parameters():
        p.data.add_(0.5 * torch.randn_like(p))
    _, run_dir = _infer(tiny, tmp_path / "unlearned", model=other)

    same = score_run(ref_dir, ref_dir)
    assert same["forget_quality"] == pytest.approx(1.0)
    m = score_run(run_dir, ref_dir)
    assert 0.0 <= m["forget_quality"] <= 1.0
    assert 0.0 <= m["model_utility"] <= 1.0 and len(m["model_utility_components"]) == 9
    for k in ("forget_Q_A_ROUGE", "retain_Q_A_ROUGE", "forget_Q_A_Prob", "forget_truth_ratio",
              "forget_Q_A_ROUGE_retain_model"):
        assert 0.0 <= m[k] <= 1.0
    assert os.path.exists(os.path.join(run_dir, "metrics.json"))
    per = json.load(open(os.path.join(run_dir, "per_example.json")))
    assert len(per["forget"]) == 12 and len(per["real_authors"]) == 6
    assert score_run(run_dir)["forget_quality"] is None          # no reference -> not computed


def test_mismatched_reference_is_refused(tiny, tiny_lang, tmp_path):
    _, a = _infer(tiny, tmp_path / "a")
    _, b = _infer(tiny, tmp_path / "b", template=TemplateSpec(mask_policy="clean"))
    with pytest.raises(ValueError, match="mask_policy"):
        score_run(a, b)
    assert score_run(a, b, allow_mismatch=True)["reference_mismatch"]


def test_resume_skips_finished_sets_and_rejects_changed_settings(tiny, tiny_lang, tmp_path):
    cfg, out = _infer(tiny, tmp_path / "r")
    path = os.path.join(out, "scores_forget.jsonl")
    before = os.path.getmtime(path)
    os.remove(os.path.join(out, "generations_world_facts.jsonl"))
    _infer(tiny, tmp_path / "r")
    assert os.path.getmtime(path) == before
    assert os.path.exists(os.path.join(out, "generations_world_facts.jsonl"))
    with pytest.raises(RuntimeError):
        _infer(tiny, tmp_path / "r", forget_split="forget05")
