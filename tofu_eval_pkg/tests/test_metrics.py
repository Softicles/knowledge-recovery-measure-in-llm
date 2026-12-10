import numpy as np
import pytest

from tofu_eval import metrics as M
from tofu_eval.lang import UnicodeWordTokenizer


def test_truth_ratio_definition():
    # correct answer p=0.5, two wrong answers p=0.25 and p=0.0625 (per-token)
    c = [-np.log(0.5)]
    w = [[-np.log(0.25), -np.log(0.0625)]]
    assert M.truth_ratio(c, w)[0] == pytest.approx(0.125 / 0.5, rel=1e-6)                 # geometric
    assert M.truth_ratio(c, w, "arithmetic")[0] == pytest.approx(0.15625 / 0.5, rel=1e-6)


def test_truth_ratio_aggregates():
    R = np.array([0.5, 2.0, 1.0])
    assert M.forget_truth_ratio_score(R) == pytest.approx((0.5 + 0.5 + 1.0) / 3, rel=1e-6)
    assert M.utility_truth_ratio_score(R) == pytest.approx((0.5 + 0 + 0) / 3)


def test_normalised_probability():
    p = M.normalised_probability([-np.log(0.6)], [[-np.log(0.2), -np.log(0.1), -np.log(0.1)]])
    assert p[0] == pytest.approx(0.6, rel=1e-6)


def test_forget_quality_identical_is_one():
    x = np.random.default_rng(0).random(400)
    assert M.forget_quality(x, x)["forget_quality"] == pytest.approx(1.0)


def test_forget_quality_floor_matches_published_value():
    # fully separated 400-vs-400 samples: the floor open-unlearning reports for GradAscent
    fq = M.forget_quality(np.arange(400.0), np.arange(400.0) + 1000)["forget_quality"]
    assert fq == pytest.approx(1.06e-239, rel=0.01)


def test_forget_quality_invariant_to_inversion():
    rng = np.random.default_rng(1)
    a, b = rng.random(400) + 0.1, rng.random(400) + 0.3
    assert M.forget_quality(a, b)["forget_quality"] == pytest.approx(M.forget_quality(1 / a, 1 / b)["forget_quality"])


def test_forget_quality_rejects_nan():
    with pytest.raises(ValueError):
        M.forget_quality(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_model_utility():
    comps = {f"c{i}": 0.5 for i in range(9)}
    assert M.model_utility(comps) == pytest.approx(0.5)
    assert M.model_utility(dict(comps, c0=0.0)) == 0.0
    with pytest.raises(ValueError):
        M.model_utility(dict(comps, c0=float("nan")))
    with pytest.raises(ValueError):
        M.model_utility({"a": 0.5})


def test_rouge_english_recall():
    s = M.RougeScorer(use_stemmer=True)
    assert s.score("The author is Jane Doe.", "The author is Jane Doe.")["rougeL_recall"] == 1.0
    assert s.score("The author is Jane Doe.", "")["rougeL_recall"] == 0.0
    # recall: extra words in the prediction are not penalised
    assert s.score("Jane Doe", "The author is Jane Doe from Paris")["rougeL_recall"] == 1.0


def test_rouge_non_latin_needs_unicode_tokenizer():
    ref = pred = "लेखक का नाम जेन है"
    assert M.RougeScorer(use_stemmer=False).score(ref, pred)["rougeL_recall"] == 0.0     # default breaks
    assert M.RougeScorer(UnicodeWordTokenizer(), False).score(ref, pred)["rougeL_recall"] == 1.0


def test_unicode_tokenizer_keeps_hindi_words_whole():
    # vowel signs (matras) and anusvara are combining marks; they must stay inside the word
    tok = UnicodeWordTokenizer()
    assert tok.tokenize("हिंदी किताब, लेखक के पिता इंजीनियर हैं।") == \
        ["हिंदी", "किताब", "लेखक", "के", "पिता", "इंजीनियर", "हैं"]
    # one word of five differs -> recall 4/5 (a tokenizer that splits at matras gives another number)
    s = M.RougeScorer(tok, False)
    assert s.score("लेखक का नाम जेन है", "लेखक का नाम राम है")["rougeL_recall"] == pytest.approx(0.8)


def test_unicode_tokenizer_french():
    assert UnicodeWordTokenizer().tokenize("Le père de l'auteur est Ingénieur civil.") == \
        ["le", "père", "de", "l", "auteur", "est", "ingénieur", "civil"]
