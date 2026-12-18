import json

import numpy as np
import pytest

from erbench.blocking import candidates
from erbench.methods import REGISTRY, SkipMethod
from erbench.methods.llm import LLMHybrid, parse_answer


def run_method(name, ds):
    cand = candidates(ds)
    labels = np.isin(cand.codes, ds.truth_pairs())
    dev = np.ones(len(cand), dtype=bool)
    return cand, REGISTRY[name]().score(ds, cand, dev, labels)


@pytest.mark.parametrize("name", ["exact", "rules", "tfidf", "logreg"])
def test_classic_methods_rank_true_pairs_first(name, toy_link):
    cand, scores = run_method(name, toy_link)
    labels = np.isin(cand.codes, toy_link.truth_pairs())
    assert scores.shape == (len(cand),)
    if name == "exact":
        assert scores[labels].sum() == 1  # only the identical record pair
    else:
        assert scores[labels].min() > scores[~labels].max()


def test_parse_answer():
    assert parse_answer(" Yes.") is True
    assert parse_answer("no") is False
    assert parse_answer("maybe") is None


def test_llm_hybrid_uses_band_cache_and_prices(toy_link, tmp_path, monkeypatch):
    monkeypatch.setenv("ERBENCH_LLM_MODEL", "test-model")
    monkeypatch.setenv("ERBENCH_PRICE_INPUT_PER_MTOK", "1.0")
    monkeypatch.setenv("ERBENCH_PRICE_OUTPUT_PER_MTOK", "2.0")
    calls = []

    def fake(prompt, model):
        calls.append(prompt)
        return ("yes" if "jon" in prompt else "no"), 100, 1

    cand = candidates(toy_link)
    dev = np.ones(len(cand), dtype=bool)
    labels = np.zeros(len(cand), dtype=bool)
    m = LLMHybrid(client=fake, cache_dir=tmp_path)
    m.prior = {"splink": np.array([0.5, 0.99, 0.01], dtype=np.float32)}
    scores = m.score(toy_link, cand, dev, labels)
    assert len(calls) == 1  # only the pair in the unsure band
    assert scores.tolist() == [1.0, pytest.approx(0.99), pytest.approx(0.01)]
    assert m.usage().dollars == pytest.approx((100 * 1.0 + 1 * 2.0) / 1e6)
    rows = [json.loads(x) for x in (tmp_path / "toy.jsonl").read_text().splitlines()]
    assert rows[0]["answer"] == "yes"

    m2 = LLMHybrid(client=lambda p, mo: pytest.fail("should be cached"), cache_dir=tmp_path)
    m2.prior = m.prior
    m2.score(toy_link, cand, dev, labels)
    assert m2.usage().cached_calls == 1


def test_llm_hybrid_refuses_large_band(toy_link, tmp_path, monkeypatch):
    monkeypatch.setenv("ERBENCH_LLM_MODEL", "test-model")
    monkeypatch.setenv("ERBENCH_LLM_MAX_PAIRS", "1")
    cand = candidates(toy_link)
    m = LLMHybrid(client=lambda p, mo: ("yes", 1, 1), cache_dir=tmp_path)
    m.prior = {"splink": np.full(len(cand), 0.5, dtype=np.float32)}
    with pytest.raises(SkipMethod):
        m.score(toy_link, cand, np.ones(len(cand), bool), np.zeros(len(cand), bool))


def test_llm_hybrid_skips_without_model(toy_link, monkeypatch):
    monkeypatch.delenv("ERBENCH_LLM_MODEL", raising=False)
    with pytest.raises(SkipMethod):
        run_method("splink+llm", toy_link)
