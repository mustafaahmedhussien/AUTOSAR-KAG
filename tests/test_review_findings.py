"""One section for each issue found in the code review of 31 December 2026, so none of them can come back.

1. A quote could be printed that is not an exact copy of the spec.
2. Graph results could exceed the requested limit k.
3. The README claimed more independence for the benchmark than it has.
4. Benchmark scores could change with package or model updates, without anyone noticing.
"""
import json
import re
import sys
import types
from pathlib import Path

import pytest

import ask
import evaluate
import hybridsearch
import llm
import repro
from solve import Result

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BENCHMARK = json.loads((ROOT / "results" / "benchmark.json").read_text(encoding="utf-8"))
BUSOFF = "Why does CanIf_Transmit fail after a bus-off?"
IMPACT = "Which requirements are affected if CanIf_Transmit changes?"


def llm_says(monkeypatch, *claims, supported=True):
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"supported": supported, "claims": list(claims)})


# ---------- 1. quotes are exact copies ----------
@pytest.mark.parametrize("claims, supported", [
    ([], False),                                                                                   # the LLM gives up
    ([{"text": "x", "citation": 3, "quote": "CanIf_Transmit() shall not accept a request"}], True),  # skips two steps
    ([{"text": "x", "citation": 3, "quote": "canif_transmit shall NOT accept; a request"}], True),   # other punctuation
    ([{"text": "x", "citation": 1, "quote": "a sentence the model invented"}], True),
])
def test_every_printed_quote_is_an_exact_copy(solver, monkeypatch, claims, supported):
    llm_says(monkeypatch, *claims, supported=supported)
    good, _ = ask.answer(solver, solver.solve(BUSOFF))
    assert [c["source"] for c in good] == ["SWS_DEMO_00001", "SWS_DEMO_00002", "SWS_DEMO_00003"]
    for c in good:
        assert c["quote"] in solver.kg.chunks[c["source"]]["text"]


def test_a_missing_step_from_a_long_requirement_is_not_cut_with_dots(monkeypatch):
    """The original bug: texts over 300 characters were printed as text[:300] + ' ...'."""
    text = "Filler words come first " * 40 + "CANIF_TX_OFFLINE 0x01 Transmit path of the channel is disabled " + "and more words follow " * 40
    triple = {"s": "CANIF_TX_OFFLINE", "rel": "disables", "o": "transmit path", "condition": "", "chunk": "R1", "quote": ""}
    fake = types.SimpleNamespace(kg=types.SimpleNamespace(chunks={"R1": {"id": "R1", "text": text}}))
    llm_says(monkeypatch, supported=False)
    good, _ = ask.answer(fake, Result("q", chains=[[[triple]]], triples=[triple], chunk_ids=["R1"]))
    quote = good[0]["quote"]
    assert quote in text and "..." not in quote
    assert "CANIF_TX_OFFLINE 0x01 Transmit path" in quote and len(quote) < 300   # shows the link, not just the beginning


def test_steps_from_the_graph_go_through_the_same_check(solver, monkeypatch):
    """If a graph step had a bad quote, it must be dropped like any other claim."""
    monkeypatch.setattr(ask, "excerpt", lambda text, names: "words that are not in the requirement")
    llm_says(monkeypatch, supported=False)
    assert ask.answer(solver, solver.solve(BUSOFF))[0] == []


def test_a_quote_must_match_whole_words():
    assert ask.find_quote("set the mode now", "It will reset the mode now") is None


# ---------- 2. k is a hard limit ----------
@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("question", [BUSOFF, IMPACT, "What does CanIf_SetBaudrate do?", "Which header is included for mirroring?"])
def test_never_more_than_k_results(solver, question, k):
    assert len(solver.solve(question, k).chunk_ids) <= k


def test_the_limit_does_not_shorten_answers(solver, monkeypatch):
    """The reason it was exceeded: a chain needs all its steps. They must survive a small k by another way."""
    llm_says(monkeypatch, supported=False)
    assert len(ask.answer(solver, solver.solve(BUSOFF, k=1))[0]) == 3
    assert len(solver.solve(IMPACT, k=1).impact) > 1


# ---------- 3. the README matches what was measured ----------
ROWS = {"multi-hop": "Mode changes, multi-step", "single-hop": "Single-step",
        "new multi-hop": "Mixed topics, multi-step", "new single-hop": "Mixed topics, single-step",
        "validation multi": "Validation, multi-step", "validation single": "Validation, single-step"}
METHODS = ["BM25", "RAG", "KAG", "KAG+RAG"]


def readme_row(label, questions):
    m = re.search(rf"^\| \**{re.escape(label)} \({questions}\)\** \|(.*)\|\s*$", README, re.M)
    assert m, f"no README row '{label} ({questions})'"
    return [int(x) for x in re.findall(r"\d+", m[1])]


def test_readme_scores_are_the_saved_scores():
    assert {s["set"] for s in BENCHMARK["scores"]} == set(ROWS) == set(evaluate.SETS)
    for s in BENCHMARK["scores"]:
        assert readme_row(ROWS[s["set"]], s["questions"]) == [s[m] for m in METHODS], s["set"]
    total = sum(s["questions"] for s in BENCHMARK["scores"])
    assert readme_row("Total", total) == [sum(s[m] for s in BENCHMARK["scores"]) for m in METHODS]


def test_scores_belong_to_the_current_questions():
    for s in BENCHMARK["scores"]:
        lines = (ROOT / evaluate.SETS[s["set"]]).read_text(encoding="utf-8").splitlines()
        assert s["questions"] + s["skipped"] == sum(bool(x.strip()) for x in lines), s["set"]


def test_readme_does_not_claim_a_held_out_test_set():
    """Remove this test only when there is a question set nobody looked at before the final run."""
    claims = re.sub(r"not\s+held-out test sets", "", README)
    assert not re.search(r"held[- ]?out|unseen questions", claims, re.I)
    assert "no untouched test set yet" in README


# ---------- 4. the setup behind the scores is pinned ----------
def test_lock_names_exact_versions_of_the_models_in_use():
    models = repro.locked()["models"]
    assert set(models) == {hybridsearch.EMBED_MODEL, hybridsearch.RERANK_MODEL}
    assert all(re.fullmatch(r"[0-9a-f]{40}", revision) for revision in models.values())


def test_benchmark_was_made_with_the_locked_setup():
    lock, setup = repro.locked(), BENCHMARK["setup"]
    # not the LLM: these scores don't use it
    for part in ("python", "packages", "models", "data"):
        assert setup[part] == lock[part], part


@pytest.mark.parametrize("name", ["requirements.lock", "requirements-dev.txt"])
def test_every_package_has_an_exact_version(name):
    lines = [x.split("#")[0].strip() for x in (ROOT / name).read_text(encoding="utf-8").splitlines()]
    assert any(lines) and [x for x in lines if x and "==" not in x] == []


class FakeModel:
    loaded, encoded = {}, 0

    def __init__(self, name, revision=None, max_length=None):
        FakeModel.loaded[name] = revision

    def encode(self, texts, **kw):
        import numpy as np
        FakeModel.encoded += 1
        return np.ones((len(texts), 4))


@pytest.fixture
def pin(monkeypatch, tmp_path):
    """pin("aaa") behaves as if the lock file names revision aaa for both models."""
    fake = types.SimpleNamespace(SentenceTransformer=FakeModel, CrossEncoder=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setattr(repro, "model_revision", lambda name, revision=None: revision)
    FakeModel.loaded, FakeModel.encoded = {}, 0

    def set_revision(revision):
        models = dict.fromkeys((hybridsearch.EMBED_MODEL, hybridsearch.RERANK_MODEL), revision)
        monkeypatch.setattr(repro, "locked", lambda: {"models": models})
    return set_revision


def test_search_loads_the_pinned_models(demo_kg, pin, tmp_path):
    pin("aaa")
    hybridsearch.HybridSearch(demo_kg.chunks, str(tmp_path / "v.npz"))
    assert FakeModel.loaded == {hybridsearch.EMBED_MODEL: "aaa", hybridsearch.RERANK_MODEL: "aaa"}


def test_old_vectors_are_not_reused_after_a_model_update(demo_kg, pin, tmp_path):
    cache = str(tmp_path / "v.npz")
    for revision, times in (("aaa", 1), ("aaa", 1), ("bbb", 2)):
        pin(revision)
        hybridsearch.HybridSearch(demo_kg.chunks, cache)
        assert FakeModel.encoded == times


def test_evaluate_warns_when_the_setup_differs(solver, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "Solver", lambda *a, **k: solver)
    monkeypatch.setattr(evaluate, "SETS", {})
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])
    monkeypatch.setattr(repro, "current", lambda: {"packages": {"torch": "9.9"}})
    monkeypatch.setattr(repro, "locked", lambda: {"packages": {"torch": "2.0"}})
    evaluate.main()
    assert "packages.torch: locked 2.0, now 9.9" in capsys.readouterr().out
    monkeypatch.setattr(repro, "locked", lambda: {"packages": {"torch": "9.9"}})
    evaluate.main()
    assert "Warning" not in capsys.readouterr().out
