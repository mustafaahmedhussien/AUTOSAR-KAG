"""Pinned versions must really be used, and changes must be noticed."""
import json
import sys
import types

import repro


def test_differences_are_reported():
    lock = {"python": "3.11", "models": {"a": "1", "b": "2"}}
    assert repro.differences(lock, lock) == []
    assert repro.differences({"python": "3.11", "models": {"a": "1", "b": "9"}}, lock) == ["models.b: locked 2, now 9"]


def test_revision_is_read_from_the_model_cache(monkeypatch, tmp_path):
    path = tmp_path / "snapshots" / "abc123" / "config.json"
    hub = types.SimpleNamespace(try_to_load_from_cache=lambda name, file, revision=None: str(path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert repro.model_revision("some/model") == "abc123"
    hub.try_to_load_from_cache = lambda name, file, revision=None: None
    assert repro.model_revision("some/model") is None


def test_file_hash_ignores_windows_line_endings(tmp_path):
    (tmp_path / "a").write_bytes(b"x\r\ny\r\n")
    (tmp_path / "b").write_bytes(b"x\ny\n")
    assert repro.file_hash(tmp_path / "a") == repro.file_hash(tmp_path / "b")


def test_search_loads_the_pinned_models(demo_kg, monkeypatch, tmp_path):
    import numpy as np

    import hybridsearch
    loaded = {}

    class Model:
        def __init__(self, name, revision=None, max_length=None):
            loaded[name] = revision

        def encode(self, x, **kw):
            return np.ones((len(x), 4))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Model, CrossEncoder=Model))
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"models": {hybridsearch.EMBED_MODEL: "aaa", hybridsearch.RERANK_MODEL: "bbb"}}))
    monkeypatch.setattr(repro.locked, "__defaults__", (str(lock),))
    hybridsearch.HybridSearch(demo_kg.chunks, str(tmp_path / "v.npz"))
    assert loaded == {hybridsearch.EMBED_MODEL: "aaa", hybridsearch.RERANK_MODEL: "bbb"}
