"""The question files are the benchmark. A typo in an ID would silently count as a wrong answer."""
import json
import re
from pathlib import Path

import pytest

DATA = Path(__file__).parent.parent / "data"
SETS = sorted(DATA.glob("testset_*.jsonl"))


def test_all_question_sets_are_there():
    assert len(SETS) == 6


@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_question_set_is_valid(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = [r["q"] for r in rows]
    assert rows and len(set(questions)) == len(questions), "empty file or duplicate question"
    for r in rows:
        # single-hop rows list acceptable IDs; an empty list marks a question the spec can't answer
        options = r["any_of"] if "any_of" in r else [[i] for i in r["ids"]]
        assert r["q"].strip() and all(options), r["q"]
        assert "any_of" not in r or options, r["q"]
        for req_id in (i for o in options for i in o):
            assert re.fullmatch(r"(SWS|ECUC)_[A-Za-z]+_\d{5}", req_id), f"bad ID {req_id!r} in: {r['q']}"
