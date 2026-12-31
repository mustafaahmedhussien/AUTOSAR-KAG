"""Run with: python -m pytest. No Ollama needed; the LLM is replaced by fixed replies."""
import pytest

import ask
import extract
import llm
from build_chunks import body
from normalize import clean
from schema import check_triple, node_type
from solve import Solver


def chunk(text, section=""):
    return {"id": "SWS_CANIF_1", "req_id": "SWS_CANIF_1", "kind": "requirement", "section": section, "page": 1, "text": text}


BUSOFF = chunk("If CanIf_SetControllerMode(ControllerId, CAN_CS_STOPPED) or CanIf_ControllerBusOff(ControllerId) is called, "
               "the demo module shall set the PDU channel mode of that channel to CANIF_TX_OFFLINE.")


@pytest.fixture(scope="module")
def solver(demo_kg):
    return Solver(demo_kg)


def test_names_broken_by_the_pdf_are_repaired():
    assert clean("CAN_- CS_SLEEP and CANIF_TX_OF- FLINE, Can- IfTrcv, L- -PDU") == "CAN_CS_SLEEP and CANIF_TX_OFFLINE, CanIfTrcv, L-PDU"
    assert clean("transmis- sion of Rx- and Tx-PDUs") == "transmission of Rx- and Tx-PDUs"


def test_brackets_are_removed_so_the_rules_match():
    raw = "[SWS_CANIF_00866] Upstream requirements: SRS_Can_1 ⌈" + BUSOFF["text"] + "⌋ 64 of 255"
    assert body(raw) == BUSOFF["text"]


def test_schema():
    assert node_type("CANIF_TX_OFFLINE") == "Mode" and node_type("CANIF_E_UNINIT") == "Error" and node_type("Foo") is None
    assert check_triple("CanIf_Init", "sets", "CANIF_OFFLINE") is None
    assert check_triple("CANIF_OFFLINE", "calls", "CanIf_Init")
    assert check_triple("CanIf_Init", "disabled", "CANIF_OFFLINE")


def test_rule_keeps_the_condition():
    got = set(extract.rules(BUSOFF))
    assert ("CanIf_ControllerBusOff", "sets", "CANIF_TX_OFFLINE", "") in got
    assert ("CanIf_SetControllerMode", "sets", "CANIF_TX_OFFLINE", "called with CAN_CS_STOPPED") in got


def test_the_function_is_taken_from_the_section_title():
    c = chunk("the function shall raise the development error CANIF_E_UNINIT", "8.3.4 CanIf_SetControllerMode")
    assert ("CanIf_SetControllerMode", "reports", "CANIF_E_UNINIT", "development error detection is enabled") in set(extract.rules(c))


@pytest.mark.parametrize("change, ok", [
    ({}, True),
    ({"quote": "CanIf_Transmit shall call Can_Write directly"}, False),   # invented quote
    ({"object": "CanSM_Foo"}, False),                                      # name not in the chunk
    ({"relation": "returns"}, False),                                      # breaks the schema
])
def test_llm_triples_are_checked(change, ok):
    t = {"subject": "CanIf_ControllerBusOff", "relation": "sets", "object": "CANIF_TX_OFFLINE", "condition": "",
         "quote": "set the PDU channel mode of that channel to CANIF_TX_OFFLINE", **change}
    names = ["CanIf_ControllerBusOff", "CANIF_TX_OFFLINE", "CanIf_SetControllerMode"]
    assert (extract.reject_reason(t, BUSOFF, names) is None) == ok


def test_modes_listed_as_alternatives_are_not_a_link():
    c = chunk("Frames may still go out after change to CANIF_TX_OFFLINE or CANIF_OFFLINE mode")
    t = {"subject": "CANIF_TX_OFFLINE", "relation": "leads_to", "object": "CANIF_OFFLINE", "condition": "",
         "quote": "after change to CANIF_TX_OFFLINE or CANIF_OFFLINE mode"}
    assert extract.reject_reason(t, c, ["CANIF_TX_OFFLINE", "CANIF_OFFLINE"]) == "modes are only listed side by side"


def test_busoff_chain(solver):
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?", use_llm=False)
    assert r.chunk_ids[:3] == ["SWS_DEMO_00001", "SWS_DEMO_00002", "SWS_DEMO_00003"]


def test_no_false_chain_from_busoff_to_the_pn_filter(solver):
    """The filter needs a CanIf_SetPduMode call. Reaching it from bus-off would be a wrong conclusion."""
    assert solver.kg.path("CanIf_ControllerBusOff", "PnTxFilter") == []


def test_unknown_topic_falls_back_to_text_search(solver):
    r = solver.solve("Which header file is included for bus mirroring?", use_llm=False)
    assert r.fallback and r.chunk_ids


def test_bad_llm_plan_is_ignored(solver, monkeypatch):
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"steps": [{"op": "path", "from": "Nonsense", "to": "CanIf_Transmit"}]})
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?", use_llm=True)
    assert r.steps[0]["from"] != "Nonsense" and r.chains


def test_llm_cannot_replace_a_keyword_plan_that_works(solver, monkeypatch):
    """Seen with a real model: it planned causes(CanIf_ControllerBusOff), which finds nothing."""
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"steps": [{"op": "causes", "from": "CanIf_ControllerBusOff"}]})
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?", use_llm=True)
    assert r.chunk_ids[:3] == ["SWS_DEMO_00001", "SWS_DEMO_00002", "SWS_DEMO_00003"]


def test_llm_can_pick_nodes_the_word_lists_miss(solver, monkeypatch):
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"steps": [{"op": "path", "from": "CanIf_Init", "to": "CanIf_Transmit"}]})
    r = solver.solve("The ECU has just booted and every frame I hand over is refused. Why?", use_llm=True)
    assert "SWS_DEMO_00004" in r.chunk_ids and r.chains


def test_a_guessed_plan_cannot_push_out_text_results(solver, monkeypatch):
    q = "Which header file is included for bus mirroring?"
    best = solver.text.search(q, 1)[0]
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"steps": [{"op": "path", "from": "CanIf_Init", "to": "CanIf_Transmit"}]})
    solver.plans.clear()
    r = solver.solve(q, use_llm=True)
    solver.plans.clear()
    assert r.guessed and best in r.chunk_ids[:2]


def test_text_search_returns_requirements_and_uses_the_section():
    from textsearch import TextSearch
    c = {"P": {"req_id": None, "kind": "prose", "section": "7.1 Wake", "text": "waking the controller by the bus"},
         "R1": {"req_id": "R1", "kind": "requirement", "section": "7.1 Wake", "text": "something else entirely"},
         "R2": {"req_id": "R2", "kind": "requirement", "section": "7.2 Other", "text": "another unrelated sentence"},
         "R3": {"req_id": "R3", "kind": "requirement", "section": "7.3 More", "text": "third unrelated sentence"}}
    assert TextSearch(c).search("waking the bus") == ["R1"]


def test_answer_covers_every_step_of_the_chain(solver, monkeypatch):
    """Seen with a real model: it cited only the last requirement and skipped how bus-off leads there."""
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?")
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"supported": True, "claims": [
        {"text": "only the end", "citation": 3, "quote": "CanIf_Transmit() shall not accept a request"}]})
    good, _ = ask.answer(solver, r)
    assert [c["source"] for c in good] == ["SWS_DEMO_00001", "SWS_DEMO_00002", "SWS_DEMO_00003"]
    assert good[-1]["text"] == "only the end" and "from the graph" in good[0]["text"]


def test_every_printed_quote_is_an_exact_copy(solver, monkeypatch):
    """Also for steps the LLM left out, and when it changes capitals or punctuation."""
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?")
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"supported": True, "claims": [
        {"text": "x", "citation": 3, "quote": "canif_transmit shall NOT accept; a request"}]})
    good, _ = ask.answer(solver, r)
    assert len(good) == 3
    for c in good:
        assert c["quote"] in solver.kg.chunks[c["source"]]["text"] and "..." not in c["quote"]
    assert good[-1]["quote"] == "CanIf_Transmit() shall not accept a request"


def test_the_excerpt_of_a_long_requirement_shows_the_link():
    text = "Filler words come first " * 40 + "CANIF_TX_OFFLINE 0x01 Transmit path of the channel is disabled " + "and more words follow " * 40
    got = ask.excerpt(text, ["CANIF_TX_OFFLINE", "transmit path"])
    assert got in text and len(got) < 300 and "CANIF_TX_OFFLINE 0x01 Transmit path" in got


def test_a_quote_must_match_whole_words():
    assert ask.find_quote("set the mode now", "It will reset the mode now") is None


@pytest.mark.parametrize("question", ["Why does CanIf_Transmit fail after a bus-off?", "Which requirements are affected if CanIf_Transmit changes?"])
def test_k_is_a_hard_limit(solver, question):
    for k in (1, 2, 5):
        assert len(solver.solve(question, k).chunk_ids) <= k
    assert solver.solve(question, 1).chains or len(solver.solve(question, 1).impact) > 1   # nothing lost for the answer


def test_shortest_chain_is_used():
    def t(s, rel, o): return [{"s": s, "rel": rel, "o": o}]
    short = [t("CanIf_ControllerBusOff", "sets", "CANIF_TX_OFFLINE"), t("CANIF_TX_OFFLINE", "disables", "CanIf_Transmit")]
    long = [short[0], t("CANIF_TX_OFFLINE", "disables", "transmit path"), t("CanIf_Transmit", "requires", "transmit path")]
    assert ask.shortest_chains([long, short]) == [short]


def test_answer_drops_claims_without_a_real_quote(solver, monkeypatch):
    r = solver.solve("Why does CanIf_Transmit fail after a bus-off?", use_llm=False)
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"supported": True, "claims": [
        {"text": "good", "citation": 1, "quote": "the demo module shall set the PDU channel mode of that channel to CANIF_TX_OFFLINE"},
        {"text": "invented", "citation": 2, "quote": "the frame is silently dropped by hardware"},
        {"text": "bad number", "citation": 99, "quote": "CanIf shall set the PDU channel mode"}]})
    good, dropped = ask.answer(solver, r)
    assert "good" in [c["text"] for c in good] and "invented" not in [c["text"] for c in good] and len(dropped) == 2


def test_hybrid_search_with_stand_in_models(demo_kg, monkeypatch, tmp_path):
    """The real models are big downloads. Word counts stand in, which is enough to test the plumbing."""
    import re
    import sys
    import types

    import numpy as np

    calls = []

    class Encoder:
        def __init__(self, name, revision=None): pass

        def encode(self, x, **kw):
            calls.append(x)
            rows = []
            for text in [x] if isinstance(x, str) else x:
                v = np.zeros(512)
                for w in re.findall(r"[a-z]+", text.lower()):
                    v[sum(map(ord, w)) % 512] += 1
                rows.append(v / np.linalg.norm(v))
            return rows[0] if isinstance(x, str) else np.array(rows)

    class Reranker:
        def __init__(self, name, revision=None, max_length=None): pass

        def predict(self, pairs):
            return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Encoder, CrossEncoder=Reranker))
    monkeypatch.setattr("hybridsearch.HybridSearch.__init__.__defaults__", (str(tmp_path / "v.npz"),))
    s = Solver(demo_kg, hybrid=True)
    assert len(s.text.search("Which header file is included for bus mirroring?", 5)) == 5
    # chains still come first and complete
    r = s.solve("Why does CanIf_Transmit fail after a bus-off?", use_llm=False)
    assert r.chunk_ids[:3] == ["SWS_DEMO_00001", "SWS_DEMO_00002", "SWS_DEMO_00003"]
    assert len(s.solve("What does CanIf_SetBaudrate do?", use_llm=False).chunk_ids) == 5
    # the second start reads the vectors from the cache
    embedded = sum(isinstance(c, list) for c in calls)
    Solver(demo_kg, hybrid=True)
    assert sum(isinstance(c, list) for c in calls) == embedded == 1
