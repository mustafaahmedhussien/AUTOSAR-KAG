# autosar-kag

[![Quality gate](https://github.com/mustafaahmedhussien/AUTOSAR-KAG/actions/workflows/quality-gate.yml/badge.svg)](https://github.com/mustafaahmedhussien/AUTOSAR-KAG/actions/workflows/quality-gate.yml)

Knowledge Augmented Generation (KAG) on the AUTOSAR CanIf spec, measured against plain RAG. It is the follow-up to
[AutosarRag](https://github.com/mustafaahmedhussien/AutosarRag): RAG finds text that *looks like* the question,
KAG also follows the *links between* requirements. Runs locally with Ollama.

    Question: Why does CanIf_Transmit fail after a bus-off?

    CanIf_ControllerBusOff --sets-->     CANIF_TX_OFFLINE   [SWS_CANIF_00866]
    CANIF_TX_OFFLINE       --disables--> CanIf_Transmit     [SWS_CANIF_00489]

No single requirement contains this answer.

## Result

**A knowledge graph raised retrieval on multi-step mode questions from 4/12 to 10/12. Those are the questions it was
tuned on. On 15 validation questions on other topics it gave no gain: hybrid RAG with reranking did all the work.**

There is no untouched test set yet, so read these as development results, not as a prediction for new questions.

A question counts only if every requirement needed for the answer is in the top 5. Full R24-11 spec, 725 chunks.

| Questions | BM25 | RAG | KAG | **KAG+RAG** |
|---|---|---|---|---|
| Mode changes, multi-step (12) | 4 | 4 | 10 | **10** |
| Single-step (26) | 20 | 20 | 20 | **22** |
| Mixed topics, multi-step (8) | 4 | 3 | 3 | **3** |
| Mixed topics, single-step (7) | 7 | 6 | 7 | **6** |
| Validation, multi-step (10) | 3 | 6 | 2 | **6** |
| Validation, single-step (5) | 4 | 5 | 4 | **5** |
| **Total (68)** | 42 | 44 | 46 | **52** |

- **BM25**: keyword search. **RAG**: BM25 + embeddings (bge-small) + cross-encoder reranking.
- **KAG**: graph + BM25. **KAG+RAG** (the default): graph if the question names functions or modes it knows, else RAG.
- KAG+RAG found the evidence for every question that RAG did, and for 8 more.

How to read this:
- The sets are small, and one question is 10% of the multi-step validation set.
- The search code was tuned while looking at the first four sets.
- The validation sets were written before that tuning ended and were not used to change the search code. But the
  default (no LLM planning) was chosen after seeing their scores: KAG+RAG got 11/15 with it and 10/15 without it.
  That makes them validation sets, not held-out test sets.
- All questions and expected answers were written during development, not by an independent person.
- These numbers measure retrieval, not the quality of the final answers.

What did not work:
- Letting an LLM plan every graph query: 4/12 on mode questions, against 10/12 for keyword rules (both on an earlier version).
- Adding 48 LLM-extracted links to the 95 rule-based ones: KAG scored the same with and without them.
- Letting it plan only when the rules find nothing: 49/68 in total, against 52/68 without it (`--llm-plan`).
- Following cross-references between requirements ("see [SWS_CANIF_00390]"): slightly worse.

## Run it

    python -m pip install -r requirements.txt
    python build_chunks.py --pdf AUTOSAR_CP_SWS_CANInterface.pdf
    python extract.py                      # rules only, takes a second
    python ask.py "Why does CanIf_Transmit fail after a bus-off?"
    python evaluate.py --hybrid

To add links found by an LLM (Windows PowerShell; the model name must match `ollama list`):

    $env:LLM_MODEL="qwen3:8b"
    python extract.py --llm --limit 20     # then read data/rejected.jsonl
    python extract.py --llm

### Reproducing the scores

`repro.lock.json` (exact model revisions, data hashes) and `requirements.lock` (all packages) describe the machine
that produced the published scores. If they are in the repo, the pinned models are used automatically:

    python -m pip install -r requirements.lock
    python evaluate.py --hybrid --save results/benchmark.json

`evaluate.py` warns when your setup differs. The scores above need neither Ollama nor an LLM. `python repro.py --lock`
writes both files for a new setup.

## Files, in learning order

| File | KAG idea | What to look at |
|---|---|---|
| `schema.py` | Schema | Allowed node types and relations, and which way an effect travels |
| `normalize.py` | Alignment | Repairs names, so one thing is one node |
| `build_chunks.py` | - | Same requirement chunks as the RAG project |
| `extract.py` | Graph building | Rules first, then the LLM with three checks on every triple |
| `graph.py` | Mutual index | Link -> requirement and requirement -> names; `path`, `effects`, `causes`, `impact` |
| `solve.py` | Logical form | Question -> nodes -> steps -> evidence. Runs only if the question names something in the graph |
| `hybridsearch.py` | - | Embeddings + BM25 + reranking from the RAG project |
| `ask.py` | Generation | Answer with quotes that code checks |
| `textsearch.py` | - | BM25, returns requirements only, with a bonus for good matches in the same section |
| `repro.py` | - | Records and pins the versions behind a result |
| `evaluate.py` | - | KAG against text search |

## Limits

- A wrong triple gives a confident wrong answer. Check a sample of `data/triples.jsonl` by hand.
- Conditions are kept as text on each link, but the code doesn't check that the conditions along a path fit
  together. Example: `SWS_CANIF_00878` enables the PnTxFilter only when `CanIf_SetPduMode` is called, so a link
  from the mode itself would wrongly connect bus-off to the filter. A test guards this case.
- `data/links.csv` holds only the SRS links from chapter 6. Many SWS requirements have none.

## Exercises

1. Run `python graph.py CANIF_OFFLINE` and explain each link from its requirement.
2. Add an `Object` to `schema.py` (for example the receive buffer) and one rule in `extract.py` that uses it.
3. Two mode questions fail ("just booted", "dropped off the bus"). Find out why, then compare with `--llm-plan`.
4. Make `path` reject chains whose conditions contradict each other.

Tests: `python -m pytest`. They use a few made-up requirements and don't touch `data/`.
The same tests run on GitHub for every pull request (`pip install -r requirements-dev.txt` is enough to run them).

The AUTOSAR specification is not included. Download the PDF from autosar.org.
