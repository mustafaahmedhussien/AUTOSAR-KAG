"""
Stage 1 - chunks. Same idea as the RAG project: one chunk per requirement.

    python build_chunks.py --pdf AUTOSAR_CP_SWS_CANInterface.pdf    # the full spec: use this one
    python build_chunks.py --csv data/demo_requirements.csv         # 12 made-up requirements, no PDF needed

Writes data/chunks.jsonl: {id, req_id, kind, section, page, text}
"""
import argparse
import csv
import json
from collections import Counter

from normalize import clean

OUT = "data/chunks.jsonl"


def body(text):
    """'[SWS_CANIF_00866] ⌈If CanIf_...⌋' -> 'If CanIf_...'. The extraction rules expect the bare sentence."""
    text = clean(text)
    if "⌈" in text:
        text = text[text.index("⌈") + 1:]
    return text.split("⌋")[0].strip()


def from_csv(path):
    """Columns id, page, text, as written by AutosarRag/list_requirements.py (which cuts texts at 300 characters)."""
    for row in csv.DictReader(open(path, encoding="utf-8-sig")):
        if not row["id"].startswith("SWS_") or "⌈" not in row["text"]:
            continue   # only listed in a table, or no requirement body
        yield {"req_id": row["id"], "kind": "requirement", "section": "", "page": int(row["page"]), "text": body(row["text"])}


def from_pdf(path, module="CanIf"):
    import pymupdf
    from pdf_chunks import build_chunks, read_lines, tag_sections
    doc = pymupdf.open(path)
    for c in build_chunks(tag_sections(doc, read_lines(doc)), module):
        text = c["text"].split("\n", 1)[-1]   # drop the "CanIf | 7.1 | ID" header line
        yield {**c, "text": body(text) if c["kind"] == "requirement" else clean(text)}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf")
    src.add_argument("--csv")
    args = ap.parse_args()

    seen, chunks = Counter(), []
    for c in (from_pdf(args.pdf) if args.pdf else from_csv(args.csv)):
        base = c["req_id"] or "SECTION " + (c["section"].split(" ")[0] or "?")
        seen[base] += 1
        # every chunk needs a stable ID: it is what ties a graph link back to its text
        chunks.append({"id": base if seen[base] == 1 else f"{base}#{seen[base]}", **c})
    with open(OUT, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    print(f"{len(chunks)} chunks ({sum(c['kind'] == 'requirement' for c in chunks)} requirements) -> {OUT}")


if __name__ == "__main__":
    main()
