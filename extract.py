"""
Stage 2 - triples: (subject, relation, object) plus the requirement and quote they came from.

    python extract.py              # rules only: instant, no LLM
    python extract.py --llm        # rules, then the LLM for everything the rules can't read
    python extract.py --llm --limit 20     # try 20 chunks first

AUTOSAR text is very regular ("X shall call Y"), so rules read a lot of it reliably. The LLM covers
the rest, and every LLM triple must pass three checks: it fits the schema, both names are in the
chunk, and its quote is really there. Failures go to data/rejected.jsonl - read that file, it shows
what your model gets wrong. LLM replies are cached, so a stopped run continues where it was.
"""
import argparse
import hashlib
import json
import os
import re

import llm
from normalize import clean
from schema import RELATIONS, check_triple, entities_in

CHUNKS, OUT = "data/chunks.jsonl", "data/triples.jsonl"
REJECTED, CACHE = "data/rejected.jsonl", "data/llm_cache.jsonl"

F = r"((?:CanIf|Can|CanSM|CanTrcv)_[A-Z]\w+)"        # a function name
ARGS = r" ?(?:\([^)]*\))?"                           # optional (arguments)
MODE = r"(CAN_CS_[A-Z]+|CANIF_(?:TX_)?(?:OFFLINE_ACTIVE|OFFLINE|ONLINE))"


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")] if os.path.exists(path) else []


# ---------- pass 1: rules ----------
def rules(chunk):
    """Yield (subject, relation, object, condition) for sentence patterns that are always worded alike."""
    t = chunk["text"]
    # "the function shall ..." names no function; the section title does ("8.3.1 CanIf_Init")
    m = re.search(F, chunk["section"])
    this_function = m.group(1) if m else None

    for m in re.finditer(rf"{F}{ARGS} shall call (?:the function )?{F}", t):
        yield m[1], "calls", m[2], ""
    for m in re.finditer(rf"Within {F}{ARGS} the function {F}{ARGS} shall be called", t):
        yield m[1], "calls", m[2], ""
    for m in re.finditer(rf"[Ww]hen (?:callback )?{F}{ARGS} is called, (?:the )?CanIf shall call {F}", t):
        yield m[1], "calls", m[2], ""

    for m in re.finditer(rf"{F}{ARGS} shall (?:not accept a request and )?return (E_NOT_OK|E_OK)", t):
        yield m[1], "returns", m[2], ""
    for m in re.finditer(rf"of {F}{ARGS} has an invalid value.*?error code .*?(CANIF_E_\w+)", t):
        yield m[1], "reports", m[2], "a parameter has an invalid value"
    m = re.search(r"the function shall raise the development error (CANIF_E_\w+)", t)
    if m and this_function:
        yield this_function, "reports", m[1], "development error detection is enabled"

    # "If CanIf_SetControllerMode(ControllerId, CAN_CS_STOPPED) or CanIf_X(...) is called, CanIf shall set ... to MODE"
    m = re.search(rf"^If (.*?) is called.*? shall set the PDU channel mode .*? to {MODE}", t)
    if m:
        for name, args in re.findall(rf"{F}(\([^)]*\))?", m[1]):
            arg = re.search(MODE, args)
            yield name, "sets", m[2], f"called with {arg[1]}" if arg else ""
            if arg:
                yield arg[1], "leads_to", m[2], ""
    m = re.search(rf"[Dd]uring initialization CanIf shall switch every channel to {MODE}", t)
    if m:
        yield "CanIf_Init", "sets", m[1], ""

    # "If CanIf_X(ControllerId, MODE) is called ... the PnTxFilter ... shall be enabled"
    m = re.search(rf"^If {F}\([^)]*?{MODE}\) is called.*?PnTxFilter .*?shall be enabled", t)
    if m:
        yield m[1], "enables", "PnTxFilter", f"called with {m[2]}"
        # Don't also write "MODE enables PnTxFilter": the text only says so for THIS call. Bus-off sets
        # CANIF_TX_OFFLINE too, and would then falsely appear to switch the filter on.
    m = re.search(rf"If the PnTxFilter .*?is enabled, CanIf shall block all Tx requests.*?{F}", t)
    if m:
        yield "PnTxFilter", "disables", m[1], "except the configured PN filter PDUs"

    # datatype table: "CANIF_TX_OFFLINE 0x01 Transmit path of the corresponding channel is disabled"
    for m in re.finditer(rf"{MODE} 0x\w+ (?:= ?\d+ )?(Transmit and receive|Transmit|Receive) path "
                         r"of the corresponding channel (?:is|are) (disabled|enabled)", t):
        for path in ("transmit path", "receive path"):
            if path.split()[0] in m[2].lower():
                yield m[1], {"disabled": "disables", "enabled": "enables"}[m[3]], path, ""
    m = re.search(rf"switching to {MODE} mode CanIf shall: (.*)", t)
    if m:
        stop = re.search(rf"prevent forwarding of transmit requests {F}", m[2])
        if stop:
            yield m[1], "disables", stop[1], ""
        if re.search(r"clear the corresponding CanIf transmit buffers", m[2]):
            yield m[1], "clears", "transmit buffer", ""
    m = re.search(rf"enters state {MODE}, then CanIf shall clear the CanIf transmit buffers", t)
    if m:
        yield m[1], "clears", "transmit buffer", ""
    m = re.search(rf"mode is set to {MODE} the stored event from previous wake-up .*?shall be cleared", t)
    if m:
        yield m[1], "clears", "wake-up event", ""

    # "X shall not accept a request, if the controller mode ... is different to CAN_CS_STARTED and the channel mode ..."
    m = re.search(rf"{F}{ARGS} shall not accept a .*?request.*?different to {MODE} and the channel mode .*?"
                  r"(transmit|receive) path", t)
    if m:
        yield m[1], "requires", m[2], ""
        yield m[1], "requires", f"{m[3]} path", f"the text ties this to the controller mode not being {m[2]}"


# ---------- pass 2: LLM ----------
SYSTEM = """You extract facts from ONE AUTOSAR CanIf requirement as triples.

Allowed relations (subject -> object):
{relations}

Rules:
- "subject" and "object" must be copied exactly from the NAMES list.
- "quote" must be copied word for word from the requirement and must show the relation.
- "condition" is the if/when part, or "".
- Only extract what the text states. If two names merely appear together, extract nothing.
- An empty list is a normal, correct answer.

Example. NAMES: CanIf_SetBaudrate, Can_SetBaudrate
Text: The service CanIf_SetBaudrate() shall call Can_SetBaudrate(Controller, BaudRateConfigID).
Answer: {{"triples":[{{"subject":"CanIf_SetBaudrate","relation":"calls","object":"Can_SetBaudrate",\
"condition":"","quote":"CanIf_SetBaudrate() shall call Can_SetBaudrate"}}]}}""".format(
    relations="\n".join(f"- {r}: {'/'.join(sorted(s))} -> {'/'.join(sorted(o))}. {why}"
                        for r, (s, o, _, why) in RELATIONS.items()))


def llm_schema(names):
    s = {"type": "string"}
    item = {"subject": {"enum": names}, "relation": {"enum": list(RELATIONS)}, "object": {"enum": names},
            "condition": s, "quote": s}
    return {"type": "object", "required": ["triples"], "properties": {"triples": {"type": "array", "items": {
        "type": "object", "properties": item, "required": list(item)}}}}


def words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def llm_triples(chunk, names, cache):
    user = f"NAMES: {', '.join(names)}\nText: {chunk['text']}"
    key = hashlib.sha1(f"{llm.LLM_MODEL}\n{SYSTEM}\n{user}".encode()).hexdigest()
    if key not in cache:
        cache[key] = llm.ask_json(SYSTEM, user, llm_schema(names))
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": cache[key]}, ensure_ascii=False) + "\n")
    return cache[key].get("triples", [])


def reject_reason(t, chunk, names):
    """The three checks for LLM triples."""
    if t["subject"] not in names or t["object"] not in names:
        return "name is not in this chunk"
    q = words(clean(t["quote"]))
    if len(q) < 3 or " ".join(q) not in " ".join(words(chunk["text"])):
        return "quote is not in this chunk"
    # "change to CANIF_TX_OFFLINE or CANIF_OFFLINE" lists two alternatives. Small models read it as
    # "CANIF_TX_OFFLINE leads_to CANIF_OFFLINE": a real quote, but a wrong link (seen on SWS_CANIF_00118).
    a, b = re.escape(t["subject"]), re.escape(t["object"])
    if t["relation"] == "leads_to" and re.search(rf"\b(?:{a} (?:or|and) {b}|{b} (?:or|and) {a})\b", clean(t["quote"])):
        return "modes are only listed side by side"
    return check_triple(t["subject"], t["relation"], t["object"])


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--limit", type=int, help="only send this many chunks to the LLM")
    args = ap.parse_args()

    chunks = load(CHUNKS)
    if not chunks:
        raise SystemExit("No chunks. Run build_chunks.py first.")
    triples, rejected, seen = [], [], set()

    def keep(c, s, rel, o, cond, quote, method):
        key = (s, rel, o, c["id"])
        if key not in seen:
            seen.add(key)
            triples.append({"s": s, "rel": rel, "o": o, "condition": cond, "chunk": c["id"],
                            "quote": quote, "method": method})

    for c in chunks:
        for s, rel, o, cond in rules(c):
            why = check_triple(s, rel, o)
            if why:
                rejected.append({"chunk": c["id"], "method": "rule", "why": why, "triple": [s, rel, o]})
            else:
                keep(c, s, rel, o, cond, "", "rule")
    n_rules = len(triples)

    if args.llm:
        cache = {x["key"]: x["reply"] for x in load(CACHE)}
        # a triple needs two names, so chunks that mention fewer can't produce one
        todo = [(c, n) for c in chunks if c["kind"] == "requirement" and len(n := entities_in(c["text"])) >= 2]
        for i, (c, names) in enumerate(todo[:args.limit], 1):
            print(f"\r{i}/{len(todo[:args.limit])} {c['id']}      ", end="", flush=True)
            for t in llm_triples(c, names, cache):
                why = reject_reason(t, c, names)
                if why:
                    rejected.append({"chunk": c["id"], "method": "llm", "why": why, "triple": t})
                else:
                    keep(c, t["subject"], t["relation"], t["object"], t["condition"], t["quote"], "llm")
        print()

    for path, rows in ((OUT, triples), (REJECTED, rejected)):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(triples)} triples ({n_rules} from rules, {len(triples) - n_rules} from the LLM), "
          f"{len(rejected)} rejected -> {OUT}")


if __name__ == "__main__":
    main()
