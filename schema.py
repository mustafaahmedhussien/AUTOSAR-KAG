"""
Stage 0 - the schema: which things and links the graph may contain.

This is the main difference from "let an LLM extract whatever it likes". Everything downstream
(rules, LLM extraction, planning) can only use these types, relations and names.
"""
import re

# relation: (allowed subject types, allowed object types, direction the EFFECT travels, meaning)
# The effect direction matters: "CanIf_Transmit requires transmit path" is written from Transmit to
# the path, but a disabled path affects Transmit, so the effect travels backwards ("rev").
RELATIONS = {
    "sets":     ({"Function"}, {"Mode"}, "fwd", "calling the function switches to this mode"),
    "leads_to": ({"Mode"}, {"Mode"}, "fwd", "entering one mode forces another mode"),
    "enables":  ({"Function", "Mode"}, {"Object"}, "fwd", "switches the object on"),
    "disables": ({"Function", "Mode", "Object"}, {"Object", "Function"}, "fwd", "switches off or blocks"),
    "clears":   ({"Function", "Mode"}, {"Object"}, "fwd", "empties or resets the object"),
    "requires": ({"Function"}, {"Mode", "Object"}, "rev", "only works while this holds"),
    "calls":    ({"Function"}, {"Function"}, "fwd", "calls this function"),
    "returns":  ({"Function"}, {"Error"}, "fwd", "can return this code"),
    "reports":  ({"Function"}, {"Error"}, "fwd", "can report this error to the DET"),
}

# Things without an identifier in the spec. A fixed list, so "Tx buffer" and "transmit buffers"
# become ONE node. Add a line here when you need a new one. Key = node name, value = regex.
OBJECTS = {
    "transmit path":   r"transmit path|transmit and receive path|tx path",
    "receive path":    r"receive path|transmit and receive path|rx path",
    "transmit buffer": r"transmit buffers?|tx buffers?",
    "PnTxFilter":      r"\bPnTxFilter\b",
    "wake-up event":   r"stored event from previous wake-?up|wake-?up events?",
}

# How people say things in questions -> graph node. Only used on questions, never on the spec.
ALIASES = {
    r"bus[- ]?off": "CanIf_ControllerBusOff",
    r"\b(controller|can)\b.*\b(stop|stopped|stops)\b": "CAN_CS_STOPPED",
    r"\b(sleep|sleeps|asleep|sleeping)\b": "CAN_CS_SLEEP",
    r"\b(transmit|transmission|transmitting|send|sending|sent)\b(?! (buffer|path))": "CanIf_Transmit",
    r"\bpn ?tx ?filter\b|partial network\w* filter": "PnTxFilter",
    r"\binitiali[sz]\w+": "CanIf_Init",
}

NAME_RE = re.compile(
    r"\b(?:CanIf|Can|CanSM|CanTrcv|CanTSyn|CanTp|CanNm|PduR|EcuM|Det|J1939\w*)_[A-Z]\w+"
    r"|\b(?:CANIF|CAN_CS)_\w*[A-Z0-9]\b|\bE_(?:NOT_)?OK\b")


def node_type(name):
    """Type of a node, decided from its name. None = not allowed in the graph."""
    if name in OBJECTS:
        return "Object"
    if re.fullmatch(r"CAN_CS_[A-Z]+|CANIF_(?:TX_)?(?:OFFLINE(?:_ACTIVE)?|ONLINE)", name):
        return "Mode"
    if re.fullmatch(r"CANIF_E_\w+|E_(?:NOT_)?OK", name):
        return "Error"
    if NAME_RE.fullmatch(name) and not name.endswith("Type") and not name.isupper():
        return "Function"
    return None


def entities_in(text):
    """Every schema entity mentioned in a text, in order of appearance."""
    found = [(m.start(), m.group()) for m in NAME_RE.finditer(text) if node_type(m.group())]
    for name, pattern in OBJECTS.items():
        m = re.search(pattern, text, re.I)
        if m:
            found.append((m.start(), name))
    return list(dict.fromkeys(name for _, name in sorted(found)))


def check_triple(s, rel, o):
    """Return a reason the triple breaks the schema, or None if it is fine."""
    if rel not in RELATIONS:
        return f"unknown relation {rel!r}"
    if s == o:
        return "subject equals object"
    subj, obj, _, _ = RELATIONS[rel]
    if node_type(s) not in subj:
        return f"{s!r} ({node_type(s)}) can't be the subject of {rel}"
    if node_type(o) not in obj:
        return f"{o!r} ({node_type(o)}) can't be the object of {rel}"
    return None
