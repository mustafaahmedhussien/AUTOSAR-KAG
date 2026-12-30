"""
Text clean-up shared by every stage.

The PDF breaks identifiers across lines ("CANIF_TX_OF- FLINE", "Can- IfTrcvMode"). In RAG that
only hurts search a little. In KAG it is worse: two spellings become two graph nodes, and the path
between them is lost. So names are repaired BEFORE anything is extracted.
"""
import re


def clean(text):
    text = " ".join(text.split())
    text = text.replace("- -", "-")                                     # L- -PDUs -> L-PDUs
    text = re.sub(r"_- ?(?=[A-Za-z])", "_", text)                       # CAN_- CS_SLEEP -> CAN_CS_SLEEP
    text = re.sub(r"(?<=[A-Z]{2})- (?=[A-Z]{2})", "", text)             # TX_OF- FLINE  -> TX_OFFLINE
    text = re.sub(r"\b(Can\w*)- (?=[A-Z][a-z])", r"\1", text)           # Can- IfBus    -> CanIfBus
    text = re.sub(r"(?<=[a-z])- (?!(?:and|or|to)\b)(?=[a-z])", "", text)  # transmis- sion -> transmission
    return text
