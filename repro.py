"""
What exactly produced a benchmark result? Search scores depend on model and package versions.

    python repro.py            # show the current setup, and differences from repro.lock.json
    python repro.py --lock     # write repro.lock.json and requirements.lock from THIS machine

Run --lock on the machine that produced the published scores, then commit both files. From then on
hybridsearch.py loads exactly those model revisions, and evaluate.py warns when something differs.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

import requests

LOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repro.lock.json")
PACKAGES = ["sentence-transformers", "transformers", "torch", "tokenizers", "numpy", "rank_bm25", "networkx", "pymupdf"]


def locked(path=LOCK):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def model_revision(name, revision=None):
    """The commit of a Hugging Face model in the local cache, or None if it isn't downloaded."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(name, "config.json", revision=revision)
    # .../models--BAAI--bge-small-en-v1.5/snapshots/<commit>/config.json
    return os.path.basename(os.path.dirname(path)) if isinstance(path, str) else None


def ollama_digest():
    """The content hash of the Ollama model. Its NAME can point to new weights after `ollama pull`."""
    import llm
    try:
        models = requests.get(llm.OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=3).json()["models"]
    except (requests.RequestException, ValueError, KeyError):
        return None
    names = {llm.LLM_MODEL, llm.LLM_MODEL + ":latest"}
    return next((m["digest"] for m in models if m["name"] in names), None)


def file_hash(path):
    """Ignores line endings, so Windows and Linux agree."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def current():
    import llm
    from hybridsearch import EMBED_MODEL, RERANK_MODEL
    pinned = locked().get("models", {})
    return {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "models": {m: model_revision(m, pinned.get(m)) for m in (EMBED_MODEL, RERANK_MODEL)},
        # used for answers and `extract.py --llm`, never for the default search scores
        "ollama": {"name": llm.LLM_MODEL, "digest": ollama_digest()},
        # the graph and chunks decide the scores as much as the models do
        "data": {name: file_hash(f"data/{name}.jsonl") for name in ("chunks", "triples")},
    }


def differences(now, lock):
    out = []
    for key, old in lock.items():
        new = now.get(key)
        if isinstance(old, dict):
            out += [f"{key}.{d}" for d in differences(new or {}, old)]
        elif new != old:
            out.append(f"{key}: locked {old}, now {new}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    args = ap.parse_args()
    now = current()
    if not args.lock:
        print(json.dumps(now, indent=2))
        lock = locked()
        changed = differences(now, lock)
        if not lock:
            print("\nNo repro.lock.json yet.")
        elif changed:
            print("\nDifferent from the lock:\n  " + "\n  ".join(changed))
        else:
            print("\nSame as the lock.")
        return
    missing = [m for m, revision in now["models"].items() if not revision] + [f"data/{k}.jsonl" for k, v in now["data"].items() if not v]
    if missing:
        raise SystemExit(f"Not found on this machine: {', '.join(missing)}\nRun `python evaluate.py --hybrid` once, then try again.")
    if not now["ollama"]["digest"]:
        print(f"Note: Ollama isn't running or has no {now['ollama']['name']!r}, so the LLM is not locked. Set LLM_MODEL to lock it.")
    with open(LOCK, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(now, indent=2) + "\n")
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    with open(os.path.join(os.path.dirname(LOCK), "requirements.lock"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Written by `python repro.py --lock` on {platform.system()}, Python {now['python']}\n" + frozen)
    print("Wrote repro.lock.json and requirements.lock. Commit both.")


if __name__ == "__main__":
    main()
