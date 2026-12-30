"""One small helper: ask Ollama for JSON that follows a schema."""
import json
import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")   # must match a name in `ollama list`


def ask_json(system, user, schema):
    body = {"model": LLM_MODEL, "stream": False, "format": schema, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if LLM_MODEL.startswith("qwen3"):
        body["think"] = False
    try:
        r = requests.post(OLLAMA_URL, json=body, timeout=300)
    except requests.ConnectionError:
        raise SystemExit("Can't reach Ollama. Start it, or add --no-llm.")
    if r.status_code != 200:
        raise SystemExit(f"Ollama error {r.status_code}: {r.text}\nCheck LLM_MODEL against `ollama list`.")
    return json.loads(r.json()["message"]["content"])
