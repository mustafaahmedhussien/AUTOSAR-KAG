"""The tests build their own small graph from made-up requirements in a temporary folder.
They never read or change your data/ folder, so they give the same result whatever spec you loaded."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def demo_kg(tmp_path_factory):
    from graph import KG
    folder = tmp_path_factory.mktemp("demo")
    (folder / "data").mkdir()
    env = {**os.environ, "PYTHONUTF8": "1"}
    for command in (["build_chunks.py", "--csv", os.path.join(ROOT, "data", "demo_requirements.csv")], ["extract.py"]):
        subprocess.run([sys.executable, os.path.join(ROOT, command[0]), *command[1:]], cwd=folder, env=env, check=True)
    return KG(folder / "data" / "chunks.jsonl", folder / "data" / "triples.jsonl", folder / "no_links.csv")
