"""End-to-end check of the graph builder on a throw-away copy of the repo."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_graph_has_the_documented_size(tmp_path):
    work = tmp_path / "repo"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.html", ".pytest_cache"))
    result = subprocess.run(
        [sys.executable, "src/fraud_investigation_system.py"],
        cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
    )
    assert result.returncode == 0, result.stderr[-500:]
    out = result.stdout
    assert re.search(r"Number of nodes:\s*2608", out)
    assert re.search(r"Number of edges:\s*3000", out)
    assert (work / "fraud_investigation_network.html").stat().st_size > 100_000
