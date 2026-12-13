import json
import shutil
import subprocess
import sys

import pytest

from claim_intel import build_demo
from claim_intel.schema import validate
from claim_intel.scoring import load_model
from tests.conftest import ROOT

DOCS = ROOT / "docs"


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    build_dir = tmp_path_factory.mktemp("graph")
    for name in ("graph.json", "leads.json"):
        shutil.copy(DOCS / "data" / name, build_dir / name)
    return build_demo.build(out / "site", build_dir)


def test_published_demo_is_in_sync_with_the_sources(rebuilt):
    stale = []
    for path in sorted(rebuilt.rglob("*")):
        if path.is_file():
            committed = DOCS / path.relative_to(rebuilt)
            if not committed.exists() or committed.read_bytes() != path.read_bytes():
                stale.append(str(path.relative_to(rebuilt)))
    assert not stale, f"docs/ is out of date ({stale}); run: python -m claim_intel.build_demo"


def test_demo_pages_use_only_relative_links():
    for page in DOCS.glob("*.html"):
        html = page.read_text()
        assert 'href="/' not in html and 'src="/' not in html, f"{page.name} has absolute paths that break on GitHub Pages"


def test_demo_ships_every_file_it_references():
    for page in DOCS.glob("*.html"):
        for ref in __import__("re").findall(r'(?:src|href)="([^"#]+)"', page.read_text()):
            if not ref.startswith("http"):
                assert (DOCS / ref).exists(), f"{page.name} references missing {ref}"


def test_demo_model_is_the_served_model():
    assert (DOCS / "data" / "model.json").read_bytes() == (ROOT / "models" / "model.json").read_bytes()


def test_parity_fixtures_match_the_current_python_scorer():
    sys.path.insert(0, str(ROOT / "tests"))
    import make_parity_fixtures
    assert make_parity_fixtures.build_cases() == json.loads((ROOT / "tests" / "fixtures" / "parity.json").read_text()), \
        "fixtures are stale: run python tests/make_parity_fixtures.py"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_scorer_matches_python_scorer():
    result = subprocess.run(["node", str(ROOT / "tests" / "parity.js")], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_card_is_generated_from_the_current_metrics():
    from claim_intel import model_card
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    assert (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8") == model_card.render(metrics), "run: python -m claim_intel.model_card"
