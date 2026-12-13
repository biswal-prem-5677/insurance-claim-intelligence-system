"""Build the static browser demo into ``docs/`` (served by GitHub Pages).

    python -m claim_intel.build_demo

The demo uses the same templates, stylesheet and UI code as the Flask app. The scorer runs in the
browser from ``models/model.json``; the network view uses ``graph.json`` and ``leads.json``.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from claim_intel import __version__, graph
from claim_intel.web import create_app

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
OUT = ROOT / "docs"
DEMO_LINKS = {"score": "index.html", "model": "model.html", "investigate": "investigate.html", "static": "static/", "data": "data/",
              "env": ["static/scorer.js", "static/env-demo.js"]}
PAGES = {"index.html": ("score.html", {"active": "score"}),
         "model.html": ("model.html", {"active": "model"}),
         "investigate.html": ("investigate.html", {"active": "investigate"}),
         "404.html": ("error.html", {"code": 404, "message": "That page does not exist."})}
SHARED_STATIC = ["style.css", "app.js", "graph.js", "investigate.js", "scorer.js", "env-demo.js"]


def build(out: Path = OUT, build_dir: Path = graph.OUT_DIR) -> Path:
    if not (build_dir / "graph.json").exists():
        graph.build(build_dir)
    app = create_app(build_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "static").mkdir(parents=True)
    (out / "data").mkdir()
    for page, (template, ctx) in PAGES.items():
        html = app.jinja_env.get_template(template).render(version=__version__, links=DEMO_LINKS, card=None, **ctx)
        (out / page).write_text(html, encoding="utf-8")
    for name in SHARED_STATIC:
        shutil.copy(PKG / "static" / name, out / "static" / name)
    shutil.copy(ROOT / "models" / "model.json", out / "data" / "model.json")
    for name in ("graph.json", "leads.json"):
        shutil.copy(build_dir / name, out / "data" / name)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out


if __name__ == "__main__":
    print("demo written to", build())
