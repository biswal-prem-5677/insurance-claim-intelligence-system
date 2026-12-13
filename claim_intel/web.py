"""Flask application: scoring API, model card and the investigation view.

    python -m claim_intel.web                    # development server on 127.0.0.1:5000
    gunicorn "claim_intel.web:create_app()"      # production
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from claim_intel import __version__, graph
from claim_intel.schema import EXAMPLES, FIELDS, ValidationError
from claim_intel.scoring import load_model, score_claim

log = logging.getLogger("claim_intel")
_build_lock = threading.Lock()

CSP = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


LINKS = {"score": "/", "model": "/model", "investigate": "/investigate", "static": "/static/", "data": "/data/", "env": ["/static/env-server.js"]}


def _graph_files(build_dir: Path) -> Path:
    """Return the folder holding graph.json / leads.json, building them once if missing."""
    if not (build_dir / "graph.json").exists():
        with _build_lock:
            if not (build_dir / "graph.json").exists():
                log.info("building the investigation graph (about 30 s, once)")
                graph.build(build_dir)
    return build_dir


def create_app(build_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    app.json.sort_keys = False
    build_dir = Path(build_dir or os.environ.get("CLAIM_INTEL_BUILD_DIR", graph.OUT_DIR))
    model = load_model()

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    def page(template: str, **ctx):
        return render_template(template, version=__version__, links=LINKS, **ctx)

    @app.get("/")
    def index():
        return page("score.html", active="score")

    @app.get("/model")
    def model_card():
        return page("model.html", active="model", card=model.spec["card"])

    @app.get("/investigate")
    def investigate():
        _graph_files(build_dir)
        return page("investigate.html", active="investigate")

    @app.get("/data/<name>")
    def graph_data(name: str):
        if name not in ("graph.json", "leads.json"):
            return jsonify(error="not_found"), 404
        return send_from_directory(_graph_files(build_dir), name, max_age=3600)

    @app.get("/api/schema")
    def api_schema():
        return jsonify(FIELDS)

    @app.get("/api/examples")
    def api_examples():
        return jsonify(EXAMPLES)

    @app.get("/api/model")
    def api_model():
        return jsonify(model.spec["card"])

    @app.post("/api/score")
    def api_score():
        started = time.perf_counter()
        payload = request.get_json(silent=True)
        try:
            result = score_claim(payload, model)
        except ValidationError as e:
            return jsonify(error="validation_failed", fields=e.errors), 422
        log.info("scored band=%s ms=%.1f", result["band"], (time.perf_counter() - started) * 1000)  # no claim data is logged
        return jsonify(result)

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok", version=__version__, model=model.spec["version"])

    @app.errorhandler(404)
    def not_found(_):
        return (jsonify(error="not_found"), 404) if request.path.startswith(("/api/", "/data/")) else (page("error.html", code=404, message="That page does not exist."), 404)

    @app.errorhandler(405)
    def method_not_allowed(_):
        return jsonify(error="method_not_allowed"), 405

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="payload_too_large"), 413

    @app.errorhandler(500)
    def server_error(e):
        log.exception("unhandled error", exc_info=e)
        return (jsonify(error="server_error"), 500) if request.path.startswith("/api/") else (page("error.html", code=500, message="Something went wrong on our side."), 500)

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")))
