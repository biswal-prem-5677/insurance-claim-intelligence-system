"""Production entry point: ``gunicorn wsgi:app``."""
import logging

from claim_intel.web import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = create_app()
