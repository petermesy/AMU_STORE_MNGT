# Flask application factory for malaria prediction API.
from __future__ import annotations

from flask import Flask
from flask_cors import CORS


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    from .routes import api_bp

    app.register_blueprint(api_bp, url_prefix="/api")
    return app