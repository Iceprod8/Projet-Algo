"""Application Flask SocialMetrics AI."""

from flask import Flask


def create_app():
    app = Flask(__name__)
    # Réponses JSON lisibles : accents non échappés, ordre des tweets conservé.
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    from app.api import api
    app.register_blueprint(api)
    return app
