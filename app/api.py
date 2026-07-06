"""Endpoints HTTP de l'API d'analyse de sentiments."""

from flask import Blueprint, jsonify, request

from app import db
from app.model import get_model

api = Blueprint("api", __name__)

MAX_TWEETS = 500  # garde-fou contre les requêtes démesurées


def _bad_request(message):
    return jsonify({"error": message}), 400


def _extract_tweets(payload):
    """Valide le corps de la requête et en extrait la liste de tweets.

    Accepte un tableau JSON brut (format du sujet) ou, par tolérance,
    un objet {"tweets": [...]}. Retourne (tweets, None) si le corps est
    valide, (None, message d'erreur) sinon.
    """
    if isinstance(payload, dict) and "tweets" in payload:
        payload = payload["tweets"]
    if not isinstance(payload, list):
        return None, ("Le corps de la requête doit être un tableau JSON de "
                      "chaînes de caractères (string[]).")
    if not payload:
        return None, "La liste de tweets est vide."
    if len(payload) > MAX_TWEETS:
        return None, (f"Trop de tweets ({len(payload)}) : "
                      f"maximum {MAX_TWEETS} par requête.")
    for i, item in enumerate(payload):
        if not isinstance(item, str):
            return None, f"L'élément {i} n'est pas une chaîne de caractères."
        if not item.strip():
            return None, f"L'élément {i} est une chaîne vide."
    return payload, None


@api.post("/analyze")
def analyze():
    """Analyse une liste de tweets et retourne {tweet: score}, score dans [-1, 1]."""
    payload = request.get_json(silent=True)
    if payload is None:
        return _bad_request("Corps JSON invalide ou en-tête "
                            "Content-Type: application/json manquant.")

    tweets, error = _extract_tweets(payload)
    if error:
        return _bad_request(error)

    try:
        model = get_model()
    except FileNotFoundError:
        return jsonify({"error": "Modèle non entraîné : exécuter "
                                 "`python scripts/train.py`."}), 503

    scores = model.predict_scores(tweets)
    return jsonify({tweet: round(score, 4) for tweet, score in zip(tweets, scores)})


@api.get("/health")
def health():
    """État du service : accès base de données et présence du modèle."""
    status = {"status": "ok"}

    try:
        status["tweets_in_database"] = db.count_tweets()
        status["database"] = "ok"
    except Exception as exc:
        status["status"] = "degraded"
        status["database"] = f"erreur : {exc}"

    try:
        get_model()
        status["model"] = "ok"
    except FileNotFoundError:
        status["status"] = "degraded"
        status["model"] = "absent (exécuter scripts/train.py)"

    return jsonify(status), 200 if status["status"] == "ok" else 503


# Erreurs génériques au format JSON plutôt que les pages HTML de Flask.
@api.app_errorhandler(404)
def not_found(_):
    return jsonify({"error": "Route inconnue. Endpoints disponibles : "
                             "POST /analyze, GET /health."}), 404


@api.app_errorhandler(405)
def method_not_allowed(_):
    return jsonify({"error": "Méthode non autorisée sur cette route."}), 405


@api.app_errorhandler(500)
def server_error(_):
    return jsonify({"error": "Erreur interne du serveur."}), 500
