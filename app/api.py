"""Endpoints HTTP de l'API d'analyse de sentiments."""

from flask import Blueprint, jsonify, request

from app import db
from app.model import get_model

api = Blueprint("api", __name__)


@api.post("/analyze")
def analyze():
    """Analyse une liste de tweets et retourne {tweet: score}, score dans [-1, 1]."""
    tweets = request.get_json()
    if not isinstance(tweets, list) or not tweets:
        return jsonify({"error": "Le corps doit être une liste JSON non vide de tweets."}), 400
    scores = get_model().predict_scores(tweets)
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
