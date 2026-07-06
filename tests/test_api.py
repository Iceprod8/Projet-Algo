"""Tests de l'API : validation des entrées et format des réponses.

Nécessite un modèle entraîné (models/sentiment.joblib, voir scripts/train.py).
MySQL n'est pas nécessaire : l'endpoint /health n'est pas couvert ici.
"""

import pytest

from app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.testing = True
    return app.test_client()


def test_analyse_nominale(client):
    tweets = [
        "J'adore ce produit, il est excellent !",
        "C'est une catastrophe, je suis très déçu.",
        "Le magasin ouvre à 9h demain.",
    ]
    response = client.post("/analyze", json=tweets)
    assert response.status_code == 200
    data = response.get_json()
    assert set(data.keys()) == set(tweets)
    for score in data.values():
        assert -1.0 <= score <= 1.0
    # Le tweet positif doit être mieux noté que le tweet négatif.
    assert data[tweets[0]] > data[tweets[1]]


def test_format_objet_tweets(client):
    response = client.post("/analyze", json={"tweets": ["Service au top, je recommande !"]})
    assert response.status_code == 200


def test_liste_vide(client):
    response = client.post("/analyze", json=[])
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_corps_non_liste(client):
    response = client.post("/analyze", json={"message": "bonjour"})
    assert response.status_code == 400


def test_element_non_chaine(client):
    response = client.post("/analyze", json=["un tweet", 42])
    assert response.status_code == 400


def test_chaine_vide(client):
    response = client.post("/analyze", json=["un tweet", "   "])
    assert response.status_code == 400


def test_json_invalide(client):
    response = client.post("/analyze", data="pas du json",
                           content_type="application/json")
    assert response.status_code == 400


def test_mauvaise_methode(client):
    response = client.get("/analyze")
    assert response.status_code == 405
    assert "error" in response.get_json()


def test_modele_absent(client, monkeypatch, tmp_path):
    import app.model as model_module
    monkeypatch.setattr(model_module, "MODEL_PATH", tmp_path / "absent.joblib")
    response = client.post("/analyze", json=["bonjour"])
    assert response.status_code == 503
