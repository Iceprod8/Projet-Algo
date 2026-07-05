"""Modèle d'analyse de sentiments.

Deux régressions logistiques scikit-learn indépendantes, comme demandé :
- l'une entraînée sur la colonne `positive` (le tweet est-il positif ?) ;
- l'autre entraînée sur la colonne `negative` (le tweet est-il négatif ?).
Les textes sont vectorisés par un TF-IDF commun (unigrammes + bigrammes,
les bigrammes aidant à capter les négations comme « pas terrible »).

Le score final d'un tweet est P(positif) - P(négatif), donc borné dans
[-1, 1] : -1 très négatif, 0 neutre ou incertain, +1 très positif.
"""

import datetime as dt
import os
import tempfile
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.config import MODEL_PATH


class SentimentModel:
    # C = 10 : une régularisation plus faible que celle par défaut écrase moins
    # les probabilités. Le F1 de validation est identique mais les scores de
    # l'API deviennent plus francs (un tweet clairement négatif descend vers
    # -0,5 au lieu de stagner vers -0,1).
    def __init__(self):
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        self.clf_positive = LogisticRegression(max_iter=1000, C=10.0,
                                               class_weight="balanced")
        self.clf_negative = LogisticRegression(max_iter=1000, C=10.0,
                                               class_weight="balanced")
        self.trained_at = None

    def fit(self, texts, y_positive, y_negative):
        if len(set(y_positive)) < 2 or len(set(y_negative)) < 2:
            raise ValueError(
                "Chaque label (positive, negative) doit contenir des 0 et des 1 "
                "pour entraîner les régressions logistiques."
            )
        X = self.vectorizer.fit_transform(texts)
        self.clf_positive.fit(X, y_positive)
        self.clf_negative.fit(X, y_negative)
        self.trained_at = dt.datetime.now(dt.timezone.utc)
        return self

    @staticmethod
    def _proba_of_one(clf, X):
        """Probabilité de la classe 1 pour chaque échantillon."""
        index = list(clf.classes_).index(1)
        return clf.predict_proba(X)[:, index]

    def predict_scores(self, texts):
        """Score de sentiment dans [-1, 1] pour chaque texte."""
        X = self.vectorizer.transform(texts)
        p_pos = self._proba_of_one(self.clf_positive, X)
        p_neg = self._proba_of_one(self.clf_negative, X)
        return [float(p - n) for p, n in zip(p_pos, p_neg)]

    def predict_labels(self, texts):
        """Prédictions binaires (positive, negative), utilisées pour l'évaluation."""
        X = self.vectorizer.transform(texts)
        return self.clf_positive.predict(X), self.clf_negative.predict(X)

    def save(self, path=None):
        """Sauvegarde atomique : l'API ne verra jamais un fichier à moitié écrit."""
        path = Path(path) if path else MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(fd)
        joblib.dump(self, tmp_name)
        os.replace(tmp_name, path)

    @staticmethod
    def load(path=None):
        path = Path(path) if path else MODEL_PATH
        return joblib.load(path)


# --- Rechargement à chaud pour l'API ---------------------------------------
# L'API garde le modèle en mémoire et le recharge automatiquement quand le
# fichier a été remplacé, par exemple après le réentraînement hebdomadaire :
# pas besoin de redémarrer le serveur.
_cache = {"model": None, "mtime": None}


def get_model():
    mtime = MODEL_PATH.stat().st_mtime  # FileNotFoundError si le modèle est absent
    if _cache["model"] is None or _cache["mtime"] != mtime:
        _cache["model"] = SentimentModel.load(MODEL_PATH)
        _cache["mtime"] = mtime
    return _cache["model"]
