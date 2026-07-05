"""Entraîne le modèle de sentiment sur la table `tweets` et le sauvegarde.

C'est ce script que le réentraînement hebdomadaire exécute via cron ou le
Planificateur de tâches Windows (voir scripts/crontab.example et
scripts/register_task.ps1) : à chaque passage, il repart des données les
plus récentes de la base.

Utilisation :
    python scripts/train.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Rend le paquet `app` importable quand le script est lancé directement.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from app.config import MODEL_PATH, RANDOM_SEED, VALIDATION_SIZE
from app.db import fetch_dataset
from app.model import SentimentModel

MIN_TWEETS = 50


def split_dataset(texts, y_pos, y_neg):
    """Découpage train/validation stratifié sur le couple (positive, negative)."""
    strata = [f"{p}{n}" for p, n in zip(y_pos, y_neg)]
    return train_test_split(
        texts,
        y_pos,
        y_neg,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=strata,
    )


def main():
    texts, y_pos, y_neg = fetch_dataset()
    print(f"{len(texts)} tweets chargés depuis la base.")
    if len(texts) < MIN_TWEETS:
        print(f"Au moins {MIN_TWEETS} tweets annotés sont nécessaires "
              "(voir scripts/seed_db.py).")
        sys.exit(1)

    (texts_train, texts_val,
     y_pos_train, y_pos_val,
     y_neg_train, y_neg_val) = split_dataset(texts, y_pos, y_neg)

    model = SentimentModel().fit(texts_train, y_pos_train, y_neg_train)

    pred_pos, pred_neg = model.predict_labels(texts_val)
    for name, y_true, y_pred in (("positive", y_pos_val, pred_pos),
                                 ("negative", y_neg_val, pred_neg)):
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        print(f"[{name}] précision={precision:.3f}  rappel={recall:.3f}  "
              f"f1={f1:.3f}  (validation : {len(y_true)} tweets)")

    model.save()
    print(f"Modèle sauvegardé dans {MODEL_PATH}")

    # Trace des réentraînements, pratique pour vérifier les passages du cron.
    history = MODEL_PATH.parent / "training_history.jsonl"
    entry = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_size": len(texts),
    }
    with history.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
