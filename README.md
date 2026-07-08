# SocialMetrics AI — API d'analyse de sentiments

TP final — API Flask qui évalue le sentiment de tweets pour le client
**Daunale Treupe**. Chaque tweet reçoit un score entre **-1 (très négatif)** et
**+1 (très positif)**, calculé par deux régressions logistiques scikit-learn
entraînées sur les labels `positive` et `negative` de la table MySQL `tweets`
(score = P(positif) − P(négatif)).

Équipe : **clem-amrd** (base de données) · **gpalesch** (machine learning & rapport) · **Iceprod8** (API & documentation)

Le rapport d'évaluation (matrices de confusion, métriques, analyse) est dans
[`reports/rapport_evaluation.pdf`](reports/rapport_evaluation.pdf).

## Installation

Prérequis : Python 3.10+ et Docker (ou un MySQL 8 existant).

```bash
git clone https://github.com/Iceprod8/Projet-Algo.git
cd Projet-Algo
python -m venv venv && source venv/bin/activate   # Windows : venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                              # Windows : copy .env.example .env

docker compose up -d          # démarre MySQL et crée la table tweets
python scripts/seed_db.py     # charge les 534 tweets annotés (data/tweets_annotes.csv)
```

Sans Docker : créer la base avec `mysql -u root -p < db/schema.sql`
(ou `python scripts/init_db.py`) puis renseigner `.env`.

Un modèle déjà entraîné est fourni (`models/sentiment.joblib`).
Pour le réentraîner : `python scripts/train.py`.

## Utilisation de l'API

```bash
python run.py    # http://127.0.0.1:5000
```

### `POST /analyze`

Corps : un tableau JSON de chaînes (`string[]`), 500 tweets maximum.

```bash
curl -X POST http://127.0.0.1:5000/analyze \
     -H "Content-Type: application/json" \
     -d '["J'\''adore ce téléphone, il est génial !", "Service catastrophique, je suis très déçu.", "Le magasin ouvre à 9h demain."]'
```

```json
{
  "J'adore ce téléphone, il est génial !": 0.6464,
  "Service catastrophique, je suis très déçu.": -0.3755,
  "Le magasin ouvre à 9h demain.": -0.0848
}
```

En cas d'entrée invalide (liste vide, corps qui n'est pas une liste, élément
non textuel, JSON malformé...), l'API répond `400` avec un message explicite au
format `{"error": "..."}` — `404`/`405` pour les mauvaises routes ou méthodes,
`503` si le modèle n'est pas entraîné.

`GET /health` renvoie l'état du service (base de données, modèle, nombre de tweets).

## Réentraînement hebdomadaire

`python scripts/train.py` réentraîne le modèle sur toutes les données de la
table `tweets` ; l'API recharge automatiquement le nouveau modèle, sans
redémarrage. Pour l'automatiser chaque lundi à 03h00 :

- **Linux / macOS (cron)** : `crontab -e` puis coller la ligne de
  `scripts/crontab.example` (elle appelle `scripts/retrain.sh`, journal dans
  `logs/retrain.log`) ;
- **Windows** : `powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1`
  (crée la tâche planifiée `SocialMetrics_Retrain`).

## Évaluation

```bash
python scripts/evaluate.py         # matrices de confusion + reports/metrics.json
python scripts/generate_report.py  # regénère reports/rapport_evaluation.pdf
```

## Tests

```bash
python -m pytest    # 9 tests : contrat de l'API et gestion des erreurs
```
