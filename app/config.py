"""Configuration centralisée de l'application.

Les valeurs sont lues depuis les variables d'environnement, le fichier .env
de la racine du projet étant chargé automatiquement (voir .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Connexion MySQL (alignée par défaut sur docker-compose.yml)
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "127.0.0.1"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "database": os.getenv("DB_NAME", "socialmetrics"),
    "user": os.getenv("DB_USER", "sentiment"),
    "password": os.getenv("DB_PASSWORD", "sentiment123"),
    "charset": "utf8mb4",
}

# Emplacement du modèle entraîné (chemin relatif résolu depuis la racine)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/sentiment.joblib"))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = PROJECT_ROOT / MODEL_PATH

# Serveur Flask de développement
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "5000"))

# Paramètres partagés par l'entraînement et l'évaluation : la même graine
# garantit un découpage train/validation identique dans les deux scripts.
VALIDATION_SIZE = 0.2
RANDOM_SEED = 42
