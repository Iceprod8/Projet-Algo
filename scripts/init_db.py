"""Crée la base de données et la table `tweets` à partir de db/schema.sql.

Utilisation :
    python scripts/init_db.py

Les identifiants de connexion proviennent du fichier .env à la racine du
projet (voir .env.example). L'utilisateur MySQL doit avoir les droits de
création sur la base cible — avec docker-compose.yml, l'utilisateur
`sentiment` les possède déjà.
"""

import os
import sys
from pathlib import Path

import mysql.connector
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = ROOT / "db" / "schema.sql"


def read_statements(path):
    """Découpe le fichier SQL en instructions exécutables.

    Les lignes de commentaires sont retirées avant le découpage sur `;`,
    pour qu'un point-virgule dans un commentaire ne casse pas une instruction.
    """
    lines = [l for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def main():
    load_dotenv(ROOT / ".env")
    config = {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.getenv("DB_USER", "sentiment"),
        "password": os.getenv("DB_PASSWORD", "sentiment123"),
    }

    try:
        connection = mysql.connector.connect(**config)
    except mysql.connector.Error as exc:
        print(f"Connexion MySQL impossible sur {config['host']}:{config['port']} : {exc}")
        print("Vérifier que le serveur tourne (docker compose up -d) et le fichier .env.")
        sys.exit(1)

    try:
        cursor = connection.cursor()
        for statement in read_statements(SCHEMA_FILE):
            cursor.execute(statement)
        connection.commit()
        cursor.close()
    finally:
        connection.close()

    print("Base `socialmetrics` et table `tweets` prêtes.")


if __name__ == "__main__":
    main()
