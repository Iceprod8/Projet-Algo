"""Remplit la table `tweets` avec le dataset annoté data/tweets_annotes.csv.

Utilisation :
    python scripts/seed_db.py            # insère uniquement si la table est vide
    python scripts/seed_db.py --reset    # vide la table puis réinsère tout

Le CSV contient trois colonnes : text, positive, negative (voir db/schema.sql
pour la signification des labels).
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import mysql.connector
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = ROOT / "data" / "tweets_annotes.csv"


def load_rows():
    """Lit le CSV et retourne une liste de tuples (text, positive, negative)."""
    with CSV_FILE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [(r["text"].strip(), int(r["positive"]), int(r["negative"])) for r in reader]
    if not rows:
        raise ValueError(f"Aucune ligne trouvée dans {CSV_FILE}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true",
                        help="vide la table tweets avant l'insertion")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "database": os.getenv("DB_NAME", "socialmetrics"),
        "user": os.getenv("DB_USER", "sentiment"),
        "password": os.getenv("DB_PASSWORD", "sentiment123"),
        "charset": "utf8mb4",
    }

    rows = load_rows()

    try:
        connection = mysql.connector.connect(**config)
    except mysql.connector.Error as exc:
        print(f"Connexion MySQL impossible : {exc}")
        print("Vérifier que la base tourne (docker compose up -d) et que "
              "scripts/init_db.py a été exécuté.")
        sys.exit(1)

    try:
        cursor = connection.cursor()

        if args.reset:
            cursor.execute("DELETE FROM tweets")
            print(f"Table vidée ({cursor.rowcount} lignes supprimées).")
        else:
            cursor.execute("SELECT COUNT(*) FROM tweets")
            (count,) = cursor.fetchone()
            if count:
                print(f"La table contient déjà {count} tweets, rien à faire "
                      "(utiliser --reset pour repartir de zéro).")
                return

        cursor.executemany(
            "INSERT INTO tweets (text, positive, negative) VALUES (%s, %s, %s)",
            rows,
        )
        connection.commit()

        positifs = sum(1 for _, p, n in rows if p and not n)
        negatifs = sum(1 for _, p, n in rows if n and not p)
        neutres = sum(1 for _, p, n in rows if not p and not n)
        mixtes = sum(1 for _, p, n in rows if p and n)
        print(f"{cursor.rowcount} tweets insérés : {positifs} positifs, "
              f"{negatifs} négatifs, {neutres} neutres, {mixtes} mitigés.")
        cursor.close()
    finally:
        connection.close()


if __name__ == "__main__":
    main()
