"""Accès à la base MySQL (table `tweets`)."""

import mysql.connector

from app.config import DB_CONFIG


def get_connection():
    """Ouvre une connexion MySQL à partir de la configuration."""
    return mysql.connector.connect(**DB_CONFIG)


def fetch_dataset():
    """Récupère tous les tweets annotés, du plus ancien au plus récent.

    Retourne trois listes alignées : textes, labels positifs, labels négatifs.
    """
    query = "SELECT text, positive, negative FROM tweets ORDER BY created_at, id"
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()
    finally:
        connection.close()

    texts = [row[0] for row in rows]
    y_positive = [int(row[1]) for row in rows]
    y_negative = [int(row[2]) for row in rows]
    return texts, y_positive, y_negative


def insert_tweets(rows):
    """Insère des tweets annotés. `rows` : itérable de (text, positive, negative)."""
    query = "INSERT INTO tweets (text, positive, negative) VALUES (%s, %s, %s)"
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.executemany(query, list(rows))
        connection.commit()
        inserted = cursor.rowcount
        cursor.close()
    finally:
        connection.close()
    return inserted


def count_tweets():
    """Nombre de tweets annotés en base."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT COUNT(*) FROM tweets")
        (count,) = cursor.fetchone()
        cursor.close()
    finally:
        connection.close()
    return int(count)
