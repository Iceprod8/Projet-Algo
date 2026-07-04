-- Schéma de la base SocialMetrics.
-- Exécution manuelle :  mysql -u root -p < db/schema.sql
-- ou via le script :    python scripts/init_db.py
-- (avec Docker Compose, ce fichier est exécuté automatiquement au premier
--  démarrage du conteneur.)

CREATE DATABASE IF NOT EXISTS socialmetrics
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE socialmetrics;

-- Tweets annotés servant de dataset d'entraînement au modèle.
--   positive = 1 si le tweet est jugé positif, 0 sinon
--   negative = 1 si le tweet est jugé négatif, 0 sinon
-- Un tweet neutre a positive = 0 et negative = 0 ; un tweet mitigé
-- (« le film était superbe mais la salle était sale ») peut avoir les deux à 1.
-- created_at permet au réentraînement hebdomadaire de travailler sur les
-- données les plus récentes.
CREATE TABLE IF NOT EXISTS tweets (
    id         INT UNSIGNED NOT NULL AUTO_INCREMENT,
    text       TEXT         NOT NULL,
    positive   TINYINT(1)   NOT NULL DEFAULT 0,
    negative   TINYINT(1)   NOT NULL DEFAULT 0,
    created_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;
