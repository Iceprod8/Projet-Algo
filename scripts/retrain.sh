#!/usr/bin/env bash
# Réentraînement hebdomadaire du modèle, lancé par cron (voir crontab.example).
# La sortie est journalisée dans logs/retrain.log.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p logs

# Utilise le venv du projet s'il existe, sinon le python du système.
PYTHON="$PROJECT_DIR/venv/bin/python"
[ -x "$PYTHON" ] || PYTHON="$(command -v python3 || command -v python)"

{
    echo "=== Réentraînement du $(date '+%Y-%m-%d %H:%M:%S') ==="
    "$PYTHON" scripts/train.py
} >> logs/retrain.log 2>&1
