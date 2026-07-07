"""Évalue le modèle sauvegardé sur le jeu de validation et génère :

- reports/confusion_positive.png : matrice de confusion du classifieur `positive`
- reports/confusion_negative.png : matrice de confusion du classifieur `negative`
- reports/metrics.json : précision, rappel, F1 et effectifs, par classe

Le découpage train/validation est identique à celui de scripts/train.py
(même graine RANDOM_SEED) : les matrices reflètent donc les performances du
modèle courant sur des tweets jamais vus à l'entraînement.

Utilisation :
    python scripts/evaluate.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Rend le paquet `app` importable quand le script est lancé directement.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # génération de fichiers, pas d'affichage à l'écran

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.config import PROJECT_ROOT
from app.model import SentimentModel
from scripts.train import split_dataset
from app.db import fetch_dataset

REPORTS_DIR = PROJECT_ROOT / "reports"

# Rampe séquentielle bleue (clair = proche de zéro, foncé = effectif élevé)
# et encres du gabarit graphique du projet.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"


def plot_confusion(matrix, class_names, title, subtitle, output_path):
    """Trace une matrice de confusion annotée (effectif + part de la ligne)."""
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    matrix = np.asarray(matrix)
    row_totals = matrix.sum(axis=1, keepdims=True)
    norm_max = matrix.max() if matrix.max() else 1

    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200, layout="constrained")
    fig.patch.set_facecolor("white")
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=norm_max)

    for i in range(2):          # i : ligne de la matrice (classe réelle)
        for j in range(2):      # j : colonne (classe prédite)
            value = matrix[i, j]
            share = value / row_totals[i, 0] if row_totals[i, 0] else 0
            color = "white" if value / norm_max > 0.55 else INK_PRIMARY
            ax.text(j, i - 0.04, f"{value}", ha="center", va="center",
                    fontsize=17, fontweight="bold", color=color)
            ax.text(j, i + 0.14, f"{share:.0%} de la ligne", ha="center",
                    va="center", fontsize=8.5, color=color)

    # Séparateurs blancs entre les cellules.
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)

    ax.set_xticks([0, 1], class_names, fontsize=10, color=INK_SECONDARY)
    ax.set_yticks([0, 1], class_names, fontsize=10, color=INK_SECONDARY,
                  rotation=90, va="center")
    ax.set_xlabel("Classe prédite", fontsize=10.5, color=INK_SECONDARY, labelpad=8)
    ax.set_ylabel("Classe réelle", fontsize=10.5, color=INK_SECONDARY, labelpad=8)
    ax.tick_params(length=0, which="both")
    for spine in ax.spines.values():
        spine.set_color((0.043, 0.043, 0.043, 0.10))  # liseré discret

    ax.set_title(subtitle, fontsize=9, color=INK_MUTED, pad=12)
    fig.suptitle(title, fontsize=12, fontweight="bold", color=INK_PRIMARY)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)


def main():
    model = SentimentModel.load()
    texts, y_pos, y_neg = fetch_dataset()
    (_, texts_val, _, y_pos_val, _, y_neg_val) = split_dataset(texts, y_pos, y_neg)

    pred_pos, pred_neg = model.predict_labels(texts_val)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_size": len(texts),
        "validation_size": len(texts_val),
    }

    jobs = (
        ("positive", y_pos_val, pred_pos, ("Non positif", "Positif")),
        ("negative", y_neg_val, pred_neg, ("Non négatif", "Négatif")),
    )
    for name, y_true, y_pred, class_names in jobs:
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        report = classification_report(
            y_true, y_pred, labels=[0, 1], target_names=class_names,
            output_dict=True, zero_division=0,
        )
        metrics[name] = {
            "confusion_matrix": matrix.tolist(),  # [[VN, FP], [FN, VP]]
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "report": report,
        }

        output = REPORTS_DIR / f"confusion_{name}.png"
        plot_confusion(
            matrix, class_names,
            title=f"Matrice de confusion - label « {name} »",
            subtitle=f"Jeu de validation : {len(y_true)} tweets jamais vus à l'entraînement",
            output_path=output,
        )
        print(f"[{name}] matrice : {matrix.tolist()}  "
              f"exactitude={metrics[name]['accuracy']:.3f}  -> {output.name}")

    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    print(f"Métriques écrites dans {metrics_path}")


if __name__ == "__main__":
    main()
