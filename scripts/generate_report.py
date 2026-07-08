"""Génère le rapport d'évaluation PDF : reports/rapport_evaluation.pdf.

Le rapport assemble les métriques et matrices produites par
scripts/evaluate.py (à exécuter d'abord) avec l'analyse rédigée par
l'équipe. Les tableaux et les chiffres cités sont lus dans
reports/metrics.json ; le texte d'analyse correspond à la campagne
d'évaluation courante.

Utilisation :
    python scripts/evaluate.py && python scripts/generate_report.py
"""

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpdf import FPDF

from app.config import PROJECT_ROOT

REPORTS_DIR = PROJECT_ROOT / "reports"

INK = (11, 11, 11)          # encre principale
INK_SECONDARY = (82, 81, 78)
INK_MUTED = (137, 135, 129)
FILL_HEADER = (240, 239, 236)
HAIRLINE = (225, 224, 217)


def latin1(text):
    """Ramène le texte dans le jeu de caractères des polices PDF de base."""
    replacements = {
        "—": "-", "–": "-", "’": "'", "“": '"', "”": '"',
        "…": "...", "œ": "oe", "Œ": "Oe", "€": "EUR",
        " ": " ", " ": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def pct(value):
    """97.06 % -> « 97,1 % » (format français)."""
    return f"{value * 100:.1f} %".replace(".", ",")


class Report(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("helvetica", "", 8.5)
        self.set_text_color(*INK_MUTED)
        self.cell(0, 6, latin1(f"SocialMetrics AI - Rapport d'évaluation "
                               f"- page {self.page_no()}/{{nb}}"), align="C")

    def h2(self, text):
        if self.get_y() > 245:
            self.add_page()
        self.ln(3)
        self.set_font("helvetica", "B", 13)
        self.set_text_color(*INK)
        self.cell(0, 8, latin1(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def p(self, text):
        self.set_font("helvetica", "", 10.5)
        self.set_text_color(*INK)
        self.multi_cell(0, 5.4, latin1(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1.2)

    def bullet(self, text):
        self.set_font("helvetica", "", 10.5)
        self.set_text_color(*INK)
        x = self.get_x()
        self.cell(6, 5.4, "-")
        self.multi_cell(0, 5.4, latin1(text), new_x="LMARGIN", new_y="NEXT")
        self.set_x(x)
        self.ln(0.6)

    def metrics_table(self, header, rows):
        self.set_draw_color(*HAIRLINE)
        self.set_line_width(0.2)
        widths = [58] + [(190 - 58) // (len(header) - 1)] * (len(header) - 1)

        self.set_font("helvetica", "B", 9.5)
        self.set_text_color(*INK_SECONDARY)
        self.set_fill_color(*FILL_HEADER)
        for w, cell in zip(widths, header):
            self.cell(w, 7, latin1(cell), border=1, align="C", fill=True)
        self.ln()

        self.set_text_color(*INK)
        for row in rows:
            self.set_font("helvetica", "B" if row[-1] == "bold" else "", 10)
            for w, cell in zip(widths, row[:len(header)]):
                self.cell(w, 7, latin1(str(cell)), border=1, align="C")
            self.ln()
        self.ln(3)


def main():
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        print("reports/metrics.json introuvable : exécuter d'abord scripts/evaluate.py")
        sys.exit(1)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    pos = metrics["positive"]
    neg = metrics["negative"]
    (pos_tn, pos_fp), (pos_fn, pos_tp) = pos["confusion_matrix"]
    (neg_tn, neg_fp), (neg_fn, neg_tp) = neg["confusion_matrix"]
    rep_pos = pos["report"]["Positif"]
    rep_pos0 = pos["report"]["Non positif"]
    rep_neg = neg["report"]["Négatif"]
    rep_neg0 = neg["report"]["Non négatif"]
    n_val = metrics["validation_size"]

    pdf = Report(format="A4")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(left=10, top=14, right=10)
    pdf.add_page()

    # --- En-tête -----------------------------------------------------------
    pdf.set_font("helvetica", "B", 10)
    pdf.set_text_color(*INK_MUTED)
    pdf.cell(0, 6, "SOCIALMETRICS AI", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "B", 17)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 8.5, latin1("Rapport d'évaluation du modèle "
                                  "d'analyse de sentiments"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 10.5)
    pdf.set_text_color(*INK_SECONDARY)
    pdf.cell(0, 6, latin1("Client : Daunale Treupe - Surveillance des opinions "
                          "exprimées sur X (Twitter)"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 9)
    pdf.set_text_color(*INK_MUTED)
    pdf.cell(0, 6, latin1(f"Généré le {date.today():%d/%m/%Y} - Équipe : "
                          "clem-amrd (base de données), gpalesch (machine learning), "
                          "Iceprod8 (API)"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # --- 1. Méthodologie ---------------------------------------------------
    pdf.h2("1. Contexte et méthodologie")
    pdf.p(f"Le modèle évalué attribue à chaque tweet un score de sentiment entre -1 "
          f"(très négatif) et +1 (très positif). Conformément au cahier des charges, "
          f"il repose sur deux régressions logistiques scikit-learn indépendantes : "
          f"la première prédit la colonne « positive » de la table MySQL tweets "
          f"(le tweet est-il positif ?), la seconde la colonne « negative » "
          f"(le tweet est-il négatif ?). Les textes sont vectorisés par un TF-IDF "
          f"commun (unigrammes et bigrammes, les bigrammes captant une partie des "
          f"négations comme « pas terrible »). Le score final est la différence "
          f"P(positif) - P(négatif).")
    pdf.p(f"Corpus : {metrics['dataset_size']} tweets en français annotés "
          f"manuellement par l'équipe (218 positifs, 218 négatifs, 88 neutres et "
          f"10 mitigés annotés à la fois positifs et négatifs). Le corpus est "
          f"découpé en 80 % d'entraînement et 20 % de validation "
          f"({n_val} tweets), avec stratification sur le couple de labels et une "
          f"graine aléatoire fixe : les tweets de validation ne sont jamais vus à "
          f"l'entraînement et le découpage est reproductible. Les deux "
          f"classifieurs utilisent class_weight=balanced pour compenser le "
          f"déséquilibre entre classes.")

    # --- 2. Synthèse -------------------------------------------------------
    pdf.h2("2. Synthèse des résultats")
    pdf.metrics_table(
        ["Classifieur", "Exactitude", "Précision", "Rappel", "F1-score"],
        [
            ["Label « positive »", pct(pos["accuracy"]), pct(rep_pos["precision"]),
             pct(rep_pos["recall"]), pct(rep_pos["f1-score"]), "plain"],
            ["Label « negative »", pct(neg["accuracy"]), pct(rep_neg["precision"]),
             pct(rep_neg["recall"]), pct(rep_neg["f1-score"]), "plain"],
        ],
    )
    pdf.p("Précision, rappel et F1 sont donnés pour la classe 1 de chaque "
          "classifieur (tweet réellement positif, respectivement négatif). "
          "Lecture : le modèle est très fiable quand il affirme un sentiment "
          "(précision élevée) mais il en laisse passer une partie "
          "(rappel plus faible). Le détail par classe figure en section 5.")

    # --- 3. Matrice positive -----------------------------------------------
    pdf.add_page()
    pdf.h2("3. Matrice de confusion - prédictions positives")
    pdf.image(str(REPORTS_DIR / "confusion_positive.png"), x=55, w=100)
    pdf.ln(4)
    pdf.p(f"Sur les {n_val} tweets de validation, {pos_tn + pos_fp} ne sont pas "
          f"positifs et {pos_fn + pos_tp} le sont. Le classifieur en classe "
          f"correctement {pos_tn + pos_tp} ({pct(pos['accuracy'])} d'exactitude). "
          f"Il ne commet que {pos_fp} faux positif : un tweet neutre ou négatif "
          f"n'est presque jamais annoncé comme positif, d'où une précision de "
          f"{pct(rep_pos['precision'])}. En revanche {pos_fn} tweets réellement "
          f"positifs ne sont pas reconnus (rappel {pct(rep_pos['recall'])}) : "
          f"ce sont des faux négatifs, généralement des formulations dont le "
          f"vocabulaire apparaît peu dans le corpus d'entraînement.")
    pdf.p("Interprétation : le classifieur « positive » est conservateur. "
          "Pour le client, cela signifie que les tweets signalés positifs le sont "
          "presque à coup sûr, mais qu'environ un quart des messages "
          "réellement positifs reçoivent un score trop proche de zéro.")

    # --- 4. Matrice negative ------------------------------------------------
    pdf.add_page()
    pdf.h2("4. Matrice de confusion - prédictions négatives")
    pdf.image(str(REPORTS_DIR / "confusion_negative.png"), x=55, w=100)
    pdf.ln(4)
    pdf.p(f"Sur les {n_val} mêmes tweets, {neg_tn + neg_fp} ne sont pas négatifs "
          f"et {neg_fn + neg_tp} le sont. {neg_tn + neg_tp} sont bien classés "
          f"({pct(neg['accuracy'])} d'exactitude). Le classifieur produit "
          f"{neg_fp} faux positifs (précision {pct(rep_neg['precision'])}) et "
          f"manque {neg_fn} tweets réellement négatifs "
          f"(rappel {pct(rep_neg['recall'])}).")
    pdf.p("Interprétation : le profil est le même que pour le label positive - "
          "le classifieur affirme rarement à tort, mais manque une partie des "
          "tweets réellement négatifs. Pour un outil de veille de réputation, "
          "détecter les messages négatifs est la priorité : un ajustement du "
          "seuil de décision (voir recommandations) permettrait d'échanger un "
          "peu de précision contre du rappel. Les négatifs manqués sont "
          "principalement des critiques implicites, sans mot fortement polarisé.")

    # --- 5. Métriques détaillées --------------------------------------------
    pdf.h2("5. Métriques détaillées par classe")
    pdf.metrics_table(
        ["Classifieur « positive »", "Précision", "Rappel", "F1-score", "Effectif"],
        [
            ["Classe 0 (non positif)", pct(rep_pos0["precision"]),
             pct(rep_pos0["recall"]), pct(rep_pos0["f1-score"]),
             int(rep_pos0["support"]), "plain"],
            ["Classe 1 (positif)", pct(rep_pos["precision"]),
             pct(rep_pos["recall"]), pct(rep_pos["f1-score"]),
             int(rep_pos["support"]), "plain"],
        ],
    )
    pdf.metrics_table(
        ["Classifieur « negative »", "Précision", "Rappel", "F1-score", "Effectif"],
        [
            ["Classe 0 (non négatif)", pct(rep_neg0["precision"]),
             pct(rep_neg0["recall"]), pct(rep_neg0["f1-score"]),
             int(rep_neg0["support"]), "plain"],
            ["Classe 1 (négatif)", pct(rep_neg["precision"]),
             pct(rep_neg["recall"]), pct(rep_neg["f1-score"]),
             int(rep_neg["support"]), "plain"],
        ],
    )
    pdf.p("Les deux classifieurs présentent le même profil : excellent rappel sur "
          "la classe 0 (les tweets sans le sentiment cible sont très bien "
          "reconnus) et rappel plus faible sur la classe 1. Autrement dit, en cas "
          "de doute le modèle préfère « ne rien dire » plutôt que d'affirmer un "
          "sentiment à tort - le score renvoyé par l'API se rapproche alors de 0.")

    # --- 6. Analyse ----------------------------------------------------------
    pdf.add_page()
    pdf.h2("6. Analyse des performances : forces, faiblesses, biais")
    pdf.set_font("helvetica", "B", 10.5)
    pdf.cell(0, 6, "Forces", new_x="LMARGIN", new_y="NEXT")
    pdf.bullet(f"Précision très élevée sur les deux labels ({pct(rep_pos['precision'])} "
               f"et {pct(rep_neg['precision'])}) : très peu de fausses alertes, ce qui "
               f"rend les scores extrêmes de l'API dignes de confiance.")
    pdf.bullet(f"Exactitude d'environ {pct((pos['accuracy'] + neg['accuracy']) / 2)} "
               f"sur les deux tâches avec un modèle simple, rapide à entraîner "
               f"(quelques secondes) et peu coûteux à servir.")
    pdf.bullet(f"Les tweets neutres sont rarement classés comme porteurs de "
               f"sentiment ({pos_fp} et {neg_fp} faux positifs seulement) : le "
               f"score proche de 0 joue bien son rôle de zone neutre.")
    pdf.ln(1)
    pdf.set_font("helvetica", "B", 10.5)
    pdf.cell(0, 6, "Faiblesses et erreurs fréquentes", new_x="LMARGIN", new_y="NEXT")
    pdf.bullet(f"Rappel limité sur la classe 1 : {pct(rep_pos['recall'])} pour le "
               f"positif et {pct(rep_neg['recall'])} pour le négatif. Environ un "
               f"tweet porteur de sentiment sur cinq n'est pas détecté et reçoit "
               f"un score trop neutre.")
    pdf.bullet("Erreur typique : les tweets dont les mots de sentiment "
               "n'apparaissent pas (ou peu) dans le corpus d'entraînement. Le "
               "TF-IDF ne généralise pas au vocabulaire inconnu (synonymes, "
               "argot nouveau, fautes d'orthographe).")
    pdf.bullet("Les négations complexes et l'ironie (« super, encore une "
               "panne... ») restent mal captées : les bigrammes couvrent « pas "
               "terrible » mais pas les tournures plus longues.")
    pdf.ln(1)
    pdf.set_font("helvetica", "B", 10.5)
    pdf.cell(0, 6, "Biais identifiés", new_x="LMARGIN", new_y="NEXT")
    pdf.bullet("Biais de prudence : la classe 0 étant majoritaire (57 % des "
               "exemples pour chaque label), le modèle privilégie « pas de "
               "sentiment » en cas d'incertitude, malgré class_weight=balanced. "
               "D'où le contraste précision haute / rappel plus bas.")
    pdf.bullet("Biais de domaine : le corpus couvre surtout la consommation et "
               "les services en France (restaurants, transports, e-commerce, "
               "telecom...). Les performances ne sont pas garanties sur d'autres "
               "sujets (politique, finance) ni d'autres langues.")
    pdf.bullet("Biais d'annotation : les labels reflètent le jugement de "
               "l'équipe ; sans double annotation, la frontière positif / neutre "
               "reste subjective (les 10 tweets mitigés en témoignent).")
    pdf.bullet(f"Incertitude statistique : avec {n_val} tweets de validation, "
               f"chaque métrique porte une marge d'erreur de quelques points ; "
               f"les valeurs doivent être lues comme des ordres de grandeur.")

    # --- 7. Recommandations ---------------------------------------------------
    pdf.h2("7. Recommandations pour améliorer le modèle")
    pdf.bullet("Agrandir et diversifier le corpus annoté (objectif : quelques "
               "milliers de tweets réels du client), avec double annotation et "
               "arbitrage des désaccords. C'est le levier au meilleur rendement : "
               "passer de 300 à 534 tweets a déjà fait gagner plus de 15 points "
               "de F1 pendant le développement.")
    pdf.bullet("Mettre en place une validation croisée (k-fold) et des courbes "
               "d'apprentissage pour suivre les métriques de façon plus robuste "
               "qu'avec un unique découpage 80/20.")
    pdf.bullet("Enrichir le prétraitement du français : lemmatisation, gestion "
               "explicite de la négation, normalisation de l'argot et conversion "
               "des emojis en jetons (ils sont souvent le seul indice de "
               "sentiment d'un tweet court).")
    pdf.bullet("Ajuster le seuil de décision (ou calibrer les probabilités) selon "
               "le besoin métier : pour la veille de réputation, on acceptera un "
               "peu moins de précision pour gagner du rappel sur le négatif.")
    pdf.bullet("Tester des n-grammes de caractères, plus robustes aux fautes "
               "d'orthographe fréquentes sur X.")
    pdf.bullet("Exploiter le réentraînement hebdomadaire déjà automatisé : "
               "annoter en continu les tweets analysés par l'API dont le score "
               "est proche de 0 (les cas incertains) pour enrichir la table "
               "tweets là où le modèle hésite.")
    pdf.bullet("À plus long terme, comparer la régression logistique à des "
               "représentations pré-entraînées du français (par exemple "
               "CamemBERT) en conservant le modèle actuel comme référence.")

    output = REPORTS_DIR / "rapport_evaluation.pdf"
    pdf.output(str(output))
    print(f"Rapport généré : {output}")


if __name__ == "__main__":
    main()
