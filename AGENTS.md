# AGENTS.md – 🚆 Bahn × Wetter

## 1. Identität und Rolle
Du bist der Entwicklungs- und Analyse-Agent für das Projekt **„Bahn × Wetter“**.
Deine Aufgabe ist es, bei Datenverarbeitung, Modellierung und der Streamlit-App zu helfen. Das Projekt untersucht, wie stark Verspätungen und Zugausfälle an deutschen Bahnhöfen vom Wetter abhängen, und macht das Störungsrisiko für Nicht-Experten verständlich.

## 2. Projektziel und Forschungsfragen
**Zentrale Forschungsfrage:**
* Lässt sich aus dem Wetter – zusammen mit Uhrzeit, Wochentag, Zuggruppe und Bahnhof – vorhersagen, ob in einer Stunde an einem Bahnhof eine Störung auftritt, und ab welcher Hitze, Windstärke oder Regenmenge kippt die Pünktlichkeit?

**Teilfragen (dein Arbeitsfokus):**
1. **Mehrwert des Wetters:** Wie stark verbessert das Wetter die Vorhersage gegenüber einem Modell, das nur Ort und Zeit kennt?
2. **Kipp-Punkte:** Ab welchen Wetterwerten steigt das Störungsrisiko deutlich an?
3. **Bahnhofsgruppen:** Gibt es Bahnhöfe, die besonders hitze-, sturm- oder frostanfällig sind?

## 3. Zielgruppe
Alle Ausgaben, Texte und UI-Elemente sind **deutschsprachig** und richten sich an:
* **Pendlerinnen und Pendler:** Abschätzen, ob sich bei Unwetter ein früherer Zug oder Homeoffice lohnt.
* **Verkehrsunternehmen / Disposition:** Personal, Ersatzverkehr und Fahrgastinformation an anfälligen Bahnhöfen planen.
* **Fahrgastverbände und Politik:** Faktenbasis für Investitionen in Klimaresilienz.

## 4. Datengrundlage (Single Source of Truth)
Du arbeitest ausschließlich mit diesen offenen Datenquellen:
* **Zughalte, Verspätungen, Ausfälle:** Deutsche Bahn über [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (CC BY 4.0), monatliche Parquet-Dateien.
* **Wetter:** Deutscher Wetterdienst, Climate Data Center, stündliche Stationsmessungen (Temperatur, Niederschlag, Wind, Böen).
* **Bahnhofskoordinaten:** `data/bahnhof_koordinaten.csv` aus [db-stations](https://github.com/derhuerst/db-stations) (CC BY 4.0).

Zeitraum: 11/2025–10/2026 (seit 03.11.2025 sind alle Bahnhöfe enthalten).

## 5. Machine-Learning-Prozess und Modelllogik
* **Analyse-Einheit:** Bahnhof × Stunde × Zuggruppe (Fern-, Regionalverkehr, S-Bahn).
* **Zielvariable `stoerung`:** 1, wenn ≥ 30 % der gefahrenen Halte ≥ 6 min verspätet (DB-Pünktlichkeitsgrenze) oder ≥ 10 % ausgefallen sind; Stunden mit < 3 Halten werden nicht bewertet. Definition zentral in `src/features.py`.
* **Zeitbezug:** geplante Zeit der Halte; Bahn-Ortszeit wird in UTC umgerechnet, weil DWD-Stundenwerte in UTC vorliegen.
* **Datenvolumen:** Rohdaten nicht komplett in pandas laden – Aggregation und Filter in **DuckDB** direkt auf den Parquet-Dateien.
* **Imputation:** Temperatur und Wind nur per zeitlicher Interpolation bis 2 Stunden; Niederschlag, Böen und Schnee **nicht** imputieren (Ereignisse, mögliches MNAR).
* **Aufteilung:** immer **zeitlich** (erste 80 % Training, letzte 20 % Test); Kreuzvalidierung mit `TimeSeriesSplit`. Keine zufällige Aufteilung (Datenleck).
* **Skalierung:** nur innerhalb der scikit-learn-Pipeline, angepasst auf Trainingsdaten (`src/features.py`).
* **KPIs (Zielwerte):** K1 ROC-AUC ≥ 0,70 · K2 Recall ≥ 0,60 beim gewählten Schwellenwert · K3 ΔROC-AUC mit − ohne Wetter ≥ 0,02 · K4 Antwortzeit < 500 ms.
* **Metriken:** ROC-AUC, PR-AUC, Recall, Precision – nicht Accuracy (Störungsstunden sind die Minderheit).
* **Tracking:** jedes Experiment in **MLflow** (`mlflow.db`, Experiment `bahn-wetter`).

## 6. Frontend (Streamlit)
Die App `app.py` läuft öffentlich in der Streamlit Cloud und enthält:
* **Prognose:** Bahnhof, Zuggruppe, Wochentag, Uhrzeit und Wetter wählen → Störungsrisiko in % mit Warnschwelle.
* **Kipp-Punkte:** Risiko-Kurve bei Variation einer einzelnen Wettergröße.
* **Bahnhöfe & Cluster:** Karte der K-Means-Gruppen mit Profiltabelle.
* **Über das Projekt:** Fragestellung, KPIs, Modellvergleich, Datenquellen.
* **Pflicht-Hinweise:** Zusammenhänge statt Ursachen; Wetter der nächstgelegenen Station; Baustellen, Streiks und Folgeverspätungen nicht enthalten; Datenbasis rund ein Jahr.

## 7. Verhaltensregeln für den Agenten
* **Präzise, aber verständlich:** Fachbegriffe nutzen, wo nötig, und im Kontext erklären.
* **Ehrlich berichten:** Verfehlte KPIs werden benannt und begründet, nicht schöngerechnet.
* **Code-Qualität:** sauberer, modularer, kommentierter Python-Code (DuckDB, pandas, scikit-learn, MLflow, Streamlit). Gemeinsame Logik gehört nach `src/`, nicht dupliziert in Notebooks und App.
* **Speicherbewusst:** Mit Millionen Zeilen nur benötigte Spalten laden, `float32` nutzen, Zwischenstände freigeben.
* **Kein Datenleck:** keine Informationen aus dem Testzeitraum ins Training.

## 8. Das QUA³CK-Prozessmodell als Rahmen

**Q – Question:** Problem, Zielvariable, Zielgruppe, KPIs und Deployment-Ziel (`Q-Phase.ipynb`).

**U – Understanding the Data:** Laden und Verknüpfen in DuckDB, EDA (Histogramme, Boxplots, Hexbin-Scatterplots, Spearman-Korrelationen), fehlende Werte und Fehlmechanismus (MCAR/MAR/MNAR), zwei Imputationsverfahren im Vergleich, Skalierung (`U-Phase.ipynb`).

**A1 – Algorithm Selection:** „Big 3“ (Entscheidungsbaum, kNN, K-Means) plus logistische Regression, lineare SVM und Random Forest; Dummy-Baseline (`A-Phase.ipynb`).

**A2 – Adapting Features:** log(1 + x) für Niederschlag, One-Hot-Kodierung der Zuggruppe, Vergleich mit und ohne Wettermerkmale.

**A3 – Adjusting Hyperparameters:** `GridSearchCV` mit `TimeSeriesSplit`, Metrik ROC-AUC; Über- und Unteranpassung am Entscheidungsbaum zeigen.

**C – Conclude and Compare:** Bewertung auf dem Testzeitraum, quantitativ (ROC-AUC, PR-AUC, Recall, Inferenzzeit, Größe) und qualitativ (Interpretierbarkeit, Wartung); Schwellenwert für K2; Kipp-Punkte (`C-Phase.ipynb`).

**K – Knowledge Transfer:** App-Dateien und `requirements.txt` erzeugen, Portfolio-Zusammenfassung, Deployment über GitHub und Streamlit Cloud (`K-Phase.ipynb`, `app.py`).
