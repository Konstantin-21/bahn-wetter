# 🚆 Bahn × Wetter

**Wie stark hängt das Störungsrisiko an deutschen Bahnhöfen vom Wetter ab – und ab welcher Hitze, welchem Sturm oder Starkregen kippt die Pünktlichkeit?**

Data-Science-Projekt nach dem **QUA³CK-Prozessmodell** mit DB-Zughalten und stündlichen DWD-Wetterdaten.

🔗 **Live-App:** *https://bahn-wetter.streamlit.app*

## Ergebnisse

**Finales Modell:** Random Forest – ROC-AUC 0.786 auf dem Testzeitraum (2026-08-19 bis 2026-10-31)

| KPI | Beschreibung | Ziel | Ergebnis | erfüllt |
|---|---|---|---|---|
| K1 | ROC-AUC (Test) | ≥ 0,70 | 0.786 | ✅ |
| K2 | Recall beim Schwellenwert | ≥ 0,60 | 0.600 | ✅ |
| K3 | ΔROC-AUC mit − ohne Wetter (Random Forest) | ≥ 0,02 | -0.007 | ❌ |
| K4 | Inferenzzeit | < 500 ms | 32.097 | ✅ |
| – | besser als Baseline (ROC-AUC) | > Dummy | 0.786 | ✅ |

| Modell | ROC-AUC | PR-AUC | Inferenz (ms) |
|---|---|---|---|
| Random Forest ohne Wetter | 0.793 | 0.677 | 31.2 |
| Random Forest | 0.786 | 0.661 | 32.1 |
| Entscheidungsbaum | 0.767 | 0.638 | 3.1 |
| kNN | 0.740 | 0.605 | 5.4 |
| Lineare SVM | 0.718 | 0.581 | 4.6 |
| Logistische Regression | 0.718 | 0.582 | 4.1 |
| Dummy | 0.500 | 0.337 | 4.4 |

**Kernaussage:** Das Wetter der aktuellen Stunde verbessert die Vorhersage kaum (K3 nicht erfüllt) – die Pünktlichkeit hängt vor allem von Ort und Tageszeit ab.

## Vorgehen

| Phase | Notebook | Inhalt |
|---|---|---|
| **Q** – Question | `Q-Phase.ipynb` | Fragestellung, Zielvariable „Störungsstunde“, Zielgruppe, KPIs |
| **U** – Understanding | `U-Phase.ipynb` | Laden und Verknüpfen (DuckDB), EDA, Datenqualität, Imputation, Skalierung |
| **A³** – Algorithms | `A-Phase.ipynb` | Entscheidungsbaum, kNN, K-Means („Big 3“), log. Regression, SVM, Random Forest; Merkmalsvergleich mit/ohne Wetter; GridSearch; MLflow |
| **C** – Conclude | `C-Phase.ipynb` | Vergleich auf dem Testzeitraum, KPI-Prüfung, Schwellenwert, Kipp-Punkte |
| **K** – Knowledge | `K-Phase.ipynb` + `app.py` | App-Dateien, Portfolio-Zusammenfassung, Deployment |

## Ausführen

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements-notebooks.txt
jupyter notebook
```

Die Notebooks **der Reihe nach** ausführen: Q → U → A → C → K. Für einen ersten Test in der U-Phase `MONATE = ["2026-01"]` setzen.

MLflow-Oberfläche (im Projektordner): `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://127.0.0.1:5000

App lokal: `streamlit run app.py`

## Deployment

1. Repository auf GitHub hochladen (Rohdaten, MLflow-Datenbank und Zwischenmodelle schließt `.gitignore` aus).
2. Auf [share.streamlit.io](https://share.streamlit.io) → *Create app* → Repository und `app.py` wählen → *Deploy*.
   `requirements.txt` wird von der K-Phase mit exakten Versionen erzeugt, damit das Modell in der Cloud lädt.
3. Alternativ: `docker build -t bahn-wetter .` und `docker run -p 8501:8501 bahn-wetter`.

## Projektstruktur

```
app.py                      Streamlit-App
src/datenquellen.py         Download und Verknüpfung (DB, DWD)
src/features.py             Zielvariable, Merkmale, Vorverarbeitung (gemeinsam für Notebooks und App)
notebooks/                  Q-, U-, A-, C-, K-Phase
data/bahnhof_koordinaten.csv
data/app/                   kleine Tabellen für die App (von der K-Phase erzeugt)
models/app_modell.joblib    finales Modell, models/info.json Kennzahlen
```

## Datenquellen und Lizenzen

| Daten | Quelle | Lizenz |
|---|---|---|
| Zughalte, Verspätungen, Ausfälle | [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) | CC BY 4.0, Deutsche Bahn |
| Stündliche Wettermessungen | [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/) | DWD-Nutzungsbedingungen, Quelle: Deutscher Wetterdienst |
| Bahnhofskoordinaten | [db-stations](https://github.com/derhuerst/db-stations) | CC BY 4.0, Deutsche Bahn |

## Grenzen

Zusammenhänge, keine bewiesenen Ursachen · Wetter der nächstgelegenen Station statt am Bahnhof · Baustellen, Streiks und Folgeverspätungen nicht enthalten · Datenbasis rund ein Jahr.
