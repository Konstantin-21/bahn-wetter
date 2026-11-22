# 🚆 Bahn × Wetter

**Wie stark hängt das Störungsrisiko an deutschen Bahnhöfen vom Wetter ab – und ab welcher Hitze, welchem Sturm oder Starkregen kippt die Pünktlichkeit?**

Data-Science-Projekt nach dem **QUA³CK-Prozessmodell** mit DB-Zughalten und stündlichen DWD-Wetterdaten.

🔗 **Live-App:** *(Link zur Streamlit Cloud hier eintragen)*

## Ergebnisse

*(Nach dem Durchlauf aus `notebooks/K-Phase.ipynb` übernehmen: Portfolio-Zusammenfassung und KPI-Tabelle.)*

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
