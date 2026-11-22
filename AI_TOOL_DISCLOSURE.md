# Erklärung zur Nutzung von KI-Werkzeugen

Dieses Dokument beschreibt, wo im Projekt **Bahn × Wetter** KI-Werkzeuge eingesetzt wurden. Die Gliederung folgt dem **QUA³CK-Prozessmodell**.

Alle durch KI erzeugten Ergebnisse (Code, Analysen, Texte, Folien) wurden von mir geprüft, mit den echten Daten ausgeführt und – wo nötig – angepasst. Die Verantwortung für das Projekt liegt bei mir.

*(Bitte vor der Abgabe prüfen und um weitere genutzte Werkzeuge ergänzen.)*

## Nutzung nach Phase

| Phase (QUA³CK) | KI-Werkzeug | Zweck | Beispiel |
| :--- | :--- | :--- | :--- |
| **Q** – Question | Claude (Anthropic, Claude Opus 5.5) | Analyse des Vorbildprojekts, Themenfindung, Recherche offener Datenquellen, Formulierung von Fragestellung, Zielvariable und KPIs | „Ich brauche eine Idee, wie ich zwei extrem große Datenquellen umsetzen kann.“ |
| **U** – Understanding | Claude | Code für Download und Verknüpfung (DuckDB, DWD-Stationszuordnung, Zeitzonen), EDA-Notebook, Imputationsvergleich, Speicheroptimierung nach Absturz des 12-Monats-Laufs | „Mach die U-Phase speichersparend, der Kernel stürzt ab.“ |
| **A** – Algorithm Selection | Claude | Auswahl und Implementierung von Entscheidungsbaum, kNN, K-Means, logistischer Regression, linearer SVM und Random Forest mit MLflow-Tracking | „Setze die Big 3 und die Modelle aus den Kursen um.“ |
| **A** – Adapting Features | Claude | Gemeinsames Merkmalsmodul `src/features.py` (log-Transformation, One-Hot-Kodierung), Vergleich mit und ohne Wetter | — |
| **A** – Adjusting Hyperparameters | Claude | `GridSearchCV` mit `TimeSeriesSplit` zur Vermeidung von Datenlecks | — |
| **C** – Conclude & Compare | Claude | Modellvergleich, KPI-Prüfung, Schwellenwertwahl, Kipp-Punkt-Analyse; Formulierung der Fazit-Texte aus den Ergebnissen | „Schreibe mir das Fazit mit meinen echten Zahlen.“ |
| **K** – Knowledge Transfer | Claude | Streamlit-App, README, Dockerfile, Anleitung zu GitHub und Streamlit Cloud, Präsentation und Handout für das Referat, dieses Dokument und `AGENTS.md` | „Führe mich Schritt für Schritt durch GitHub und Streamlit.“ |

## Eigene Arbeitsschritte

- Auswahl des Themas und Entscheidungen im Projektverlauf (z. B. KPI K3 bewusst nicht nachzubessern)
- Ausführen aller Notebooks mit den echten Daten (12 Monate, 178,6 Mio. Zughalte) und Prüfen der Ergebnisse
- Veröffentlichung auf GitHub und in der Streamlit Cloud
- *(ergänzen)*

## Verwendete Datensätze

| Datensatz | Quelle | Verwendung |
| :--- | :--- | :--- |
| Deutsche Bahn Data | [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data), Daten: Deutsche Bahn (CC BY 4.0) | Zughalte mit Verspätung und Ausfall → Zielvariable |
| DWD Climate Data Center | [opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/) | Stündliche Wettermessungen → Merkmale |
| db-stations | [github.com/derhuerst/db-stations](https://github.com/derhuerst/db-stations), Stationsdaten der DB (CC BY 4.0) | Koordinaten der Bahnhöfe für die Zuordnung zu Wetterstationen |
