# Erklärung zur Nutzung von KI-Werkzeugen

Das Projekt **Bahn × Wetter** wurde mithilfe von KI erstellt. Verwendet wurde **Claude (Anthropic)**, und zwar in allen Phasen des QUA³CK-Prozessmodells.

Alle Ergebnisse habe ich geprüft, mit den echten Daten ausgeführt und, wo nötig, angepasst. 

## Verwendete Datensätze

|Datensatz|Quelle|Verwendung|
|-|-|-|
|Deutsche Bahn Data|[piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data), Daten: Deutsche Bahn (CC BY 4.0)|Zughalte mit Verspätung und Ausfall → Zielvariable|
|DWD Climate Data Center|[opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/)|Stündliche Wettermessungen → Merkmale|
|db-stations|[github.com/derhuerst/db-stations](https://github.com/derhuerst/db-stations), Stationsdaten der DB (CC BY 4.0)|Koordinaten der Bahnhöfe für die Zuordnung zu Wetterstationen|



