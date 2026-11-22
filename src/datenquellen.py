"""
Datenbeschaffung und -verknüpfung für das Projekt "Bahn × Wetter".

Quellen
-------
1. Deutsche Bahn – Verspätungsdaten (piebro/deutsche-bahn-data, Hugging Face)
   Lizenz: CC BY 4.0, Deutsche Bahn
2. Deutscher Wetterdienst – stündliche Stationsmessungen (opendata.dwd.de, CDC)
   Lizenz: DWD-Nutzungsbedingungen (frei mit Quellenangabe)
3. Bahnhofskoordinaten (data/bahnhof_koordinaten.csv), erzeugt aus dem npm-Paket
   "db-stations" (Stationsdaten der DB, CC BY 4.0)

Die Funktionen sind so gebaut, dass alle Downloads in data/raw/ zwischengespeichert
werden. Ein zweiter Lauf lädt nichts erneut herunter.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konstanten
# ---------------------------------------------------------------------------

HF_REPO = "piebro/deutsche-bahn-data"
DWD_BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/"

# Welche DWD-Messgrößen wir nutzen und wie die Spalten im Projekt heißen sollen.
# Spalten, die hier nicht aufgeführt sind, werden trotzdem übernommen (mit Präfix),
# damit nichts verloren geht, falls der DWD Spalten ergänzt.
DWD_PARAMETER = {
    "air_temperature": {"code": "TU", "umbenennen": {"TT_TU": "temperatur_c", "RF_TU": "rel_feuchte_pct"}},
    "precipitation": {"code": "RR", "umbenennen": {"R1": "niederschlag_mm", "RS_IND": "niederschlag_ja", "WRTR": "niederschlagsform"}},
    "wind": {"code": "FF", "umbenennen": {"F": "wind_ms", "D": "windrichtung_grad"}},
    "extreme_wind": {"code": "FX", "umbenennen": {"FX_911": "boe_ms"}},
}

# Zuggattungen zu Gruppen zusammenfassen (Fern-, Regional-, S-Bahn-Verkehr)
FERNVERKEHR = ("ICE", "IC", "EC", "ECE", "EN", "NJ", "RJ", "RJX", "TGV", "FLX", "THA", "ES", "WB")
S_BAHN = ("S",)

_HTTP_TIMEOUT = 60


# ---------------------------------------------------------------------------
# HTTP mit einfachem Wiederholen (DWD-Server ist manchmal langsam)
# ---------------------------------------------------------------------------

def _http_get(url: str, versuche: int = 3) -> bytes:
    import requests

    letzter_fehler = None
    for i in range(versuche):
        try:
            r = requests.get(url, timeout=_HTTP_TIMEOUT)
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001 – Netzwerkfehler aller Art abfangen
            letzter_fehler = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"Download fehlgeschlagen: {url}") from letzter_fehler


def _cached_get(url: str, ziel: Path) -> bytes:
    """Lädt eine Datei einmal herunter und liest sie danach aus dem Cache."""
    if ziel.exists() and ziel.stat().st_size > 0:
        return ziel.read_bytes()
    ziel.parent.mkdir(parents=True, exist_ok=True)
    daten = _http_get(url)
    ziel.write_bytes(daten)
    return daten


# ---------------------------------------------------------------------------
# 1) Bahn-Daten
# ---------------------------------------------------------------------------

def lade_bahn_monate(monate: list[str], raw_dir: Path) -> list[Path]:
    """Lädt die monatlichen Parquet-Dateien (z. B. ["2025-01", "2025-07"])."""
    from huggingface_hub import hf_hub_download

    pfade = []
    for m in monate:
        pfad = hf_hub_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            filename=f"monthly_processed_data/data-{m}.parquet",
            local_dir=str(raw_dir / "bahn"),
        )
        pfade.append(Path(pfad))
    return pfade


def normalisiere_eva(eva: pd.Series) -> pd.Series:
    """EVA-Nummern einheitlich als 8-stelligen Text (mit führender Null)."""
    return eva.astype(str).str.strip().str.lstrip("0").str.zfill(8)


def lade_bahnhofskoordinaten(pfad: Path) -> pd.DataFrame:
    df = pd.read_csv(pfad, dtype={"eva": str})
    df["eva"] = normalisiere_eva(df["eva"])
    return df.drop_duplicates("eva")


# ---------------------------------------------------------------------------
# 2) DWD-Daten
# ---------------------------------------------------------------------------

def _verzeichnis_links(url: str) -> list[str]:
    html = _http_get(url).decode("latin-1")
    return re.findall(r'href="([^"?/][^"]*)"', html)


def dwd_stationsliste(parameter: str, raw_dir: Path) -> pd.DataFrame:
    """
    Liest die Stationsbeschreibung (…_Beschreibung_Stationen.txt) eines Parameters.
    Die Datei ist eine Tabelle mit fester Breite; Stationsnamen enthalten Leerzeichen,
    deshalb werden nur die ersten sechs Felder per split getrennt.
    """
    code = DWD_PARAMETER[parameter]["code"]
    datei = f"{code}_Stundenwerte_Beschreibung_Stationen.txt"
    url = f"{DWD_BASE}{parameter}/recent/{datei}"
    text = _cached_get(url, raw_dir / "dwd" / parameter / datei).decode("latin-1")

    zeilen = []
    for zeile in text.splitlines():
        teile = zeile.split(maxsplit=6)
        if len(teile) < 7 or not teile[0].isdigit():
            continue  # Kopfzeile und Trennlinie überspringen
        sid, von, bis, hoehe, breite, laenge, rest = teile
        name = re.split(r"\s{2,}", rest.strip())[0]
        zeilen.append((int(sid), von, bis, float(hoehe), float(breite), float(laenge), name))

    df = pd.DataFrame(zeilen, columns=["station_id", "von", "bis", "hoehe_m", "lat", "lon", "stationsname"])
    df["von"] = pd.to_datetime(df["von"], format="%Y%m%d")
    df["bis"] = pd.to_datetime(df["bis"], format="%Y%m%d")
    return df


def dwd_dateiindex(parameter: str) -> pd.DataFrame:
    """Welche ZIP-Dateien gibt es pro Station (recent und historical)?"""
    code = DWD_PARAMETER[parameter]["code"]
    eintraege = []
    for ordner in ("recent", "historical"):
        for link in _verzeichnis_links(f"{DWD_BASE}{parameter}/{ordner}/"):
            m_akt = re.fullmatch(rf"stundenwerte_{code}_(\d{{5}})_akt\.zip", link)
            m_hist = re.fullmatch(rf"stundenwerte_{code}_(\d{{5}})_(\d{{8}})_(\d{{8}})_hist\.zip", link)
            if m_akt:
                eintraege.append((int(m_akt.group(1)), ordner, link, pd.NaT, pd.NaT))
            elif m_hist:
                eintraege.append((int(m_hist.group(1)), ordner, link,
                                  pd.to_datetime(m_hist.group(2)), pd.to_datetime(m_hist.group(3))))
    return pd.DataFrame(eintraege, columns=["station_id", "ordner", "datei", "von", "bis"])


def haversine_km(lat1, lon1, lat2, lon2):
    """Entfernung auf der Erdkugel in km (vektorisiert, numpy)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def naechste_station(bahnhoefe: pd.DataFrame, stationen: pd.DataFrame, max_km: float) -> pd.DataFrame:
    """
    Ordnet jedem Bahnhof die nächstgelegene Wetterstation zu.
    Bahnhöfe ohne Station im Umkreis von max_km bekommen station_id = NaN.
    """
    d = haversine_km(bahnhoefe["lat"].to_numpy()[:, None], bahnhoefe["lon"].to_numpy()[:, None],
                     stationen["lat"].to_numpy()[None, :], stationen["lon"].to_numpy()[None, :])
    idx = d.argmin(axis=1)
    abstand = d[np.arange(len(bahnhoefe)), idx]
    out = bahnhoefe[["eva"]].copy()
    out["station_id"] = np.where(abstand <= max_km, stationen["station_id"].to_numpy()[idx], np.nan)
    out["abstand_km"] = abstand
    out["stationsname"] = np.where(abstand <= max_km, stationen["stationsname"].to_numpy()[idx], None)
    return out


def _lese_produktdatei(zip_bytes: bytes, parameter: str) -> pd.DataFrame:
    """Liest die produkt_*.txt aus einer DWD-ZIP-Datei und bereinigt sie."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = next(n for n in z.namelist() if n.startswith("produkt_"))
        df = pd.read_csv(z.open(name), sep=";", encoding="latin-1", skipinitialspace=True)

    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c == "eor" or c.startswith("QN")], errors="ignore")
    df = df.rename(columns={"STATIONS_ID": "station_id"})
    # DWD-Stundenwerte sind in UTC; Format JJJJMMTTHH (manchmal mit :MM)
    df["stunde_utc"] = pd.to_datetime(df["MESS_DATUM"].astype(str).str[:10], format="%Y%m%d%H")
    df = df.drop(columns=["MESS_DATUM"])

    werte = [c for c in df.columns if c not in ("station_id", "stunde_utc")]
    df[werte] = df[werte].apply(pd.to_numeric, errors="coerce").replace(-999, np.nan)
    umbenennen = DWD_PARAMETER[parameter]["umbenennen"]
    df = df.rename(columns={c: umbenennen.get(c, f"{parameter}_{c.lower()}") for c in werte})
    return df


def lade_dwd_stationsdaten(parameter: str, station_ids: list[int], dateiindex: pd.DataFrame,
                           start: pd.Timestamp, ende: pd.Timestamp, raw_dir: Path,
                           fortschritt: bool = True) -> pd.DataFrame:
    """
    Lädt für alle Stationen die passenden ZIP-Dateien (historisch + aktuell),
    schneidet auf den Zeitraum zu und entfernt Doppelungen an der Nahtstelle.
    """
    teile = []
    for n, sid in enumerate(sorted(set(station_ids)), 1):
        dateien = dateiindex[dateiindex["station_id"] == sid]
        # historische Dateien nur, wenn sie in den Zeitraum reichen
        dateien = dateien[(dateien["ordner"] == "recent") | (dateien["bis"] >= start)]
        for _, f in dateien.sort_values("ordner").iterrows():  # historical vor recent
            url = f"{DWD_BASE}{parameter}/{f['ordner']}/{f['datei']}"
            df = _lese_produktdatei(_cached_get(url, raw_dir / "dwd" / parameter / f["datei"]), parameter)
            teile.append(df[(df["stunde_utc"] >= start) & (df["stunde_utc"] <= ende)])
        if fortschritt and n % 25 == 0:
            print(f"  {parameter}: {n} Stationen verarbeitet")

    if not teile:
        return pd.DataFrame(columns=["station_id", "stunde_utc"])
    alle = pd.concat(teile, ignore_index=True)
    return alle.drop_duplicates(["station_id", "stunde_utc"], keep="first")


# ---------------------------------------------------------------------------
# 3) Verknüpfung in DuckDB
# ---------------------------------------------------------------------------

def bahn_sql_aggregation(parquet_pfade: list[Path], evas: list[str] | None = None) -> str:
    """
    SQL, das Millionen einzelner Zughalte zu einer Zeile pro
    Bahnhof × Stunde × Zuggruppe zusammenfasst.

    - Zeitbezug ist die GEPLANTE Zeit, weil ausgefallene Züge keine Ist-Zeit haben.
    - Bahn-Zeiten sind deutsche Ortszeit -> Umrechnung in UTC wie beim DWD.
    - "Verspätet" wie in der DB-Statistik: ab 6 Minuten.
    - evas: nur diese Bahnhöfe aggregieren (spart viel Arbeitsspeicher).
    """
    dateien = ", ".join(f"'{Path(p).as_posix()}'" for p in parquet_pfade)
    fern = ", ".join(f"'{t}'" for t in FERNVERKEHR)
    sbahn = ", ".join(f"'{t}'" for t in S_BAHN)
    filter_eva = ""
    if evas is not None:
        filter_eva = "WHERE lpad(ltrim(CAST(eva AS VARCHAR), '0'), 8, '0') IN (" + ", ".join(f"'{e}'" for e in evas) + ")"
    return f"""
    WITH halte AS (
        SELECT
            lpad(ltrim(CAST(eva AS VARCHAR), '0'), 8, '0')                       AS eva,
            CAST(coalesce(arrival_planned_time, departure_planned_time) AS TIMESTAMP) AS geplant_lokal,
            CASE WHEN train_type IN ({fern}) THEN 'Fernverkehr'
                 WHEN train_type IN ({sbahn}) THEN 'S-Bahn'
                 ELSE 'Regionalverkehr' END                                     AS zuggruppe,
            delay_in_min,
            coalesce(arrival_is_canceled, FALSE) OR coalesce(departure_is_canceled, FALSE) AS ausfall
        FROM read_parquet([{dateien}], union_by_name = true)
        {filter_eva}
    ),
    mit_utc AS (
        SELECT *,
            date_trunc('hour', timezone('UTC', timezone('Europe/Berlin', geplant_lokal))) AS stunde_utc,
            date_trunc('hour', geplant_lokal)                                        AS stunde_lokal
        FROM halte
        WHERE geplant_lokal IS NOT NULL
    )
    SELECT
        eva, stunde_utc, stunde_lokal, zuggruppe,
        count(*)                                                           AS halte,
        sum(CASE WHEN ausfall THEN 1 ELSE 0 END)                           AS ausfaelle,
        avg(CASE WHEN NOT ausfall THEN delay_in_min END)                   AS verspaetung_mittel_min,
        quantile_cont(CASE WHEN NOT ausfall THEN delay_in_min END, 0.9)    AS verspaetung_p90_min,
        avg(CASE WHEN NOT ausfall THEN (delay_in_min >= 6)::INT END)       AS anteil_verspaetet
    FROM mit_utc
    GROUP BY ALL
    """
