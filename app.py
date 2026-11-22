"""Streamlit-App: Störungsrisiko an deutschen Bahnhöfen in Abhängigkeit vom Wetter."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import features as F

BASIS = Path(__file__).parent
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
FARBEN = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

st.set_page_config(page_title="Bahn × Wetter", page_icon="🚆", layout="wide")


@st.cache_resource
def lade():
    info = json.loads((BASIS / "models" / "info.json").read_text(encoding="utf-8"))
    modell = joblib.load(BASIS / "models" / "app_modell.joblib")
    bahnhoefe = pd.read_csv(BASIS / "data" / "app" / "bahnhoefe.csv", dtype={"eva": str})
    halte = pd.read_csv(BASIS / "data" / "app" / "halte_typisch.csv", dtype={"eva": str})
    return info, modell, bahnhoefe, halte


info, modell, bahnhoefe, halte = lade()
SCHWELLE = info["schwelle"]


def eingabe(bahnhof, zuggruppe, wochentag, stunde, temperatur, niederschlag, wind, boe, schnee):
    b = bahnhoefe.loc[bahnhoefe["bahnhof"] == bahnhof].iloc[0]
    h = halte.query("eva == @b.eva and zuggruppe == @zuggruppe and tagesstunde == @stunde")["halte"]
    if h.empty:
        h = halte.query("zuggruppe == @zuggruppe")["halte"]
    return pd.DataFrame([{"temperatur_c": temperatur, "niederschlag_mm": niederschlag, "wind_ms": wind, "boe_ms": boe,
                          "schnee": float(schnee), "tagesstunde": stunde, "wochentag": wochentag,
                          "halte": max(float(h.median()), F.MIN_HALTE), "lat": b.lat, "lon": b.lon, "zuggruppe": zuggruppe}])


st.title("🚆 Bahn × Wetter")
st.caption("Wie wahrscheinlich ist eine Störung an einem Bahnhof – abhängig von Uhrzeit, Zuggruppe und Wetter?")
tab_prognose, tab_karte, tab_projekt = st.tabs(["Prognose", "Bahnhöfe & Cluster", "Über das Projekt"])

with tab_prognose:
    links, rechts = st.columns([1, 2])
    with links:
        namen = sorted(bahnhoefe["bahnhof"].dropna().unique())
        bahnhof = st.selectbox("Bahnhof", namen, index=0)
        zuggruppe = st.radio("Zuggruppe", F.ZUGGRUPPEN, index=1, horizontal=True)
        wochentag = WOCHENTAGE.index(st.selectbox("Wochentag", WOCHENTAGE, index=2))
        stunde = st.slider("Uhrzeit", 0, 23, 17, format="%d Uhr")
        st.divider()
        temperatur = st.slider("Temperatur (°C)", -20.0, 40.0, 20.0, 0.5)
        niederschlag = st.slider("Niederschlag (mm/h)", 0.0, 30.0, 0.0, 0.5)
        wind = st.slider("Wind (m/s)", 0.0, 25.0, 3.0, 0.5)
        boe = st.slider("Stärkste Böe (m/s)", 0.0, 40.0, 8.0, 0.5)
        schnee = st.checkbox("Schneefall")

    X = eingabe(bahnhof, zuggruppe, wochentag, stunde, temperatur, niederschlag, wind, boe, schnee)
    t0 = time.perf_counter()
    risiko = float(F.score(modell, X[F.merkmale()])[0])
    dauer_ms = 1000 * (time.perf_counter() - t0)

    with rechts:
        st.metric("Störungsrisiko in dieser Stunde", f"{risiko:.0%}")
        if risiko >= SCHWELLE:
            st.error(f"⚠️ Erhöhtes Risiko – über dem Warnschwellenwert von {SCHWELLE:.0%}.")
        else:
            st.success(f"✅ Unter dem Warnschwellenwert von {SCHWELLE:.0%}.")
        st.caption(f"Störung = mind. 30 % der Halte ≥ 6 min verspätet oder mind. 10 % ausgefallen · "
                   f"Modell: {info['modell']} · Antwortzeit {dauer_ms:.0f} ms")

        st.subheader("Kipp-Punkte")
        st.caption("Wie ändert sich das Risiko, wenn sich nur eine Wettergröße ändert und alles andere gleich bleibt?")
        groesse = st.radio("Wettergröße", ["Temperatur", "Böe", "Niederschlag"], horizontal=True)
        spalte, werte = {"Temperatur": ("temperatur_c", np.arange(-15, 40.5, 0.5)),
                         "Böe": ("boe_ms", np.arange(0, 40.5, 0.5)),
                         "Niederschlag": ("niederschlag_mm", np.arange(0, 30.5, 0.5))}[groesse]
        varianten = pd.concat([X] * len(werte), ignore_index=True).assign(**{spalte: werte})
        kurve = pd.DataFrame({groesse: werte, "Risiko (%)": 100 * F.score(modell, varianten[F.merkmale()]),
                              "Schwellenwert (%)": 100 * SCHWELLE}).set_index(groesse)
        st.line_chart(kurve, color=["#C44E52", "#8C8C8C"])

with tab_karte:
    st.subheader("Bahnhöfe nach Wetterempfindlichkeit (K-Means)")
    karte = bahnhoefe.dropna(subset=["lat", "lon", "cluster_name"]).copy()
    cluster = sorted(karte["cluster_name"].unique())
    karte["farbe"] = karte["cluster_name"].map(dict(zip(cluster, FARBEN * 3)))
    st.map(karte, latitude="lat", longitude="lon", color="farbe", size=2500)
    st.markdown("  ".join(f"<span style='color:{FARBEN[i % len(FARBEN)]}'>●</span> {c}" for i, c in enumerate(cluster)),
                unsafe_allow_html=True)
    profil = (karte.groupby("cluster_name")[["normal", "plus_hitze", "plus_sturm", "plus_regen", "plus_frost"]].mean() * 100)
    profil.columns = ["Störungsanteil normal (%)", "+ bei Hitze (Pp.)", "+ bei Sturm (Pp.)", "+ bei Starkregen (Pp.)",
                      "+ bei Frost (Pp.)"]
    profil["Bahnhöfe"] = karte["cluster_name"].value_counts()
    st.dataframe(profil.round(1), width="stretch")
    st.caption("Pp. = Prozentpunkte gegenüber normalem Wetter (5–25 °C, Böen < 15 m/s, kein Niederschlag).")

with tab_projekt:
    m = info["metriken"]
    st.markdown(f"""
**Fragestellung:** Lässt sich aus dem Wetter vorhersagen, ob in einer Stunde an einem Bahnhof eine Störung auftritt – und ab welchen Werten kippt die Pünktlichkeit?

**Zielgruppe:** Pendler, Verkehrsunternehmen (Disposition), Fahrgastverbände und Politik.

**Vorgehen:** QUA³CK-Prozessmodell. Zughalte der Deutschen Bahn wurden je Bahnhof, Stunde und Zuggruppe zusammengefasst und mit dem Wetter der nächstgelegenen DWD-Station verknüpft. Verglichen wurden Entscheidungsbaum, kNN, logistische Regression, lineare SVM und Random Forest; Bahnhöfe wurden mit K-Means gruppiert. Training auf den ersten 80 % des Zeitraums, Test auf den letzten 20 %.

**Finales Modell:** {info['modell']} – ROC-AUC {m['ROC-AUC']:.3f}, PR-AUC {m['PR-AUC']:.3f} auf dem Testzeitraum ({info['zeitraum_test'][0][:10]} bis {info['zeitraum_test'][1][:10]}).
""")
    st.dataframe(pd.DataFrame(info["kpi"]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(info["vergleich"]).set_index("Modell").round(3), width="stretch")
    st.markdown("""
**Grenzen:** Zusammenhänge, keine bewiesenen Ursachen · Wetter der nächstgelegenen Station statt am Bahnhof · Baustellen, Streiks und Folgeverspätungen sind nicht enthalten · Datenbasis rund ein Jahr.

**Datenquellen:** Deutsche Bahn über [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (CC BY 4.0) ·
Deutscher Wetterdienst, [Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/) ·
Bahnhofskoordinaten: [db-stations](https://github.com/derhuerst/db-stations) (CC BY 4.0, Deutsche Bahn)
""")
