"""
Gemeinsame Definitionen für A³-, C-, K-Phase und die Streamlit-App:
Zielvariable, Merkmale und Vorverarbeitung. So rechnen Notebooks und App garantiert gleich.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---- Zielvariable (siehe Q-Phase) ------------------------------------------
SCHWELLE_VERSPAETET = 0.30   # mind. 30 % der gefahrenen Halte ≥ 6 min verspätet …
SCHWELLE_AUSFALL = 0.10      # … oder mind. 10 % der Halte ausgefallen
MIN_HALTE = 3                # Bahnhof-Stunden mit weniger Halten sind zu zufällig
ZIEL = "stoerung"


def ziel(df):
    """1 = Störungsstunde, 0 = normale Stunde."""
    return ((df["anteil_verspaetet"].fillna(0) >= SCHWELLE_VERSPAETET)
            | (df["ausfallquote"] >= SCHWELLE_AUSFALL)).astype(int)


# ---- Merkmale ----------------------------------------------------------------
WETTER = ["temperatur_c", "niederschlag_mm", "wind_ms", "boe_ms", "schnee"]
KONTEXT_NUM = ["tagesstunde", "wochentag", "halte", "lat", "lon"]
KATEGORIAL = ["zuggruppe"]
ZUGGRUPPEN = ["Fernverkehr", "Regionalverkehr", "S-Bahn"]


def merkmale(mit_wetter=True):
    return (WETTER if mit_wetter else []) + KONTEXT_NUM + KATEGORIAL


def vorverarbeitung(mit_wetter=True, skalieren=True):
    """
    Niederschlag ist stark rechtsschief -> log1p (siehe U-Phase, Aufgabe 4).
    Skalierung nur für abstandsbasierte Verfahren (kNN, SVM, log. Regression);
    Bäume brauchen sie nicht. Der Scaler wird in der Pipeline nur auf den
    Trainingsdaten angepasst -> kein Datenleck.
    """
    skal = StandardScaler() if skalieren else "passthrough"
    num = [c for c in KONTEXT_NUM + (WETTER if mit_wetter else []) if c != "niederschlag_mm"]
    teile = [("num", skal, num),
             ("kat", OneHotEncoder(categories=[ZUGGRUPPEN], handle_unknown="ignore"), KATEGORIAL)]
    if mit_wetter:
        log_niederschlag = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                     ("skal", StandardScaler() if skalieren else "passthrough")])
        teile.insert(1, ("niederschlag", log_niederschlag, ["niederschlag_mm"]))
    return ColumnTransformer(teile)


def pipeline(modell, mit_wetter=True, skalieren=True):
    return Pipeline([("vorverarbeitung", vorverarbeitung(mit_wetter, skalieren)), ("modell", modell)])


def score(modell, X):
    """Wahrscheinlichkeit bzw. Entscheidungswert für die Klasse 'Störung' (für ROC-AUC)."""
    if hasattr(modell, "predict_proba"):
        return modell.predict_proba(X)[:, 1]
    return modell.decision_function(X)
