"""
Logique du formulaire de prévision : aucun code Streamlit ici, pour pouvoir la tester seule.

Principe : le modèle ne prend pas une ligne, il prend un historique. Les variables dérivées (valeurs passées,
moyennes glissantes, tendances) sont recalculées à partir de :
  la cible sur les S+1 derniers pas de temps, S = 24 en horaire, 7 en journalier ;
  les autres mesures sur les 4 derniers pas de temps ;
  la direction du vent, si le modèle l'utilise, au dernier pas de temps seulement.
Le formulaire demande exactement cela. Tout est obligatoire : aucune prévision tant qu'un champ est vide.

Le tableau reconstitué passe ensuite par predict_dataframe, donc par le même nettoyage et les mêmes variables
que l'entraînement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from air_quality_pipeline import COMPASS, SEASON, DataValidationError, column_kind
from model_store import list_shared_models, supabase_is_configured
from predict_hgb import predict_dataframe

MODEL_DIR = Path(__file__).resolve().parent / "models"
EXOG_STEPS = 4          # t, t-1, t-2, t-3 suffisent pour valeur passée, moyenne sur 3 pas et tendance

# Aide pour les colonnes connues : (description, unité). Les autres sont décrites d'après leur famille.
COLUMN_HELP = {
    # jeu UCI italien
    "co_gt": ("Monoxyde de carbone, mesure de référence", "mg/m³"),
    "c6h6_gt": ("Benzène, mesure de référence", "µg/m³"),
    "nox_gt": ("Oxydes d'azote NOx, mesure de référence", "ppb"),
    "no2_gt": ("Dioxyde d'azote, mesure de référence", "µg/m³"),
    "nmhc_gt": ("Hydrocarbures non méthaniques, mesure de référence", "µg/m³"),
    "pt08_s1_co": ("Capteur à oxyde d'étain, réponse brute liée au CO", "signal"),
    "pt08_s2_nmhc": ("Capteur au titane, réponse brute liée aux hydrocarbures", "signal"),
    "pt08_s3_nox": ("Capteur à oxyde de tungstène, réponse brute liée aux NOx", "signal"),
    "pt08_s4_no2": ("Capteur à oxyde de tungstène, réponse brute liée au NO2", "signal"),
    "pt08_s5_o3": ("Capteur à oxyde d'indium, réponse brute liée à l'ozone", "signal"),
    "temperature": ("Température de l'air", "°C"),
    "relative_humidity": ("Humidité relative", "%"),
    "absolute_humidity": ("Humidité absolue", "g/m³"),
    # jeu de Pékin et jeux voisins
    "pm2_5": ("Particules fines PM2.5", "µg/m³"), "pm25": ("Particules fines PM2.5", "µg/m³"),
    "pm10": ("Particules PM10", "µg/m³"), "so2": ("Dioxyde de soufre", "µg/m³"),
    "no2": ("Dioxyde d'azote", "µg/m³"), "o3": ("Ozone", "µg/m³"), "co": ("Monoxyde de carbone", "µg/m³"),
    "nh3": ("Ammoniac", "µg/m³"), "benzene": ("Benzène", "µg/m³"), "aqi": ("Indice de qualité de l'air", "indice"),
    "pres": ("Pression atmosphérique", "hPa"), "dewp": ("Point de rosée", "°C"), "rain": ("Précipitations", "mm"),
    "wspm": ("Vitesse du vent", "m/s"), "wd": ("Direction du vent", "degrés ou lettres"),
}
KIND_HELP = {
    "pollutant": "Concentration ou signal de capteur", "temperature": "Température", "humidity": "Humidité",
    "pressure": "Pression", "wind_speed": "Vitesse du vent", "wind_direction": "Direction du vent",
    "rain": "Précipitations", "other": "Mesure",
}


# ----------------------------------------------------------------------------------------------
# Modèles disponibles
# ----------------------------------------------------------------------------------------------
def list_models(model_dir=MODEL_DIR) -> dict:
    """Catalogue partagé Supabase, ou modèles locaux en développement."""
    if supabase_is_configured():
        return list_shared_models()

    out = {}
    for js in sorted(Path(model_dir).glob("*.json")):
        if js.with_suffix(".joblib").exists():
            try:
                out[js.stem] = json.loads(js.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
    return out


# ----------------------------------------------------------------------------------------------
# Structure des champs
# ----------------------------------------------------------------------------------------------
def angle_sources(meta: dict) -> list:
    return list(meta.get("cleaning_report", {}).get("angle_columns", []))


def input_plan(meta: dict) -> dict:
    """Ce que le formulaire doit demander, déduit du modèle enregistré."""
    freq = meta["freq"]
    dyn = [c for c in meta["exog"] if not c.endswith(("_sin", "_cos"))]
    return {"freq": freq, "target": meta["target"], "target_steps": SEASON[freq] + 1, "exog": dyn,
            "exog_steps": EXOG_STEPS, "angles": angle_sources(meta)}


def step_labels(n: int, freq: str) -> list:
    unit = "h" if freq == "h" else "j"
    return [f"t-{n - 1 - i} {unit}" if i < n - 1 else "t (dernière mesure)" for i in range(n)]


def column_help(col: str) -> tuple:
    if col in COLUMN_HELP:
        return COLUMN_HELP[col]
    return (KIND_HELP.get(column_kind(col), "Mesure"), "unité du fichier d'entraînement")


def empty_tables(meta: dict):
    p = plan = input_plan(meta)
    target_df = pd.DataFrame({p["target"]: [np.nan] * p["target_steps"]},
                             index=step_labels(p["target_steps"], p["freq"]), dtype=float)
    exog_df = pd.DataFrame({c: [np.nan] * p["exog_steps"] for c in p["exog"]},
                           index=step_labels(p["exog_steps"], p["freq"]), dtype=float)
    return target_df, exog_df


def example_tables(meta: dict):
    """Tableaux remplis avec les moyennes vues à l'entraînement, pour essayer le formulaire."""
    t, e = empty_tables(meta)
    rng = meta["feature_ranges"]
    for c in t.columns:
        t[c] = round(rng[c]["mean"], 3)
    for c in e.columns:
        e[c] = round(rng[c]["mean"], 3)
    return t, e


def describe_inputs(meta: dict) -> pd.DataFrame:
    """Une ligne par champ du formulaire, pour la page d'explication."""
    p = input_plan(meta)
    rng = meta["feature_ranges"]
    rows = []

    def add(col, role, steps, src=None):
        desc, unit = column_help(col)
        r = rng.get(col)
        rows.append({
            "champ": col, "rôle": role, "description": desc, "unité": unit,
            "valeurs à fournir": steps,
            "plage vue à l'entraînement": f"{r['p01']:.3g} à {r['p99']:.3g}" if r else "texte ou degrés",
            "extrêmes vus": f"{r['min']:.3g} à {r['max']:.3g}" if r else "",
        })

    unit_word = "heures" if p["freq"] == "h" else "jours"
    add(p["target"], "valeur à prévoir, historique", f"{p['target_steps']} derniers pas, soit {p['target_steps']} {unit_word}")
    for c in p["exog"]:
        add(c, "mesure associée", f"{p['exog_steps']} derniers pas")
    for a in p["angles"]:
        add(a, "direction du vent", "dernier pas seulement")
    return pd.DataFrame(rows)


def describe_features(meta: dict) -> pd.DataFrame:
    """Les variables que le modèle calcule lui-même, regroupées par famille."""
    groups = {"valeurs passées": "_lag", "moyennes et maxima glissants": "_roll", "tendances": "_diff1"}
    feats = meta["features"]
    rows, used = [], set()
    for label, key in groups.items():
        sel = [f for f in feats if key in f]
        used.update(sel)
        rows.append({"famille": label, "nombre": len(sel), "exemples": ", ".join(sel[:3])})
    cal = [f for f in feats if f in ("hour", "dayofweek", "is_weekend", "is_rush_hour", "hour_sin", "hour_cos",
                                      "dow_sin", "dow_cos", "month_sin", "month_cos")]
    used.update(cal)
    rows.append({"famille": "calendrier, déduit de la date et de l'heure", "nombre": len(cal), "exemples": ", ".join(cal[:3])})
    rest = [f for f in feats if f not in used]
    rows.append({"famille": "valeurs actuelles saisies", "nombre": len(rest), "exemples": ", ".join(rest[:3])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Validation : tout doit être rempli
# ----------------------------------------------------------------------------------------------
def _cells(df: pd.DataFrame):
    for col in df.columns:
        for label, v in df[col].items():
            yield col, label, v


def _impossible(col: str, v: float) -> str | None:
    kind = column_kind(col)
    if kind == "humidity" and not 0 <= v <= 100:
        return "l'humidité doit être entre 0 et 100"
    if kind == "temperature" and not -90 <= v <= 70:
        return "température hors de -90 à 70 °C"
    if kind in ("pollutant", "wind_speed", "rain", "pressure") and v < 0:
        return "valeur négative impossible"
    return None


def _angle_ok(value) -> bool:
    s = str(value).strip().upper()
    if s in COMPASS:
        return True
    try:
        return 0 <= float(s.replace(",", ".")) <= 360
    except ValueError:
        return False


def validate_form(meta: dict, last_ts, target_df: pd.DataFrame, exog_df: pd.DataFrame, angles: dict):
    """Renvoie (erreurs, avertissements). Aucune prévision tant qu'il reste une erreur."""
    p = input_plan(meta)
    errors, warnings = [], []
    if last_ts is None or pd.isna(pd.Timestamp(last_ts)):
        errors.append("La date et l'heure de la dernière mesure sont obligatoires.")

    ranges = meta["feature_ranges"]
    for name, df in ((p["target"], target_df), ("mesures associées", exog_df)):
        empty = {}
        for col, label, v in _cells(df):
            try:
                x = float(v)
                if np.isnan(x):
                    raise ValueError
            except (TypeError, ValueError):
                empty.setdefault(col, []).append(label)
                continue
            bad = _impossible(col, x)
            if bad:
                errors.append(f"{col} à {label} : {bad} ({x:g}).")
            r = ranges.get(col)
            if r and not (r["min"] <= x <= r["max"]):
                warnings.append(f"{col} à {label} vaut {x:g}, hors de ce que le modèle a vu ({r['min']:.3g} à {r['max']:.3g}).")
        for col, labels in empty.items():
            shown = ", ".join(labels[:6]) + ("…" if len(labels) > 6 else "")
            errors.append(f"{col} : {len(labels)} valeur(s) à remplir ({shown}).")

    for a in p["angles"]:
        v = angles.get(a)
        if v is None or str(v).strip() == "":
            errors.append(f"{a} : champ à remplir.")
        elif not _angle_ok(v):
            errors.append(f"{a} : « {v} » n'est ni un angle de 0 à 360 ni une direction comme N, NE, SW.")
    if len(warnings) > 8:
        warnings = warnings[:8] + [f"… et {len(warnings) - 8} autre(s) valeur(s) hors plage."]
    return errors, warnings


# ----------------------------------------------------------------------------------------------
# Du formulaire à la prévision
# ----------------------------------------------------------------------------------------------
def build_raw(meta: dict, last_ts, target_df, exog_df, angles) -> pd.DataFrame:
    """Reconstitue un tableau comme un fichier : une ligne par pas de temps, les mesures associées
    seulement sur les derniers pas. Les lignes plus anciennes servent juste à la cible."""
    p = input_plan(meta)
    n = p["target_steps"]
    step = pd.Timedelta(hours=1) if p["freq"] == "h" else pd.Timedelta(days=1)
    last = pd.Timestamp(last_ts).floor("h" if p["freq"] == "h" else "D")
    ts = [last - step * (n - 1 - i) for i in range(n)]
    raw = pd.DataFrame({"timestamp": ts, p["target"]: target_df[p["target"]].astype(float).to_numpy()})
    for c in p["exog"]:
        col = np.full(n, np.nan)
        col[-p["exog_steps"]:] = exog_df[c].astype(float).to_numpy()
        raw[c] = col
    for a in p["angles"]:
        col = [None] * n
        col[-1] = str(angles[a]).strip()
        raw[a] = pd.Series(col, dtype=object)
    return raw


def predict_from_form(model, meta: dict, last_ts, target_df, exog_df, angles, coverage=0.90) -> dict:
    errors, warnings = validate_form(meta, last_ts, target_df, exog_df, angles)
    if errors:
        raise DataValidationError(" | ".join(errors))
    raw = build_raw(meta, last_ts, target_df, exog_df, angles)
    result, report = predict_dataframe(raw, model, meta, coverage=coverage)
    last = result.iloc[-1]
    if not bool(last["prevu"]):
        raise DataValidationError("La prévision n'a pas pu être calculée avec ces valeurs.")
    return {
        "heure_prevue": last["target_timestamp"], "prediction": float(last["prediction"]),
        "bas": float(last["bas"]), "haut": float(last["haut"]), "valeur_actuelle": float(last["valeur_actuelle"]),
        "couverture": coverage, "demi_largeur": report["half_width"],
        "historique": result.set_index("timestamp")["valeur_actuelle"], "avertissements": warnings,
    }
