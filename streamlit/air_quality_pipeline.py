"""
Nettoyage général et variables dérivées pour prévoir un polluant au pas de temps suivant.

Ce module ne suppose aucun nom de colonne. Il détecte tout seul :
  la date, en une colonne, en deux colonnes date et heure, ou en année, mois, jour, heure ;
  la zone ou la station quand il y en a plusieurs ;
  les colonnes numériques, y compris les codes de valeur manquante, les virgules décimales, les NA ;
  la direction du vent écrite en lettres, transformée en angle ;
  le pas de temps, horaire ou journalier.
Tu choisis seulement le polluant à prévoir, ou il propose le plus probable.

Il est partagé par train_hgb.py et predict_hgb.py : entraînement et prédiction passent exactement
par les mêmes étapes. Les contrôles propres à ton application restent à ajouter dans Streamlit.
Chaque appel renvoie un rapport avec une liste "warnings" prête à afficher.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------------------------
TARGET_COL = "target_next"            # valeur du polluant au pas de temps suivant
MISSING_CODES = (-200, -999, -9999)   # codes de donnée manquante courants
DROP_THRESHOLD = 0.50                 # à l'entraînement, colonne écartée si plus de 50 % de manquants
MAX_EXOG = 14                         # nombre maximal de colonnes explicatives autres que la cible
MAX_MISSING_SHARE = 0.30              # une ligne est prévue si moins de 30 % de ses variables manquent
SEASON = {"h": 24, "D": 7}            # cycle de référence : 24 h pour l'horaire, 7 jours pour le journalier
MAX_GAP = {"h": 3, "D": 2}            # trous interpolés, en pas de temps
MIN_TRAIN_ROWS = {"h": 300, "D": 120}
RUSH_HOURS = [7, 8, 9, 17, 18, 19, 20]

RENAME = {"t": "temperature", "temp": "temperature", "rh": "relative_humidity", "ah": "absolute_humidity"}
TIME_NAMES = ("timestamp", "datetime", "date_time", "datetime_utc", "date_utc", "utc", "local",
              "from_date", "fromdate", "start", "date_local", "time_stamp")
ZONE_NAMES = ("zone", "station", "site", "city", "ville", "location", "area", "region",
              "station_id", "stationid", "station_name", "monitoring_station")
INDEX_NAMES = ("no", "id", "index", "idx", "row", "row_id", "rownum", "unnamed_0", "unnamed")
PRIORITY_TARGETS = ("pm2_5", "pm25", "pm10", "no2", "no2_gt", "o3", "co", "co_gt", "so2", "c6h6", "c6h6_gt",
                    "nox", "nox_gt", "no")
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "nd"}
COMPASS = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
           "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}
NON_FEATURES = ["timestamp", "target_timestamp", TARGET_COL, "imputed_count",
                "predictable", "is_model_ready"]

_UNIT_RE = re.compile(r"\((?:[^)]*[/µ°%³²][^)]*|\s*(?:ug|mg|ppm|ppb|ppbv|ugm3)\s*)\)", re.I)


class DataValidationError(ValueError):
    """Le jeu de données ne permet pas de continuer. Le message est écrit pour être affiché tel quel."""


# ----------------------------------------------------------------------------------------------
# Noms et types de colonnes
# ----------------------------------------------------------------------------------------------
def to_snake(name) -> str:
    text = unicodedata.normalize("NFKD", _UNIT_RE.sub("", str(name))).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9a-z]+", "_", text.lower()).strip("_")


def column_kind(name: str) -> str:
    """Famille probable d'une colonne, d'après son nom. Sert aux bornes de plausibilité et aux suggestions."""
    n = name
    if re.search(r"(^|_)(wd|wdir|wind_dir\w*|cbwd)(_|$)", n):
        return "wind_direction"
    if re.search(r"(^|_)(wspm|ws|wspd|wind_speed|windspeed)(_|$)", n):
        return "wind_speed"
    if re.search(r"(^|_)(rain|precip\w*|prec)(_|$)", n):
        return "rain"
    if re.search(r"(^|_)(pres|press|pressure)(_|$)", n):
        return "pressure"
    if "absolute" in n:
        return "other"
    if re.search(r"(^|_)(rh|humi|humidity|humidite|relative_humidity|humidite_relative)(_|$)", n):
        return "humidity"
    if re.search(r"(^|_)(temp|temperature|dewp|dew_point)(_|$)", n):
        return "temperature"
    if re.search(r"(^|_)(pm\d+(_\d+)?|co|no2|no|nox|o3|so2|nh3|c6h6|benzene|nmhc|ozone|aqi)(_|$)", n):
        return "pollutant"
    return "other"


def _nonneg(kind: str) -> bool:
    return kind in ("pollutant", "wind_speed", "rain", "pressure")


def _to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip()
    t = t.mask(t.str.lower().isin(NULL_TOKENS))
    return pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce")


def _non_null_text(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip()
    return s.notna() & ~t.str.lower().isin(NULL_TOKENS)


# ----------------------------------------------------------------------------------------------
# Lecture
# ----------------------------------------------------------------------------------------------
def load_raw(source) -> pd.DataFrame:
    """Lit un CSV, un Parquet ou un Excel, depuis un chemin ou un fichier envoyé par Streamlit.
    Le CSV est lu en texte : séparateur détecté, virgule décimale gérée plus loin."""
    name = str(getattr(source, "name", source)).lower()
    try:
        if name.endswith(".parquet"):
            return pd.read_parquet(source)
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(source)
        raw = pd.read_csv(source, sep=None, engine="python", dtype=str)
    except Exception as exc:
        raise DataValidationError(f"Lecture du fichier impossible : {exc}") from exc
    return raw.dropna(axis=1, how="all").dropna(how="all")


# ----------------------------------------------------------------------------------------------
# Horodatage
# ----------------------------------------------------------------------------------------------
def _step_share(ts: pd.Series) -> float:
    steps = ts.dropna().sort_values().diff().dropna()
    if not len(steps):
        return 0.0
    return float((steps == steps.mode().iloc[0]).mean())


def _parse_single(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce")
    opts = [pd.to_datetime(s, errors="coerce", dayfirst=d) for d in (False, True)]
    return max(opts, key=lambda t: (_step_share(t), int(t.notna().sum())))


def _find_timestamp(df: pd.DataFrame):
    """Renvoie (horodatages, colonnes utilisées, description). Lève une erreur claire si rien n'est trouvé."""
    cols = set(df.columns)

    single = next((c for c in TIME_NAMES if c in cols), None)
    if single is not None:
        ts = _parse_single(df[single])
        if ts.notna().mean() > 0.9:
            return ts, [single], f"colonne {single}"

    if {"date", "time"} <= cols:
        d = df["date"].astype(str).str.strip().str.split(" ").str[0]
        t = df["time"].astype(str).str.strip().str.replace(".", ":", regex=False)
        t = t.where(t.str.count(":") >= 2, t + ":00")
        best, best_score = None, (-1.0, -1)
        for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y"):
            cand = pd.to_datetime(d + " " + t, format=fmt + " %H:%M:%S", errors="coerce")
            score = (_step_share(cand), int(cand.notna().sum()))
            if cand.notna().sum() >= 2 and score > best_score:
                best, best_score = cand, score
        if best is not None:
            return best, ["date", "time"], "colonnes date et time"

    if {"year", "month", "day"} <= cols:
        parts = {k: pd.to_numeric(df[k], errors="coerce") for k in ("year", "month", "day")}
        used = ["year", "month", "day"]
        for k in ("hour", "minute"):
            if k in cols:
                parts[k] = pd.to_numeric(df[k], errors="coerce")
                used.append(k)
        ts = pd.to_datetime(pd.DataFrame(parts), errors="coerce")
        if ts.notna().mean() > 0.9:
            return ts, used, "colonnes année, mois, jour" + (", heure" if "hour" in used else "")

    if "date" in cols:                        # date seule, par exemple des données journalières
        ts = _parse_single(df["date"])
        if ts.notna().mean() > 0.9:
            return ts, ["date"], "colonne date"

    # Dernier recours : n'importe quelle colonne texte qui se lit comme une date
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().astype(str).head(300)
            if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > 0.95 \
                    and _to_numeric(sample).notna().mean() < 0.5:
                ts = _parse_single(df[c])
                if ts.notna().mean() > 0.9:
                    return ts, [c], f"colonne {c}"

    raise DataValidationError(
        "Aucune colonne de date reconnue. Attendu : une colonne de date et heure, deux colonnes date et heure, "
        "ou des colonnes année, mois, jour, heure.")


# ----------------------------------------------------------------------------------------------
# Trous
# ----------------------------------------------------------------------------------------------
def interpolate_short_gaps(s: pd.Series, max_gap: int):
    """Interpole linéairement uniquement les trous internes de longueur <= max_gap."""
    is_na = s.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    gap_len = is_na.groupby(run_id).transform("sum")
    interpolated = s.interpolate(method="linear", limit_area="inside")
    mask = is_na & (gap_len <= max_gap) & interpolated.notna()
    out = s.copy()
    out[mask] = interpolated[mask]
    return out, mask


def longest_gap(s: pd.Series) -> int:
    is_na = s.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    runs = is_na.groupby(run_id).sum()
    return int(runs.max()) if len(runs) else 0


# ----------------------------------------------------------------------------------------------
# Étape 1 : lecture comprise, jusqu'à un tableau horodaté de colonnes numériques
# ----------------------------------------------------------------------------------------------
def _clean_names(df: pd.DataFrame, column_map: dict | None) -> pd.DataFrame:
    names, seen = [], set()
    for i, c in enumerate(df.columns):
        n = RENAME.get(to_snake(c), to_snake(c)) or f"col_{i}"
        base, k = n, 2
        while n in seen:
            n, k = f"{base}_{k}", k + 1
        seen.add(n)
        names.append(n)
    out = df.copy()
    out.columns = names
    if column_map:
        mapping = {to_snake(k): v for k, v in column_map.items()}
        out = out.rename(columns=mapping)
    return out


def _find_zone_column(df: pd.DataFrame):
    for n in ZONE_NAMES:
        if n in df.columns and not pd.api.types.is_float_dtype(df[n]):
            return n
    return None


def _typed_frame(raw: pd.DataFrame, *, zone=None, column_map=None, missing_codes=MISSING_CODES, strict_zone=True):
    """Horodatage plus colonnes numériques propres. Rien n'est encore interpolé ni décalé."""
    rep = {"warnings": []}
    warn = rep["warnings"].append
    df = _clean_names(raw, column_map)
    df = df.dropna(axis=1, how="all")
    rep["rows_in"] = len(df)
    rep["columns_in"] = list(df.columns)

    # Zone ou station : une seule à la fois, sinon les retards mélangeraient des zones
    zcol = _find_zone_column(df)
    rep["zone_column"], rep["zones"], rep["zone"], rep["needs_zone"] = zcol, [], None, False
    if zcol is not None:
        zones = [str(z) for z in df[zcol].dropna().astype(str).str.strip().unique()]
        rep["zones"] = zones
        if zone is not None:
            match = [z for z in zones if z.lower() == str(zone).strip().lower()]
            if not match:
                raise DataValidationError(f"Zone '{zone}' introuvable. Zones disponibles : {', '.join(zones[:15])}.")
            df = df[df[zcol].astype(str).str.strip() == match[0]]
            rep["zone"] = match[0]
        elif len(zones) > 1:
            rep["needs_zone"] = True
            if strict_zone:
                raise DataValidationError(
                    f"Plusieurs zones dans la colonne '{zcol}' ({', '.join(zones[:8])}"
                    f"{'…' if len(zones) > 8 else ''}). Choisis-en une.")
            rep["zone"] = zones[0]
            df = df[df[zcol].astype(str).str.strip() == zones[0]]
        elif zones:
            rep["zone"] = zones[0]
        df = df.drop(columns=[zcol])
    elif zone is not None:
        raise DataValidationError(f"Zone '{zone}' demandée mais aucune colonne de zone détectée dans le fichier.")

    # Horodatage
    ts, used, how = _find_timestamp(df)
    rep["time_source"] = how
    rep["invalid_timestamps"] = int(ts.isna().sum())
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    if "hour" in used and pd.to_numeric(df["hour"], errors="coerce").max() == 24:
        warn("La colonne hour va jusqu'à 24 : vérifie si les heures sont notées de 1 à 24.")
    df = df.drop(columns=used)
    df["timestamp"] = ts
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        raise DataValidationError("Aucun horodatage valide.")

    # Typage des colonnes
    numeric, ignored, angle_src, index_cols = {}, [], [], []
    for c in df.columns:
        if c == "timestamp":
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            ignored.append(c)
            continue
        num = _to_numeric(s)
        nn = _non_null_text(s)
        share = float(num[nn].notna().mean()) if nn.any() else 0.0
        if share >= 0.8:
            numeric[c] = num
        elif nn.any():
            up = s[nn].astype(str).str.strip().str.upper()
            if up.isin(COMPASS).mean() >= 0.7:
                deg = s.astype(str).str.strip().str.upper().map(COMPASS)
                numeric[f"{c}_sin"], numeric[f"{c}_cos"] = np.sin(np.deg2rad(deg)), np.cos(np.deg2rad(deg))
                angle_src.append(c)
            else:
                ignored.append(c)

    # Colonnes qui ne sont qu'un numéro de ligne
    for c in list(numeric):
        s = numeric[c].dropna()
        if (c in INDEX_NAMES or c.startswith("unnamed")) and len(s) > 10 and (s % 1 == 0).all() \
                and float((s.diff().dropna() == 1).mean()) > 0.95:
            numeric.pop(c)
            index_cols.append(c)

    # Direction du vent numérique : angle plutôt que nombre
    for c in list(numeric):
        if column_kind(c) == "wind_direction" and not c.endswith(("_sin", "_cos")):
            deg = numeric.pop(c)
            if deg.dropna().between(0, 360).all():
                numeric[f"{c}_sin"], numeric[f"{c}_cos"] = np.sin(np.deg2rad(deg)), np.cos(np.deg2rad(deg))
                angle_src.append(c)
            else:
                ignored.append(c)

    # Codes manquants et valeurs impossibles
    code_count, out_of_range = {}, {}
    for c, s in numeric.items():
        coded = s.isin(missing_codes)
        if coded.any():
            code_count[c] = int(coded.sum())
        s = s.mask(coded)
        kind = column_kind(c)
        if c.endswith(("_sin", "_cos")):
            bad = pd.Series(False, index=s.index)
        elif kind == "humidity":
            bad = (s < 0) | (s > 100)
        elif kind == "temperature":
            bad = (s < -90) | (s > 70)
        elif _nonneg(kind):
            bad = s < 0
        else:
            bad = pd.Series(False, index=s.index)
        if bad.any():
            out_of_range[c] = int(bad.sum())
        numeric[c] = s.mask(bad)
    rep["missing_code_cells"], rep["out_of_range_cells"] = code_count, out_of_range
    rep["ignored_columns"], rep["angle_columns"], rep["index_columns"] = ignored, angle_src, index_cols
    if out_of_range:
        warn(f"Valeurs impossibles mises en manquant : {out_of_range}.")
    if ignored:
        warn(f"Colonnes ignorées, ni numériques ni date : {ignored}.")

    out = pd.concat([df[["timestamp"]], pd.DataFrame(numeric, index=df.index)], axis=1)
    # Beaucoup de doublons d'horodatage : le fichier mélange sans doute plusieurs stations
    dup_share = float(out["timestamp"].duplicated().mean())
    rep["duplicate_share"] = dup_share
    if dup_share > 0.30 and zcol is None:
        raise DataValidationError(
            f"{dup_share:.0%} des horodatages sont en double : le fichier mélange probablement plusieurs stations "
            "ou zones sans colonne pour les distinguer. Sépare-les avant l'envoi.")
    return out, rep


def suggest_target(columns, missing_rate) -> str | None:
    ok = [c for c in columns if missing_rate.get(c, 1.0) < 0.5]
    for p in PRIORITY_TARGETS:
        if p in ok:
            return p
    pol = [c for c in ok if column_kind(c) == "pollutant" and not c.startswith("pt08")]
    return pol[0] if pol else None


def inspect_dataset(raw: pd.DataFrame, *, zone=None, column_map=None) -> dict:
    """Aperçu pour l'interface : ce qui a été reconnu et ce qu'il faut choisir. Ne lève pas pour une zone à choisir."""
    try:
        frame, rep = _typed_frame(raw, zone=zone, column_map=column_map, strict_zone=False)
    except DataValidationError as exc:
        return {"ok": False, "error": str(exc)}
    cols = [c for c in frame.columns if c != "timestamp"]
    miss = frame[cols].isna().mean().to_dict()
    ts = frame["timestamp"].drop_duplicates().sort_values()
    step = ts.diff().median() if len(ts) > 1 else pd.NaT
    return {
        "ok": True, "time_source": rep["time_source"], "zone_column": rep["zone_column"], "zones": rep["zones"],
        "needs_zone": rep["needs_zone"], "zone_used": rep["zone"], "median_step": str(step),
        "period": (str(ts.iloc[0]), str(ts.iloc[-1])), "rows": len(frame),
        "numeric_columns": {c: {"kind": column_kind(c), "missing_pct": round(miss[c] * 100, 1)} for c in cols},
        "suggested_target": suggest_target(cols, miss),
        "target_candidates": [c for c in cols if column_kind(c) == "pollutant" and miss[c] < 0.5],
        "ignored_columns": rep["ignored_columns"], "warnings": rep["warnings"],
    }


# ----------------------------------------------------------------------------------------------
# Étape 2 : nettoyage complet
# ----------------------------------------------------------------------------------------------
def clean_raw_data(raw: pd.DataFrame, *, target=None, zone=None, column_map=None, missing_codes=MISSING_CODES,
                   drop_threshold=None, window_rows=None, keep_columns=None, feature_columns=None, freq=None):
    """Renvoie (tableau nettoyé sur une grille régulière, rapport).

    target         : colonne à prévoir. None = la plus probable, avec un avertissement.
    keep_columns   : en prédiction, les colonnes que le modèle attend.
    feature_columns: à l'entraînement, mesures explicatives choisies par l'utilisateur.
    freq           : en prédiction, le pas de temps du modèle, "h" ou "D".
    drop_threshold : à l'entraînement, écarte les colonnes explicatives trop manquantes.
    """
    frame, rep = _typed_frame(raw, zone=zone, column_map=column_map, missing_codes=missing_codes)
    warn = rep["warnings"].append
    cols = [c for c in frame.columns if c != "timestamp"]
    if not cols:
        raise DataValidationError("Aucune colonne numérique trouvée.")

    # Pas de temps
    frame = frame.sort_values("timestamp")
    steps = frame["timestamp"].drop_duplicates().diff().dropna()
    step = steps.median() if len(steps) else pd.Timedelta(hours=1)
    hours = step / pd.Timedelta(hours=1)
    rep["median_step_hours"] = float(hours)
    if hours < 0.9:
        fr, how = "h", "resample"
    elif hours <= 1.1:
        fr, how = "h", "keep"
    elif 22 <= hours <= 26:
        fr, how = "D", "keep"
    else:
        raise DataValidationError(
            f"Pas de temps médian de {step} : seuls les pas horaires ou journaliers sont pris en charge.")
    if freq is not None and fr != freq:
        raise DataValidationError(
            f"Le modèle travaille au pas {'horaire' if freq == 'h' else 'journalier'}, "
            f"le fichier est au pas {'horaire' if fr == 'h' else 'journalier'}.")
    rep["freq"] = fr
    frame["timestamp"] = frame["timestamp"].dt.floor("h" if fr == "h" else "D")
    if how == "resample":
        frame = frame.groupby("timestamp", as_index=False).mean()
        warn(f"Données plus fines que l'heure ({int(hours * 60)} min) : moyennées à l'heure.")
    rep["resampled_to_hourly"] = how == "resample"
    rep["duplicate_timestamps"] = int(frame["timestamp"].duplicated().sum())
    frame = frame.drop_duplicates("timestamp", keep="first")

    # Cible
    miss0 = frame[cols].isna().mean().to_dict()
    if target is None:
        target = suggest_target(cols, miss0)
        if target is None:
            raise DataValidationError("Aucun polluant reconnu à prévoir : indique la colonne cible. "
                                      f"Colonnes numériques : {', '.join(cols[:15])}.")
        rep["target_auto"] = True
        warn(f"Cible choisie automatiquement : {target}. Vérifie que c'est bien le polluant voulu.")
    else:
        target = to_snake(target)
        target = RENAME.get(target, target)
        rep["target_auto"] = False
        if target not in cols:
            raise DataValidationError(f"Colonne cible '{target}' introuvable. Colonnes numériques : {', '.join(cols[:20])}.")
    rep["target"] = target

    # Colonnes explicatives
    if keep_columns is not None:
        absent = [c for c in keep_columns if c not in cols]
        if absent:
            raise DataValidationError(
                f"Colonnes attendues par le modèle et absentes du fichier : {', '.join(absent)}.")
        exog = [c for c in keep_columns if c != target]
    elif feature_columns is not None:
        selected, absent = [], []
        for name in feature_columns:
            normalized = RENAME.get(to_snake(name), to_snake(name))
            if normalized not in cols:
                absent.append(normalized)
            elif normalized != target and normalized not in selected:
                selected.append(normalized)
        if absent:
            raise DataValidationError(
                f"Mesures explicatives absentes du fichier : {', '.join(absent)}.")
        exog = selected
    else:
        exog = sorted((c for c in cols if c != target), key=lambda c: miss0[c])[:MAX_EXOG]
        if len(cols) - 1 > MAX_EXOG:
            warn(f"{len(cols) - 1} colonnes explicatives : les {MAX_EXOG} les plus complètes sont gardées.")
    frame = frame[["timestamp", target] + exog]

    # Grille régulière
    full = pd.date_range(frame["timestamp"].min(), frame["timestamp"].max(), freq=fr)
    rep["rows_added_by_grid"] = len(full) - len(frame)
    frame = frame.set_index("timestamp").reindex(full).rename_axis("timestamp").reset_index()
    if window_rows is not None:
        frame = frame.tail(window_rows).reset_index(drop=True)

    # Valeur à prévoir : jamais interpolée
    unit = pd.Timedelta(hours=1) if fr == "h" else pd.Timedelta(days=1)
    frame.insert(1, "target_timestamp", frame["timestamp"] + unit)
    frame.insert(2, TARGET_COL, frame[target].shift(-1))

    # Colonnes trop manquantes
    miss = frame[[target] + exog].isna().mean()
    rep["missing_rate_pct"] = (miss * 100).round(1).to_dict()
    dropped = []
    if drop_threshold is not None:
        if miss[target] > drop_threshold:
            raise DataValidationError(f"La cible '{target}' est manquante à {miss[target]:.0%} : trop pour entraîner.")
        dropped = [c for c in exog if miss[c] > drop_threshold]
        frame = frame.drop(columns=dropped)
        exog = [c for c in exog if c not in dropped]
    rep["dropped_columns"], rep["exog"] = dropped, exog

    # Trous courts
    max_gap = MAX_GAP[fr]
    measures = [target] + exog
    imputed = pd.DataFrame(False, index=frame.index, columns=measures)
    for c in measures:
        frame[c], imputed[c] = interpolate_short_gaps(frame[c], max_gap)
    frame["imputed_count"] = imputed.sum(axis=1).astype(int)
    rep["imputed_cells"] = int(imputed.values.sum())
    rep["longest_gap_steps"] = {c: longest_gap(frame[c]) for c in measures}
    long_gaps = {c: g for c, g in rep["longest_gap_steps"].items() if g > max_gap}
    if long_gaps:
        warn(f"Trous de plus de {max_gap} pas de temps non comblés : {long_gaps}.")
    rep["measures"] = measures
    rep.update(rows_out=len(frame), period=(str(frame["timestamp"].iloc[0]), str(frame["timestamp"].iloc[-1])))
    span_days = (frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]).days
    rep["span_days"] = span_days
    if span_days < 7:
        warn("Moins d'une semaine de données : les prévisions seront peu fiables.")
    return frame, rep


# ----------------------------------------------------------------------------------------------
# Variables dérivées
# ----------------------------------------------------------------------------------------------
def build_features(base: pd.DataFrame, target: str, exog: list, freq: str, use_month: bool):
    """Retards, fenêtres glissantes, tendances et calendrier. N'utilise que t et le passé.
    Renvoie (tableau, variables liées à la cible). Ces dernières doivent être complètes pour prévoir."""
    S = SEASON[freq]
    out = base.copy()
    new, core = {}, [target]

    y = out[target]
    past = y.shift(1)
    for k in sorted({1, 2, 3, S}):
        new[f"{target}_lag{k}"] = y.shift(k)
    new[f"{target}_roll3_mean"] = past.rolling(3).mean()
    new[f"{target}_roll{S}_mean"] = past.rolling(S).mean()
    new[f"{target}_roll3_std"] = past.rolling(3).std()
    new[f"{target}_roll{S}_max"] = past.rolling(S).max()
    new[f"{target}_diff1"] = y - y.shift(1)
    core += list(new)

    for c in exog:
        if c.endswith(("_sin", "_cos")):
            continue                              # angle du vent : valeur courante seulement
        new[f"{c}_lag1"] = out[c].shift(1)
        new[f"{c}_roll3_mean"] = out[c].shift(1).rolling(3).mean()
        new[f"{c}_diff1"] = out[c] - out[c].shift(1)

    ts = out["timestamp"]
    new["dayofweek"] = ts.dt.dayofweek
    new["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    new["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    new["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
    if freq == "h":
        new["hour"] = ts.dt.hour
        new["is_rush_hour"] = ts.dt.hour.isin(RUSH_HOURS).astype(int)
        new["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
        new["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    if use_month:
        new["month_sin"] = np.sin(2 * np.pi * (ts.dt.month - 1) / 12)
        new["month_cos"] = np.cos(2 * np.pi * (ts.dt.month - 1) / 12)
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1), core


# ----------------------------------------------------------------------------------------------
# Chaîne complète
# ----------------------------------------------------------------------------------------------
def prepare_dataset(raw: pd.DataFrame, *, mode: str, model_meta: dict | None = None, target=None, zone=None,
                    column_map=None, window_rows=None, feature_columns=None):
    """mode = "train" : détecte tout, écarte les colonnes trop manquantes, définit les variables.
    mode = "predict" : reprend cible, colonnes et variables du modèle enregistré.

    Renvoie (tableau, liste des variables, rapport). Colonnes ajoutées au tableau :
      predictable    : la ligne a assez de variables pour être prévue
      is_model_ready : en plus, la vraie valeur du pas suivant est connue
    """
    if mode not in ("train", "predict"):
        raise ValueError("mode doit valoir 'train' ou 'predict'")
    if mode == "predict" and model_meta is None:
        raise ValueError("model_meta est obligatoire en mode predict")

    if mode == "train":
        base, rep = clean_raw_data(raw, target=target, zone=zone, column_map=column_map,
                                   drop_threshold=DROP_THRESHOLD, window_rows=window_rows,
                                   feature_columns=feature_columns)
        use_month = rep["span_days"] >= 300
    else:
        base, rep = clean_raw_data(raw, target=model_meta["target"], zone=zone, column_map=column_map,
                                   window_rows=window_rows, keep_columns=model_meta["raw_columns"],
                                   freq=model_meta["freq"])
        use_month = bool(model_meta["use_month"])
        need = SEASON[model_meta["freq"]] + 1
        if len(base) < need:
            raise DataValidationError(f"Il faut au moins {need} pas de temps de données, {len(base)} reçus.")
        for c in model_meta["raw_columns"]:
            if rep["missing_rate_pct"].get(c, 0) > 50:
                rep["warnings"].append(f"{c} est manquante à plus de 50 % : peu de lignes seront prévisibles.")

    tgt, exog, fr = rep["target"], rep["exog"], rep["freq"]
    feat, core = build_features(base, tgt, exog, fr, use_month)
    if mode == "train":
        features = [c for c in feat.columns if c not in NON_FEATURES]
    else:
        features = list(model_meta["features"])
        absent = [c for c in features if c not in feat.columns]
        if absent:
            raise DataValidationError(f"Variables du modèle impossibles à construire : {', '.join(absent)}.")
        core = list(model_meta["core_features"])

    miss_share = feat[features].isna().mean(axis=1)
    feat["predictable"] = feat[core].notna().all(axis=1) & (miss_share <= MAX_MISSING_SHARE)
    feat["is_model_ready"] = feat["predictable"] & feat[TARGET_COL].notna()
    rep.update(use_month=use_month, core_features=core, rows_predictable=int(feat["predictable"].sum()),
               rows_model_ready=int(feat["is_model_ready"].sum()))
    if mode == "train" and rep["rows_predictable"] < 0.5 * len(feat):
        rep["warnings"].append("Moins de la moitié des lignes sont exploitables : beaucoup de valeurs manquantes.")
    return feat, features, rep
