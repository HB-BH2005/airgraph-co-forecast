"""
Entraîne HistGradientBoosting sur n'importe quel jeu de données de qualité de l'air, puis enregistre le modèle.
Le modèle prévoit la valeur d'un polluant au pas de temps suivant, une heure ou un jour.

Usage :
    python train_hgb.py --data fichier.csv --inspect                      # voir ce qui est reconnu, sans entraîner
    python train_hgb.py --data fichier.csv --target pm2_5 --name pekin
    python train_hgb.py --data fichier.csv --target pm2_5 --zone Aotizhongxin --name pekin_aotizhongxin
    python train_hgb.py --data fichier.csv --map "PM25=pm2_5" --map "Station=zone"

Sortie, dans le dossier models/ :
    <name>.joblib : le modèle
    <name>.json   : cible, colonnes, variables, réglages, scores, bandes d'incertitude, plages de valeurs vues
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from air_quality_pipeline import (DROP_THRESHOLD, MAX_MISSING_SHARE, MIN_TRAIN_ROWS, MISSING_CODES, TARGET_COL,
                                  DataValidationError, inspect_dataset, load_raw, prepare_dataset)

RANDOM_STATE = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.20          # le reste sert de test, dans l'ordre du temps
COVERAGES = (0.80, 0.90, 0.95)
SEARCH_ROWS = 8000                          # la recherche de réglages utilise au plus les dernières lignes d'apprentissage

# Réglages de départ, ceux du notebook. Sur un jeu inconnu, la recherche ci-dessous les remplace.
DEFAULT_PARAMS = dict(max_iter=500, learning_rate=0.02, max_depth=3, min_samples_leaf=10, l2_regularization=0.0)
SEARCH_SPACE = {
    "max_iter": [150, 300, 500], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [3, 5, None],
    "min_samples_leaf": [10, 20, 40], "l2_regularization": [0.0, 0.5, 2.0],
}


def scores(y_true, y_pred) -> dict:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
            "R2": float(r2_score(y_true, y_pred))}


def make_model(params: dict) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=RANDOM_STATE, **params)


def parse_map(items) -> dict | None:
    pairs = {}
    for it in items or []:
        if "=" not in it:
            raise DataValidationError(f"--map attend ancien=nouveau, reçu : {it}")
        old, new = it.split("=", 1)
        pairs[old.strip()] = new.strip()
    return pairs or None


def train(data_path, model_dir="models", name="hgb_model", target=None, zone=None, column_map=None,
          window_rows=None, search=True, refit=True, feature_columns=None,
          train_fraction=TRAIN_FRAC, validation_fraction=VAL_FRAC) -> dict:
    test_fraction = 1.0 - train_fraction - validation_fraction
    if train_fraction <= 0 or validation_fraction <= 0 or test_fraction <= 0:
        raise DataValidationError(
            "Les parts apprentissage, validation et test doivent être positives et totaliser 100 %.")

    # 1. Nettoyage et variables, avec les mêmes fonctions que la prédiction
    raw = load_raw(data_path)
    feat, features, report = prepare_dataset(raw, mode="train", target=target, zone=zone,
                                             column_map=column_map, window_rows=window_rows,
                                             feature_columns=feature_columns)
    tgt, freq = report["target"], report["freq"]
    ready = feat[feat["is_model_ready"]].sort_values("timestamp").reset_index(drop=True)
    if len(ready) < MIN_TRAIN_ROWS[freq]:
        raise DataValidationError(
            f"Seulement {len(ready)} lignes exploitables, il en faut au moins {MIN_TRAIN_ROWS[freq]} pour entraîner.")
    X, y = ready[features], ready[TARGET_COL]

    # 2. Découpage chronologique : apprentissage, validation, test
    n = len(ready)
    a, b = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    X_tr, y_tr, X_va, y_va, X_te, y_te = X.iloc[:a], y.iloc[:a], X.iloc[a:b], y.iloc[a:b], X.iloc[b:], y.iloc[b:]

    # 3. Réglages : recherche sur l'apprentissage seulement, validation croisée dans l'ordre du temps
    params, source = dict(DEFAULT_PARAMS), "réglages du notebook"
    if search:
        Xs, ys = X_tr.tail(SEARCH_ROWS), y_tr.tail(SEARCH_ROWS)
        rs = RandomizedSearchCV(make_model({}), SEARCH_SPACE, n_iter=10, cv=TimeSeriesSplit(n_splits=4),
                                scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=-1)
        rs.fit(Xs, ys)
        params = {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in rs.best_params_.items()}
        source = "recherche aléatoire sur cet entraînement"

    # 4. Évaluation honnête : modèle entraîné sur la première partie seulement, comparé à la persistance
    model = make_model(params).fit(X_tr, y_tr)
    p_tr, p_va, p_te = model.predict(X_tr), model.predict(X_va), model.predict(X_te)
    metrics = {
        "train": scores(y_tr, p_tr), "validation": scores(y_va, p_va), "test": scores(y_te, p_te),
        "persistance_validation": scores(y_va, X_va[tgt]), "persistance_test": scores(y_te, X_te[tgt]),
        "moyenne_cible": float(y.mean()),
    }
    for part in ("validation", "test"):
        base = metrics[f"persistance_{part}"]["RMSE"]
        metrics[part]["gain_vs_persistance_pct"] = float((base - metrics[part]["RMSE"]) / base * 100) if base > 0 else float("nan")
        metrics[part]["RMSE_relatif_pct"] = float(metrics[part]["RMSE"] / metrics["moyenne_cible"] * 100) if metrics["moyenne_cible"] else float("nan")
    metrics["ecart_validation_vs_train_pct"] = float((metrics["validation"]["RMSE"] / metrics["train"]["RMSE"] - 1) * 100)

    # 5. Bandes d'incertitude : erreurs absolues sur des lignes que le modèle n'a pas vues
    residuals = np.abs(np.concatenate([y_va.to_numpy() - p_va, y_te.to_numpy() - p_te]))
    intervals = {str(c): float(np.quantile(residuals, c, method="higher")) for c in COVERAGES}

    # 6. Modèle final : réentraîné sur toutes les lignes exploitables
    final = make_model(params).fit(X, y) if refit else model

    ranges = {c: {"min": float(X[c].min()), "max": float(X[c].max()), "p01": float(X[c].quantile(0.01)),
                  "p99": float(X[c].quantile(0.99)), "mean": float(X[c].mean()), "std": float(X[c].std())}
              for c in features}
    meta = {
        "name": name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "target": tgt,
        "target_description": f"{tgt} au pas de temps suivant ({'1 heure' if freq == 'h' else '1 jour'})",
        "freq": freq,
        "zone": report["zone"],
        "exog": report["exog"],
        "raw_columns": report["measures"],
        "features": features,
        "core_features": report["core_features"],
        "use_month": report["use_month"],
        "max_missing_share": MAX_MISSING_SHARE,
        "params": params,
        "params_source": source,
        "refit_on_all_rows": refit,
        "training": {
            "rows_ready": n, "rows_train": a, "rows_validation": b - a, "rows_test": n - b,
            "split": {
                "strategy": "chronological",
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": test_fraction,
            },
            "period": [str(ready["timestamp"].iloc[0]), str(ready["timestamp"].iloc[-1])],
            "validation_starts": str(ready["timestamp"].iloc[a]), "test_starts": str(ready["timestamp"].iloc[b]),
            "window_rows": window_rows,
        },
        "metrics": metrics,
        "metrics_note": ("Découpage chronologique sans mélange : apprentissage sur la première partie, "
                         "validation sur la partie suivante et test sur les dernières lignes."),
        "beats_persistence_on_validation": bool(metrics["validation"]["gain_vs_persistance_pct"] > 0),
        "intervals_half_width": intervals,
        "intervals_note": "Demi-largeur de la bande : la vraie valeur tombait dans prévision ± cette valeur "
                          "pour cette part des lignes de validation et de test.",
        "cleaning": {"missing_codes": list(MISSING_CODES), "drop_threshold": DROP_THRESHOLD},
        "cleaning_report": {k: v for k, v in report.items() if k not in ("longest_gap_steps", "columns_in")},
        "columns_seen_at_training": report["columns_in"],
        "feature_ranges": ranges,
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "limits": ("Modèle appris sur les données fournies, pour cette cible et cette zone. "
                   "Sur une autre zone ou une autre période, réentraîner avant usage."),
    }

    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out / f"{name}.joblib")
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return meta


def print_summary(meta: dict, model_dir: str) -> None:
    m, t = meta["metrics"], meta["training"]
    unit = "pas de temps"
    print(f"\nModèle enregistré : {Path(model_dir) / (meta['name'] + '.joblib')}")
    print(f"Cible : {meta['target_description']}" + (f"  |  zone : {meta['zone']}" if meta["zone"] else ""))
    print(f"Colonnes utilisées : {', '.join(meta['raw_columns'])}")
    print(f"Période : {t['period'][0]} -> {t['period'][1]}  |  {t['rows_ready']} {unit} exploitables "
          f"({t['rows_train']} apprentissage, {t['rows_validation']} validation, {t['rows_test']} test)")
    print(f"Réglages : {meta['params']}  ({meta['params_source']})")
    for part, label in (("validation", "Validation"), ("test", "Test      ")):
        s = m[part]
        print(f"{label} : RMSE {s['RMSE']:.3f} ({s['RMSE_relatif_pct']:.0f} % de la moyenne)  MAE {s['MAE']:.3f}  "
              f"R2 {s['R2']:.3f}  |  {s['gain_vs_persistance_pct']:+.0f} % d'erreur contre la persistance")
    print(f"Écart de RMSE validation contre apprentissage : {m['ecart_validation_vs_train_pct']:+.0f} %")
    print("Bandes d'incertitude, demi-largeur : "
          + ", ".join(f"{int(float(c) * 100)} % -> ±{h:.3g}" for c, h in meta["intervals_half_width"].items()))
    if not meta["beats_persistence_on_validation"]:
        print("ATTENTION : sur la validation, le modèle ne bat pas la persistance. Ne pas l'utiliser tel quel.")
    for w in meta["cleaning_report"]["warnings"]:
        print("Avertissement :", w)


def print_inspection(info: dict) -> None:
    if not info["ok"]:
        print("Fichier non utilisable :", info["error"])
        return
    print(f"Date reconnue : {info['time_source']}  |  période {info['period'][0]} -> {info['period'][1]}  "
          f"|  pas médian {info['median_step']}")
    if info["zone_column"]:
        print(f"Colonne de zone : {info['zone_column']}  ->  {', '.join(info['zones'][:12])}"
              + ("   (à choisir avec --zone)" if info["needs_zone"] else ""))
    print("Colonnes numériques :")
    for c, v in info["numeric_columns"].items():
        print(f"  {c:<22} {v['kind']:<15} {v['missing_pct']:>5.1f} % manquant")
    print(f"Cible suggérée : {info['suggested_target']}  |  candidates : {', '.join(info['target_candidates'])}")
    for w in info["warnings"]:
        print("Avertissement :", w)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="CSV, Parquet ou Excel")
    p.add_argument("--target", default=None, help="colonne à prévoir, par défaut la plus probable")
    p.add_argument("--zone", default=None, help="zone ou station, si le fichier en contient plusieurs")
    p.add_argument("--map", action="append", help="renommer une colonne : ancien=nouveau, répétable")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--name", default="hgb_model", help="nom du modèle, par exemple un par zone")
    p.add_argument("--window-rows", type=int, default=None, help="ne garder que les N dernières lignes")
    p.add_argument("--inspect", action="store_true", help="afficher ce qui est reconnu, sans entraîner")
    p.add_argument("--no-search", action="store_true", help="réglages du notebook, sans recherche : plus rapide")
    p.add_argument("--no-refit", action="store_true", help="enregistrer le modèle appris sur la première partie seulement")
    args = p.parse_args(argv)
    try:
        cmap = parse_map(args.map)
        if args.inspect:
            print_inspection(inspect_dataset(load_raw(args.data), zone=args.zone, column_map=cmap))
            return 0
        meta = train(args.data, args.model_dir, args.name, args.target, args.zone, cmap, args.window_rows,
                     not args.no_search, not args.no_refit)
    except DataValidationError as exc:
        print(f"Entraînement impossible : {exc}", file=sys.stderr)
        return 1
    print_summary(meta, args.model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
