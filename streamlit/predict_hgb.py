"""
Utilise un modèle enregistré par train_hgb.py pour prévoir le polluant au pas de temps suivant.

Usage :
    python predict_hgb.py --data nouvelles_donnees.csv --name pekin
    python predict_hgb.py --data fichier.csv --name pekin_aotizhongxin --zone Aotizhongxin --out previsions.csv

Depuis Streamlit :
    from predict_hgb import load_model, predict_dataframe, next_step, backtest
    from air_quality_pipeline import load_raw
    model, meta = load_model("pekin")
    result, report = predict_dataframe(load_raw(fichier_envoye), model, meta, zone=zone_choisie)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from air_quality_pipeline import TARGET_COL, DataValidationError, load_raw, prepare_dataset
from train_hgb import parse_map


def load_model(name="hgb_model", model_dir="models"):
    path = Path(model_dir)
    try:
        model = joblib.load(path / f"{name}.joblib")
        meta = json.loads((path / f"{name}.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataValidationError(f"Modèle '{name}' introuvable dans {path}. Lance d'abord train_hgb.py.") from exc
    saved = meta.get("versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        warnings.warn(f"Modèle enregistré avec scikit-learn {saved}, version actuelle {sklearn.__version__}.")
    return model, meta


def predict_dataframe(raw: pd.DataFrame, model, meta: dict, *, zone=None, column_map=None, coverage=0.90,
                      allow_missing=False, window_rows=None):
    """Une ligne par pas de temps t, avec la prévision de la cible à t + 1.

    La dernière ligne est la vraie prévision à venir. Les autres servent à comparer avec la valeur réelle
    quand elle est connue.
    allow_missing : par défaut, une ligne trop incomplète n'est pas prévue. Le modèle sait traiter un manque,
    mais il faut quand même les variables de la cible.
    """
    key = str(coverage)
    if key not in meta["intervals_half_width"]:
        raise ValueError(f"Couverture {coverage} indisponible. Choix : {list(meta['intervals_half_width'])}")
    half = meta["intervals_half_width"][key]

    feat, features, report = prepare_dataset(raw, mode="predict", model_meta=meta, zone=zone,
                                             column_map=column_map, window_rows=window_rows)
    X = feat[features]
    core_ok = feat[meta["core_features"]].notna().all(axis=1)
    usable = core_ok if allow_missing else feat["predictable"]

    pred = pd.Series(np.nan, index=feat.index)
    if usable.any():
        pred[usable] = model.predict(X[usable])

    tgt = meta["target"]
    result = pd.DataFrame({
        "timestamp": feat["timestamp"],
        "target_timestamp": feat["target_timestamp"],
        "valeur_actuelle": feat[tgt],
        "prediction": pred,
        "bas": (pred - half).clip(lower=0),
        "haut": pred + half,
        "valeur_reelle": feat[TARGET_COL],
        "prevu": usable & pred.notna(),
        "variables_manquantes": X.isna().sum(axis=1),
        "valeurs_interpolees": feat["imputed_count"],
    })
    report.update(coverage=coverage, half_width=half, rows_predicted=int(result["prevu"].sum()))
    if meta.get("zone") and report.get("zone") and str(meta["zone"]).lower() != str(report["zone"]).lower():
        report["warnings"].append(
            f"Le modèle a été entraîné sur la zone {meta['zone']}, ces données sont de la zone {report['zone']} : "
            "les prévisions sont moins fiables, réentraîner sur cette zone.")
    if report["rows_predicted"] == 0:
        report["warnings"].append("Aucune ligne prévisible : trop de valeurs manquantes ou historique trop court.")
    elif not result["prevu"].iloc[-1]:
        report["warnings"].append("Le dernier pas de temps n'a pas pu être prévu : des variables y manquent.")
    return result, report


def next_step(result: pd.DataFrame) -> dict | None:
    """La prévision à venir, ou None si elle n'a pas pu être calculée."""
    last = result.iloc[-1]
    if not last["prevu"]:
        return None
    return {"horodatage_prevu": last["target_timestamp"], "prediction": float(last["prediction"]),
            "bas": float(last["bas"]), "haut": float(last["haut"]), "valeur_actuelle": float(last["valeur_actuelle"])}


def backtest(result: pd.DataFrame, tolerance=None, min_rows=30) -> dict:
    """Compare les prévisions à la valeur réelle là où elle est connue, et à la persistance.
    tolerance : écart accepté dans l'unité de la cible. Par défaut 25 % de l'écart-type de la cible."""
    d = result[result["prevu"] & result["valeur_reelle"].notna() & result["valeur_actuelle"].notna()]
    if len(d) == 0:
        return {"n": 0, "warnings": ["Aucune ligne avec une vraie valeur à comparer."]}
    if tolerance is None:
        tolerance = float(0.25 * d["valeur_reelle"].std())
    err = d["prediction"] - d["valeur_reelle"]
    rmse = float(np.sqrt((err ** 2).mean()))
    rmse_pers = float(np.sqrt(((d["valeur_actuelle"] - d["valeur_reelle"]) ** 2).mean()))
    ss_tot = float(((d["valeur_reelle"] - d["valeur_reelle"].mean()) ** 2).sum())
    out = {
        "n": int(len(d)),
        "MAE": float(err.abs().mean()), "RMSE": rmse,
        "RMSE_relatif_pct": float(rmse / d["valeur_reelle"].mean() * 100) if d["valeur_reelle"].mean() else float("nan"),
        "R2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "RMSE_persistance": rmse_pers,
        "gain_vs_persistance_pct": float((rmse_pers - rmse) / rmse_pers * 100) if rmse_pers > 0 else float("nan"),
        "part_dans_la_bande_pct": float(((d["valeur_reelle"] >= d["bas"]) & (d["valeur_reelle"] <= d["haut"])).mean() * 100),
        "tolerance": tolerance,
        "part_a_moins_de_tolerance_pct": float((err.abs() <= tolerance).mean() * 100),
        "warnings": [],
    }
    if len(d) < min_rows:
        out["warnings"].append(f"Seulement {len(d)} lignes comparées : scores peu fiables.")
    if out["gain_vs_persistance_pct"] <= 0:
        out["warnings"].append("Sur ces données, le modèle ne bat pas la persistance : le réentraîner sur cette zone.")
    return out


def out_of_range_report(raw: pd.DataFrame, meta: dict, *, zone=None, column_map=None, window_rows=None) -> pd.DataFrame:
    """Part des valeurs hors de la plage vue à l'entraînement, variable par variable.
    Un taux élevé veut dire que ces données ressemblent peu à celles du modèle."""
    feat, features, _ = prepare_dataset(raw, mode="predict", model_meta=meta, zone=zone,
                                        column_map=column_map, window_rows=window_rows)
    rows = []
    for c in features:
        r, s = meta["feature_ranges"][c], feat[c].dropna()
        if len(s):
            rows.append({"variable": c, "part_hors_plage_pct": float(((s < r["min"]) | (s > r["max"])).mean() * 100)})
    return pd.DataFrame(rows).sort_values("part_hors_plage_pct", ascending=False).reset_index(drop=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--name", default="hgb_model")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--zone", default=None)
    p.add_argument("--map", action="append", help="renommer une colonne : ancien=nouveau, répétable")
    p.add_argument("--coverage", type=float, default=0.90, choices=[0.80, 0.90, 0.95])
    p.add_argument("--tolerance", type=float, default=None, help="écart accepté, dans l'unité de la cible")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--out", default=None, help="CSV des prévisions")
    args = p.parse_args(argv)
    try:
        model, meta = load_model(args.name, args.model_dir)
        result, report = predict_dataframe(load_raw(args.data), model, meta, zone=args.zone,
                                           column_map=parse_map(args.map), coverage=args.coverage,
                                           allow_missing=args.allow_missing)
    except DataValidationError as exc:
        print(f"Prévision impossible : {exc}", file=sys.stderr)
        return 1

    nxt = next_step(result)
    if nxt:
        print(f"Prévision de {meta['target']} pour {nxt['horodatage_prevu']} : {nxt['prediction']:.3g} "
              f"({int(args.coverage * 100)} % : entre {nxt['bas']:.3g} et {nxt['haut']:.3g}), valeur actuelle {nxt['valeur_actuelle']:.3g}")
    bt = backtest(result, args.tolerance)
    if bt["n"]:
        print(f"\nComparaison avec la valeur réelle sur {bt['n']} lignes : RMSE {bt['RMSE']:.3g} "
              f"({bt['RMSE_relatif_pct']:.0f} % de la moyenne), MAE {bt['MAE']:.3g}, R2 {bt['R2']:.3f}")
        print(f"Persistance : RMSE {bt['RMSE_persistance']:.3g}  ->  {bt['gain_vs_persistance_pct']:+.0f} % d'erreur")
        print(f"Vraie valeur dans la bande : {bt['part_dans_la_bande_pct']:.0f} %  |  à moins de {bt['tolerance']:.3g} : "
              f"{bt['part_a_moins_de_tolerance_pct']:.0f} %")
    for w in report["warnings"] + bt.get("warnings", []):
        print("Avertissement :", w)
    if args.out:
        result.to_csv(args.out, index=False)
        print(f"\nPrévisions écrites dans {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
