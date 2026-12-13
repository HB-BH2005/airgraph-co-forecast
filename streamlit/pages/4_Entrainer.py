from pathlib import Path
import re
import tempfile

import pandas as pd
import streamlit as st

from air_quality_pipeline import DataValidationError, inspect_dataset, load_raw
from train_hgb import train
from ui_common import page_config


page_config("Entraîner")
st.title("Entraîner un nouveau modèle")
st.write(
    "Importer un fichier horaire ou journalier, choisir la cible et la zone éventuelle, "
    "puis enregistrer un modèle immédiatement disponible dans le formulaire de prévision.")

uploaded = st.file_uploader(
    "Fichier CSV, Parquet ou Excel",
    type=["csv", "parquet", "xlsx", "xls"],
)

if uploaded is None:
    st.info("Aucun fichier chargé.")
    st.stop()

try:
    uploaded.seek(0)
    raw = load_raw(uploaded)
except DataValidationError as exc:
    st.error(str(exc))
    st.stop()

initial = inspect_dataset(raw)
if not initial["ok"]:
    st.error(initial["error"])
    st.stop()

st.subheader("Fichier reconnu")
c1, c2, c3 = st.columns(3)
c1.metric("Lignes", f"{initial['rows']:,}".replace(",", " "))
c2.metric("Pas médian", initial["median_step"])
c3.metric("Date", initial["time_source"])

numeric = initial["numeric_columns"]
preview = pd.DataFrame(
    [
        {"colonne": name, "famille": values["kind"], "manquants": f"{values['missing_pct']:.1f} %"}
        for name, values in numeric.items()
    ]
)
st.dataframe(preview, hide_index=True, width="stretch")

zone = None
if initial["needs_zone"] and initial["zone_column"]:
    st.subheader("Zone")
    zone = st.selectbox(
        "Zone ou station à entraîner",
        initial["zones"],
        index=0,
    )
elif initial["zone_column"]:
    zone = st.selectbox(
        "Zone ou station",
        [None] + initial["zones"],
        index=0,
        format_func=lambda value: "Toutes les zones" if value is None else str(value),
    )

uploaded.seek(0)
raw = load_raw(uploaded)
info = inspect_dataset(raw, zone=zone)
if not info["ok"]:
    st.error(info["error"])
    st.stop()

candidates = info["target_candidates"]
if not candidates:
    st.error("Aucune colonne de polluant reconnue. Vérifiez les noms ou le format du fichier.")
    st.stop()

st.subheader("Paramètres d'entraînement")
c1, c2 = st.columns(2)
suggested = info["suggested_target"] if info["suggested_target"] in candidates else candidates[0]
target = c1.selectbox(
    "Cible à prévoir",
    candidates,
    index=candidates.index(suggested),
)
name = c2.text_input(
    "Nom du modèle",
    value="mon_modele",
    help="Utilisé comme nom de fichier. Les caractères spéciaux seront conservés tels quels.",
)

if info["warnings"]:
    with st.expander("Avertissements sur les données"):
        for warning in info["warnings"]:
            st.warning(warning)

safe_name = bool(re.fullmatch(r"[A-Za-z0-9_-]+", name.strip()))
if not safe_name and name.strip():
    st.error("Le nom doit contenir uniquement des lettres, chiffres, tirets ou underscores.")

if st.button("Entraîner le modèle", type="primary", disabled=not safe_name):
    suffix = Path(uploaded.name).suffix.lower()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(uploaded.getvalue())
            temp_path = temp.name

        model_dir = Path(__file__).resolve().parent.parent / "models"
        with st.status("Entraînement en cours", expanded=True) as status:
            st.write("Préparation des données et des variables")
            meta = train(
                temp_path,
                model_dir=str(model_dir),
                name=name.strip(),
                target=target,
                zone=zone,
                search=True,
                refit=True,
            )
            status.update(label="Modèle enregistré", state="complete")

        metrics = meta["metrics"]
        st.success(f"Modèle enregistré : {name.strip()}")

        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE validation", f"{metrics['validation']['RMSE']:.3g}")
        m2.metric("R2 validation", f"{metrics['validation']['R2']:.3g}")
        m3.metric(
            "Contre la persistance",
            f"{metrics['validation']['gain_vs_persistance_pct']:+.0f} %",
        )

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "partie": "Apprentissage",
                        "RMSE": f"{metrics['train']['RMSE']:.3g}",
                        "MAE": f"{metrics['train']['MAE']:.3g}",
                        "R2": f"{metrics['train']['R2']:.3g}",
                    },
                    {
                        "partie": "Validation",
                        "RMSE": f"{metrics['validation']['RMSE']:.3g}",
                        "MAE": f"{metrics['validation']['MAE']:.3g}",
                        "R2": f"{metrics['validation']['R2']:.3g}",
                    },
                    {
                        "partie": "Test",
                        "RMSE": f"{metrics['test']['RMSE']:.3g}",
                        "MAE": f"{metrics['test']['MAE']:.3g}",
                        "R2": f"{metrics['test']['R2']:.3g}",
                    },
                ]
            ),
            hide_index=True,
            width="stretch",
        )

        if not meta["beats_persistence_on_validation"]:
            st.warning(
                "Le modèle ne bat pas la persistance sur la validation. "
                "Il est enregistré, mais son utilisation nécessite prudence."
            )
        st.page_link("streamlit/pages/3_Previsions.py", label="Utiliser ce modèle")
    except DataValidationError as exc:
        st.error(f"Entraînement impossible : {exc}")
    except Exception as exc:
        st.error(f"Entraînement impossible : {exc}")
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
