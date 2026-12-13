from contextlib import nullcontext
from pathlib import Path
import html
import hmac
import os
import re
import tempfile

import pandas as pd
import streamlit as st

from air_quality_pipeline import DataValidationError, inspect_dataset, load_raw
from form_inputs import MODEL_DIR
from model_store import ModelStoreError, publish_model, supabase_is_configured
from train_hgb import train
from ui_common import page_config


page_config("Entraîner un modèle")
st.title("Entraîner un modèle")
# Prevent anonymous visitors from training or publishing shared models.
training_password = os.getenv("AIRGRAPH_TRAINING_PASSWORD")
if not training_password:
    st.info("Entraînement réservé à l’équipe. Configurer AIRGRAPH_TRAINING_PASSWORD pour l’activer.")
    st.stop()
entered = st.text_input("Mot de passe équipe", type="password", key="training_access")
if not hmac.compare_digest(entered.encode(), training_password.encode()):
    st.info("Accès équipe requis.")
    st.stop()

st.write(
    "Importe un fichier horaire ou journalier, choisis ce que le modèle doit prévoir et les mesures à utiliser, "
    "puis entraîne et enregistre un modèle."
)

try:
    shared_models = supabase_is_configured()
except ModelStoreError as exc:
    st.error(str(exc))
    st.stop()
if shared_models:
    st.caption("Supabase est configuré : les nouveaux modèles seront partagés avec tous les utilisateurs.")

st.markdown("### Étape 1 : Importer les données")
uploaded = st.file_uploader(
    "Fichier CSV, Parquet ou Excel",
    type=["csv", "parquet", "xlsx", "xls"],
)

if uploaded is None:
    st.info("Importe un fichier pour continuer.")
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

st.markdown("### Étape 2 : Vérifier les données reconnues")
step = pd.to_timedelta(initial["median_step"], errors="coerce")
if pd.isna(step):
    step_display = "indisponible"
else:
    seconds = int(step.total_seconds())
    if seconds % 86400 == 0:
        step_display = f"{seconds // 86400} j"
    elif seconds % 3600 == 0:
        step_display = f"{seconds // 3600} h"
    elif seconds % 60 == 0:
        step_display = f"{seconds // 60} min"
    else:
        step_display = f"{step.total_seconds():g} s"

summary_cards = [
    ("Lignes", f"{initial['rows']:,}".replace(",", " ")),
    ("Pas médian", step_display),
    ("Date reconnue", initial["time_source"]),
]
st.markdown(
    """
    <style>
    .dataset-summary-card {
        box-sizing: border-box;
        min-height: 88px;
        height: 100%;
        padding: 12px 14px;
        border-left: 3px solid #1565C0;
        border-radius: 8px;
        background: #F4F7FA;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 7px;
    }
    .dataset-summary-label {
        color: #334155;
        font-size: 0.8rem;
        line-height: 1.3;
    }
    .dataset-summary-value {
        color: #111827;
        font-size: clamp(1.2rem, 2vw, 1.8rem);
        font-weight: 400;
        line-height: 1.2;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    @media (max-width: 700px) {
        .dataset-summary-card { min-height: 72px; padding: 10px 12px; }
        .dataset-summary-value { font-size: 1.25rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
columns = st.columns(3)
for column, (label, value) in zip(columns, summary_cards):
    column.markdown(
        f'<div class="dataset-summary-card">'
        f'<div class="dataset-summary-label">{html.escape(label)}</div>'
        f'<div class="dataset-summary-value">{html.escape(str(value))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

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
    st.subheader("Zone ou station")
    zone = st.selectbox("Zone à entraîner", initial["zones"], index=0)
elif initial["zone_column"]:
    st.subheader("Zone ou station")
    zone = st.selectbox(
        "Zone à entraîner",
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

all_numeric = list(info["numeric_columns"])
pollutants = list(info["target_candidates"])
if not all_numeric:
    st.error("Aucune mesure numérique exploitable n'a été reconnue dans ce fichier.")
    st.stop()

st.markdown("### Étape 3 : Choisir la cible et les mesures d'entrée")
st.caption(
    "La cible est la valeur que le modèle prévoit au prochain pas de temps. "
    "Les retards et l'historique de cette cible restent automatiquement disponibles au modèle."
)

target_modes = (["Polluants (recommandé)", "Toutes les mesures numériques"]
                if pollutants else ["Toutes les mesures numériques"])
target_scope = st.radio(
    "Colonnes proposées comme cible",
    target_modes,
    horizontal=True,
    help=(
        "Par défaut, la liste ne contient que les polluants reconnus. "
        "Choisis toutes les mesures numériques si tu veux aussi prévoir une variable météo."
    ),
)
if not pollutants:
    st.info("Aucun polluant reconnu : sélectionne une cible parmi les mesures numériques.")
target_options = pollutants if target_scope == "Polluants (recommandé)" else all_numeric

suggested = info["suggested_target"] if info["suggested_target"] in target_options else target_options[0]
target_col, name_col = st.columns(2)
target = target_col.selectbox(
    "Cible à prévoir",
    target_options,
    index=target_options.index(suggested),
    help="Dans Beijing PM2.5, pm2_5 est le seul polluant reconnu; les autres mesures sont proposées comme entrées.",
)
name = name_col.text_input(
    "Nom du modèle",
    value="mon_modele",
    help="Utilise uniquement des lettres, chiffres, tirets et underscores.",
)

feature_options = [column for column in all_numeric if column != target]
feature_mode = st.radio(
    "Mesures explicatives",
    ["Toutes les mesures restantes", "Choisir certaines mesures"],
    horizontal=True,
    help="Ces mesures sont ajoutées à l'historique de la cible et aux variables temporelles calculées automatiquement.",
)
if feature_mode == "Toutes les mesures restantes":
    selected_features = feature_options
    st.caption(f"Le modèle utilisera les {len(selected_features)} mesures restantes détectées.")
else:
    selected_features = st.multiselect(
        "Mesures à utiliser",
        options=feature_options,
        default=[],
        help="Tu peux en choisir une, plusieurs ou aucune. Sans mesure additionnelle, le modèle s'appuie sur l'historique de la cible.",
    )
    if selected_features:
        st.caption(f"Sélection : {', '.join(selected_features)}")
    else:
        st.caption("Aucune mesure additionnelle : seules l'histoire de la cible et les variables de calendrier seront utilisées.")

st.markdown("### Étape 4 : Choisir le découpage temporel")
split_mode = st.radio(
    "Partage des données",
    ["Automatique recommandé", "Personnalisé"],
    horizontal=True,
    help="Les lignes sont toujours triées par date; elles ne sont pas mélangées au hasard.",
)
if split_mode == "Automatique recommandé":
    train_pct, validation_pct = 70, 20
else:
    split_col1, split_col2 = st.columns(2)
    train_pct = split_col1.slider("Apprentissage (%)", min_value=50, max_value=85, value=70, step=5)
    validation_pct = split_col2.slider(
        "Validation (%)",
        min_value=5,
        max_value=95 - train_pct,
        value=min(20, 95 - train_pct),
        step=5,
    )
test_pct = 100 - train_pct - validation_pct
st.info(
    f"Découpage chronologique : **{train_pct} % apprentissage**, **{validation_pct} % validation**, "
    f"**{test_pct} % test**. Le test correspond à la période la plus récente et reste séparé pendant l'évaluation."
)
st.caption(
    "Le réglage automatique du modèle utilise uniquement la partie apprentissage. "
    "Après l'évaluation, le modèle enregistré est réentraîné sur toutes les lignes exploitables."
)

if info["warnings"]:
    with st.expander("Avertissements sur les données"):
        for warning in info["warnings"]:
            st.warning(warning)

safe_name = bool(re.fullmatch(r"[A-Za-z0-9_-]+", name.strip()))
if not safe_name:
    st.error("Le nom doit contenir uniquement des lettres, chiffres, tirets ou underscores.")

if st.button("Entraîner le modèle", type="primary", disabled=not safe_name):
    suffix = Path(uploaded.name).suffix.lower()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(uploaded.getvalue())
            temp_path = temp.name

        artifact_context = (
            tempfile.TemporaryDirectory(prefix="air-quality-model-")
            if shared_models else nullcontext(str(MODEL_DIR))
        )
        with st.status("Entraînement en cours", expanded=True) as status:
            st.write("Préparation des données et des variables")
            st.write("Recherche des réglages et évaluation sur les périodes futures")
            with artifact_context as model_dir:
                meta = train(
                    temp_path,
                    model_dir=str(model_dir),
                    name=name.strip(),
                    target=target,
                    zone=zone,
                    feature_columns=selected_features,
                    train_fraction=train_pct / 100,
                    validation_fraction=validation_pct / 100,
                    search=True,
                    refit=True,
                )
                if shared_models:
                    status.write("Envoi du modèle au catalogue partagé Supabase")
                    model_id = publish_model(
                        name.strip(),
                        Path(model_dir) / f"{name.strip()}.joblib",
                        Path(model_dir) / f"{name.strip()}.json",
                    )
            status.update(label="Modèle enregistré", state="complete")

        metrics = meta["metrics"]
        training = meta["training"]
        split = training["split"]
        if shared_models:
            st.success(f"Modèle enregistré et partagé avec tous les utilisateurs : {name.strip()}")
            st.caption(f"Identifiant du modèle partagé : {model_id}")
        else:
            st.success(f"Modèle enregistré localement : {name.strip()}")
            st.caption("Configure Supabase dans Streamlit Secrets pour partager durablement les modèles déployés.")
        st.caption(
            f"Lignes exploitables : {training['rows_ready']:,}. "
            f"Apprentissage : {training['rows_train']:,} ({split['train_fraction']:.0%}) · "
            f"validation : {training['rows_validation']:,} ({split['validation_fraction']:.0%}) · "
            f"test : {training['rows_test']:,} ({split['test_fraction']:.0%})."
        )
        cleaning_warnings = meta["cleaning_report"].get("warnings", [])
        if cleaning_warnings:
            with st.expander("Avertissements après préparation des données"):
                for warning in cleaning_warnings:
                    st.warning(warning)

        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE validation", f"{metrics['validation']['RMSE']:.3g}")
        m2.metric("R² validation", f"{metrics['validation']['R2']:.3g}")
        m3.metric(
            "Erreur vs persistance",
            f"{metrics['validation']['gain_vs_persistance_pct']:+.0f} %",
        )

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "partie": "Apprentissage",
                        "RMSE": f"{metrics['train']['RMSE']:.3g}",
                        "MAE": f"{metrics['train']['MAE']:.3g}",
                        "R²": f"{metrics['train']['R2']:.3g}",
                    },
                    {
                        "partie": "Validation",
                        "RMSE": f"{metrics['validation']['RMSE']:.3g}",
                        "MAE": f"{metrics['validation']['MAE']:.3g}",
                        "R²": f"{metrics['validation']['R2']:.3g}",
                    },
                    {
                        "partie": "Test",
                        "RMSE": f"{metrics['test']['RMSE']:.3g}",
                        "MAE": f"{metrics['test']['MAE']:.3g}",
                        "R²": f"{metrics['test']['R2']:.3g}",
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
        st.page_link("streamlit/pages/Previsions.py", label="Utiliser ce modèle")
    except DataValidationError as exc:
        st.error(f"Entraînement impossible : {exc}")
    except ModelStoreError as exc:
        st.error(f"Le modèle a été entraîné, mais son enregistrement Supabase a échoué : {exc}")
    except Exception as exc:
        st.error(f"Entraînement impossible : {exc}")
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
