"""Éléments d'interface partagés par les pages : choix du modèle et résumé dans la barre latérale."""
import streamlit as st

from form_inputs import MODEL_DIR, column_help, list_models
from model_store import ModelStoreError, load_shared_model, supabase_is_configured
from predict_hgb import load_model


def page_config(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --aq-blue: #1565C0;
            --aq-black: #111827;
            --aq-light: #F4F7FA;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] { background-color: var(--aq-light); }
        h1, h2, h3 { color: var(--aq-black); }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        [data-testid="stMetric"] {
            background: var(--aq-light);
            border-left: 3px solid var(--aq-blue);
            border-radius: 8px;
            padding: 12px;
        }
        .st-key-forecast-metrics [data-testid="stMetricLabel"] p,
        .st-key-forecast-metrics [data-testid="stMetricValue"] div {
            white-space: normal !important;
            overflow-wrap: anywhere;
            text-overflow: clip;
        }
        @media (max-width: 1200px) {
            .st-key-forecast-metrics [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            .st-key-forecast-metrics [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 1rem) !important;
                min-width: calc(50% - 1rem) !important;
                max-width: calc(50% - 1rem) !important;
            }
        }
        @media (max-width: 480px) {
            .st-key-forecast-metrics [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
                max-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load(name: str, modified: float):
    # La date de modification fait partie de la clé : un modèle réentraîné est rechargé tout seul
    return load_model(name, MODEL_DIR)


@st.cache_resource(show_spinner=False)
def _load_shared(model_id: str, created_at: str):
    # Les IDs sont uniques; created_at renouvelle la clé si une entrée est remplacée manuellement.
    return load_shared_model(model_id)


def model_picker():
    try:
        shared = supabase_is_configured()
        models = list_models()
    except ModelStoreError as exc:
        st.error(str(exc))
        st.stop()

    if not models:
        if shared:
            st.error("Aucun modèle partagé dans Supabase. Entraîne-en un dans le Mode 2.")
        else:
            st.error("Aucun modèle dans le dossier models/. Entraîne-en un dans le Mode 2.")
        st.stop()

    model_key = st.sidebar.selectbox(
        "Modèle",
        list(models),
        format_func=lambda key: models[key].get("_display_name", models[key].get("name", key)),
        key="model_name",
    )
    if shared:
        registry_time = str(models[model_key].get("_registry_created_at", ""))
        try:
            model, meta = _load_shared(model_key, registry_time)
        except ModelStoreError as exc:
            st.error(str(exc))
            st.stop()
    else:
        model, meta = _load(model_key, (MODEL_DIR / f"{model_key}.joblib").stat().st_mtime)

    unit = column_help(meta["target"])[1]
    step = "1 heure" if meta["freq"] == "h" else "1 jour"
    v = meta["metrics"]["validation"]
    st.sidebar.markdown(
        f"**Cible** : {meta['target']} ({unit})  \n"
        f"**Pas de temps** : {step}  \n"
        + (f"**Zone** : {meta['zone']}  \n" if meta.get("zone") else "")
        + f"**Période d'entraînement** : {meta['training']['period'][0][:10]} au {meta['training']['period'][1][:10]}  \n"
        f"**Contre la persistance** : {v['gain_vs_persistance_pct']:+.0f} % d'erreur en validation")
    if not meta["beats_persistence_on_validation"]:
        st.sidebar.error("Ce modèle ne bat pas la persistance. Ne pas l'utiliser tel quel.")
    return model_key, model, meta
