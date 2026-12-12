"""Éléments d'interface partagés par les pages : choix du modèle et résumé dans la barre latérale."""
import streamlit as st

from form_inputs import MODEL_DIR, column_help, list_models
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
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load(name: str, modified: float):
    # La date de modification fait partie de la clé : un modèle réentraîné est rechargé tout seul
    return load_model(name, MODEL_DIR)


def model_picker():
    models = list_models()
    if not models:
        st.error("Aucun modèle dans le dossier models/. Entraîne-en un avec : "
                 "python train_hgb.py --data fichier.csv --target colonne --name mon_modele")
        st.stop()
    name = st.sidebar.selectbox("Modèle", list(models), key="model_name")
    model, meta = _load(name, (MODEL_DIR / f"{name}.joblib").stat().st_mtime)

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
    return name, model, meta
