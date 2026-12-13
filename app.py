import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "streamlit"))


def home() -> None:
    st.title("AirGraph — Qualité de l’air")
    st.write(
        "Une application réunissant la prévision de la qualité de l'air et "
        "l'exploration cognitive des mesures et du graphe de connaissances."
    )

    st.subheader("Prévision par apprentissage automatique")
    st.write(
        "Consultez les données et les performances d'un modèle, calculez une prévision "
        "ou entraînez un modèle pour un nouveau jeu de données."
    )
    forecast_col, training_col = st.columns(2)
    with forecast_col:
        st.page_link(forecast_page, label="Faire une prévision")
        st.page_link(data_page, label="Données et modèles")
    with training_col:
        st.page_link(training_page, label="Entraîner un modèle")

    st.subheader("Analyse cognitive et graphe de connaissances")
    st.write(
        "Explorez l'analyse exploratoire, les prévisions et anomalies historiques, "
        "le graphe Neo4j et les questions métier."
    )
    st.page_link(cognitive_page, label="Ouvrir l'exploration cognitive")


st.set_page_config(page_title="AirGraph — Qualité de l’air", layout="wide")

home_page = st.Page(home, title="Accueil", default=True)
data_page = st.Page(
    "streamlit/pages/Donnees.py",
    title="Données et modèles",
)
forecast_page = st.Page(
    "streamlit/pages/Previsions.py",
    title="Prévision",
)
training_page = st.Page(
    "streamlit/pages/Entrainer.py",
    title="Entraîner un modèle",
)
cognitive_page = st.Page(
    "cognitive_app/app.py",
    title="Exploration cognitive",
)

navigation = st.navigation(
    {
        "Général": [home_page],
        "Prévision ML": [data_page, forecast_page, training_page],
        "Analyse cognitive": [cognitive_page],
    }
)
navigation.run()
