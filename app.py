import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

sys.path.insert(0, str(Path(__file__).resolve().parent / "streamlit"))


def cognitive_view(name):
    def view():
        from cognitive_app.app import render
        from ui_common import page_config
        page_config(name)
        render(name)
    return view


def home() -> None:
    from ui_common import page_config
    page_config("AirGraph")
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
    st.page_link(cognitive_pages[0], label="Ouvrir l'exploration cognitive")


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
cognitive_pages = [
    st.Page(cognitive_view(name), title=name, url_path=slug)
    for name, slug in [
        ("Vue d’ensemble cognitive", "cognitive"),
        ("Analyse", "analyse"),
        ("Prévisions historiques", "historique"),
        ("Anomalies", "anomalies"),
        ("Graphe de connaissances", "graphe"),
        ("Questions métier", "questions"),
    ]
]

navigation = st.navigation(
    {
        "Général": [home_page],
        "Prévision ML": [data_page, forecast_page, training_page],
        "Analyse cognitive": cognitive_pages,
    }
)
navigation.run()
