import streamlit as st

from form_inputs import list_models
from model_store import ModelStoreError
from ui_common import page_config

page_config("Accueil")
st.title("Qualité de l'air")
st.write(
    "Application de prévision horaire ou quotidienne fondée sur des mesures de qualité de l'air "
    "et des modèles HistGradientBoosting.")

st.subheader("Objectif")
st.write(
    "Prévoir la concentration d'un polluant au pas de temps suivant, puis rendre lisible "
    "l'incertitude de cette prévision et sa comparaison avec une méthode simple de persistance.")

st.subheader("Deux modes complémentaires")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Mode 1 : prévoir**")
    st.write(
        "Choisir un modèle enregistré, saisir les dernières mesures et obtenir une prévision "
        "avec bande d'incertitude.")
    st.page_link("pages/3_Previsions.py", label="Ouvrir le formulaire de prévision")
with c2:
    st.markdown("**Mode 2 : entraîner**")
    st.write(
        "Importer un fichier, identifier la cible et la zone, entraîner un nouveau modèle "
        "et l'ajouter automatiquement aux modèles disponibles.")
    st.page_link("pages/4_Entrainer.py", label="Ouvrir l'entraînement")

st.subheader("Données et fiabilité")
st.write(
    "La page dédiée décrit les variables du jeu actif, les transformations calculées par le modèle "
    "et les résultats de validation et de test.")
st.page_link("pages/2_Donnees.py", label="Comprendre les données")

st.subheader("Modèles disponibles")
try:
    models = list_models()
except ModelStoreError as exc:
    st.error(str(exc))
    st.stop()

if not models:
    st.info("Aucun modèle n'est encore disponible.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Modèles", len(models))
    c2.metric("Cible principale", next(iter(models.values()))["target"])
    c3.metric("Pas temporel",
              "Horaire" if next(iter(models.values()))["freq"] == "h" else "Journalier")
