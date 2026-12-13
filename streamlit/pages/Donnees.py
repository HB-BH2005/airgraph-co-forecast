import pandas as pd
import streamlit as st

from form_inputs import column_help, describe_features, describe_inputs, input_plan
from ui_common import model_picker, page_config

page_config("Données et modèles")
st.title("Données et modèles")
name, model, meta = model_picker()
plan = input_plan(meta)
target = plan["target"]
unit = column_help(target)[1]
hourly = plan["freq"] == "h"
t, m = meta["training"], meta["metrics"]
next_word = "l'heure" if hourly else "le jour"

st.header("Ce que fait le modèle")
st.markdown(
    f"Il prévoit **{target}** ({unit}) pour {next_word} suivant. "
    f"Il a été entraîné sur **{t['rows_ready']} {'heures' if hourly else 'jours'}** de données, "
    f"du {t['period'][0][:10]} au {t['period'][1][:10]}"
    + (f", zone **{meta['zone']}**" if meta.get("zone") else "") + ". "
    "C'est un modèle HistGradientBoosting : un ensemble d'arbres de décision construits l'un après l'autre, "
    "chacun corrigeant les erreurs des précédents.")

st.header("Pourquoi autant de valeurs à saisir ?")
S = plan["target_steps"] - 1
st.markdown(
    f"Une seule ligne ne suffirait pas. Le modèle s'appuie sur ce qui s'est passé juste avant : la valeur d'il y a 1, 2 et 3 pas, "
    f"celle d'il y a {S} pas, la moyenne et le maximum des {S} derniers pas, et la tendance du dernier pas. "
    f"C'est pour cela qu'il faut **{plan['target_steps']} valeurs de {target}**. "
    f"Les autres mesures servent avec leur valeur actuelle, celle du pas précédent, leur moyenne sur 3 pas et leur tendance, "
    f"d'où **{plan['exog_steps']} valeurs** pour chacune.")

st.header("Les champs du formulaire")
st.dataframe(describe_inputs(meta), hide_index=True, width="stretch")
st.caption("La plage vue à l'entraînement couvre 98 % des valeurs, les extrêmes couvrent toutes. "
           "Une valeur hors de ces plages donne un avertissement : le modèle n'a rien vu de semblable.")

st.header("Ce que le modèle calcule lui-même")
st.markdown("Ces variables sont déduites de ce que tu saisis, tu n'as rien d'autre à remplir.")
st.dataframe(describe_features(meta), hide_index=True, width="stretch")
st.caption(f"Au total, le modèle utilise {len(meta['features'])} variables.")

st.header("Quelle fiabilité ?")
rows = []
for label, key, pers in (("Apprentissage", "train", None), ("Validation", "validation", "persistance_validation"), ("Test", "test", "persistance_test")):
    s = m[key]
    rows.append({"partie": label, "erreur typique": f"{s['RMSE']:.3g} {unit}", "erreur moyenne": f"{s['MAE']:.3g} {unit}",
                 "part de variation expliquée": f"{s['R2']:.2f}",
                 "persistance": f"{m[pers]['RMSE']:.3g} {unit}" if pers else "",
                 "contre la persistance": f"{s['gain_vs_persistance_pct']:+.0f} %" if pers else ""})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.markdown(
    "- La **persistance** répète la dernière valeur. Si le modèle ne fait pas mieux sur la validation, son avantage prédictif n’est pas démontré.\n"
    f"- L'écart entre apprentissage et validation est de **{m['ecart_validation_vs_train_pct']:+.0f} %**. "
    "Un grand écart veut dire que le modèle colle plus aux données vues qu'aux nouvelles, à garder en tête.\n"
    f"- Les parties validation et test comptent {t['rows_validation']} et {t['rows_test']} {'heures' if hourly else 'jours'}. "
    "Ces scores décrivent cette période et doivent être confirmés sur d’autres périodes ou stations.\n"
    f"- La bande d'incertitude a une demi-largeur de {meta['intervals_half_width']['0.9']:.3g} {unit} à 90 %.")

st.header("Et si une valeur manque ?")
st.markdown(
    "Le formulaire exige toutes les mesures requises. Si une mesure manque, ne la remplace pas par une valeur inventée : "
    "récupère-la auprès d’une source fiable ou attends avant de calculer la prévision. "
    "L’import d’un fichier sert à entraîner un modèle; il peut traiter certains petits trous selon les règles de préparation, mais ne "
    "complète pas les valeurs manquantes du formulaire.")

st.header("Limites et précautions")
st.markdown(f"- {meta['limits']}\n"
            "- Le modèle ne connaît ni la météo à venir, ni les événements ponctuels : incendie, travaux, fête.\n"
            "- Il prévoit un seul pas de temps, pas les suivants.")
