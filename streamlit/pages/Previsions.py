from datetime import date, datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from air_quality_pipeline import DataValidationError
from form_inputs import (column_help, empty_tables, example_tables, input_plan, predict_from_form, validate_form)
from ui_common import model_picker, page_config

page_config("Prévision")
st.title("Prévision")
name, model, meta = model_picker()
plan = input_plan(meta)
target = plan["target"]
unit = column_help(target)[1]
hourly = plan["freq"] == "h"
step_word = "heure" if hourly else "jour"

st.markdown(
    f"Le modèle prévoit **{target}** ({unit}) pour le prochain pas de temps, soit {'1 heure' if hourly else '1 jour'}. "
    f"Il a besoin de l'historique récent : **{plan['target_steps']} valeurs de {target}** et "
    f"**{plan['exog_steps']} valeurs** de chaque mesure associée. "
    "**Tous les champs sont obligatoires** : tant qu'un seul est vide, aucune prévision n'est donnée. "
    "Tu peux coller un tableau copié depuis Excel directement dans les cases. "
    "La page *Comprendre les données* décrit chaque champ.")

# --- état : les tableaux sont remis à zéro quand on change de modèle -----------------------------
key = f"{name}:{meta['created_at']}"
if st.session_state.get("form_key") != key:
    t0, e0 = empty_tables(meta)
    st.session_state.update(form_key=key, target_df=t0, exog_df=e0, d_last=None, t_last=None)

b1, b2, _ = st.columns([1.2, 1, 3])
if b1.button("Remplir avec des valeurs typiques"):
    t0, e0 = example_tables(meta)
    now = datetime.now()
    st.session_state.update(target_df=t0, exog_df=e0, d_last=now.date(), t_last=now.replace(minute=0, second=0).time())
if b2.button("Tout vider"):
    t0, e0 = empty_tables(meta)
    st.session_state.update(target_df=t0, exog_df=e0, d_last=None, t_last=None)
st.caption("Le bouton de gauche remplit des valeurs moyennes seulement pour essayer le formulaire. "
           "La prévision obtenue ne veut alors rien dire.")


def column_config(cols):
    cfg = {}
    for c in cols:
        desc, u = column_help(c)
        cfg[c] = st.column_config.NumberColumn(f"{c} ({u})", help=desc, format="%.3f")
    return cfg


with st.form("prevision"):
    st.subheader("1. Dernière mesure")
    c1, c2 = st.columns(2)
    d_last = c1.date_input("Date de la dernière mesure", value=None, key="d_last",
                           min_value=date(1990, 1, 1), max_value=date(2100, 12, 31))
    t_last = c2.time_input("Heure de la dernière mesure", value=None, step=3600, key="t_last") if hourly else None

    st.subheader(f"2. {target}, les {plan['target_steps']} derniers pas")
    target_df = st.data_editor(st.session_state["target_df"], key="ed_target", width="stretch",
                               column_config=column_config([target]))

    st.subheader(f"3. Mesures associées, les {plan['exog_steps']} derniers pas")
    exog_df = st.data_editor(st.session_state["exog_df"], key="ed_exog", width="stretch",
                             column_config=column_config(plan["exog"]))

    angles = {}
    if plan["angles"]:
        st.subheader("4. Direction du vent, dernier pas seulement")
        for a in plan["angles"]:
            angles[a] = st.text_input(f"{a} : un angle de 0 à 360, ou une direction comme N, NE, SW", key=f"angle_{a}")

    coverage = st.selectbox("Niveau de la bande d'incertitude", [0.80, 0.90, 0.95], index=1,
                            format_func=lambda c: f"{int(c * 100)} %")
    submitted = st.form_submit_button("Calculer la prévision", type="primary")

if submitted:
    last_ts = None
    if d_last is not None and (t_last is not None or not hourly):
        last_ts = datetime.combine(d_last, t_last if hourly else datetime.min.time())
    errors, warnings = validate_form(meta, last_ts, target_df, exog_df, angles)
    if errors:
        st.error("Prévision impossible : des champs sont à remplir ou à corriger.")
        for e in errors:
            st.markdown(f"- {e}")
    else:
        try:
            out = predict_from_form(model, meta, last_ts, target_df, exog_df, angles, coverage)
        except DataValidationError as exc:
            st.error(str(exc))
            st.stop()

        st.success("Prévision calculée.")
        with st.container(key="forecast-metrics"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"{target} prévu, {out['heure_prevue']:%d/%m/%Y %H:%M}", f"{out['prediction']:.3g} {unit}")
            m2.metric(f"Bande à {int(coverage * 100)} %", f"{out['bas']:.3g} à {out['haut']:.3g}")
            m3.metric("Valeur actuelle", f"{out['valeur_actuelle']:.3g} {unit}")
            m4.metric("Variation prévue", f"{out['prediction'] - out['valeur_actuelle']:+.3g} {unit}")
        for w in out["avertissements"]:
            st.warning(w + " La prévision est alors moins fiable.")

        hist = out["historique"]
        fig, ax = plt.subplots(figsize=(10, 3.4))
        ax.plot(hist.index, hist.values, marker="o", ms=3, color="#1f4e79", label="valeurs saisies")
        ax.errorbar([out["heure_prevue"]], [out["prediction"]], yerr=[[out["prediction"] - out["bas"]], [out["haut"] - out["prediction"]]],
                    fmt="o", color="#c55a11", capsize=5, label=f"prévision et bande à {int(coverage * 100)} %")
        ax.set_ylabel(f"{target} ({unit})")
        ax.legend(frameon=False)
        fig.autofmt_xdate()
        fig.tight_layout()
        st.pyplot(fig)

        v, t = meta["metrics"]["validation"], meta["metrics"]["test"]
        with st.expander("Quelle confiance accorder à cette prévision ?", expanded=True):
            st.markdown(
                f"- Sur les données de validation, l'erreur typique du modèle était de **{v['RMSE']:.3g} {unit}**, "
                f"soit {v['RMSE_relatif_pct']:.0f} % de la valeur moyenne, et de {t['RMSE']:.3g} {unit} sur le test.\n"
                f"- Il faisait {v['gain_vs_persistance_pct']:+.0f} % d'erreur contre la simple répétition de la dernière "
                f"valeur en validation, et {t['gain_vs_persistance_pct']:+.0f} % en test.\n"
                f"- La bande à {int(coverage * 100)} % a été calculée sur des données que le modèle n'avait pas vues : "
                f"la vraie valeur y est tombée à peu près {int(coverage * 100)} fois sur 100. Sa largeur est la même "
                "pour toutes les prévisions.\n"
                f"- Le modèle a appris de {meta['training']['period'][0][:10]} à {meta['training']['period'][1][:10]}"
                + (f", zone {meta['zone']}" if meta.get("zone") else "")
                + ". Sur une autre zone ou une autre période, il faut le réentraîner.")
