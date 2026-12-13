import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import joblib
from pyvis.network import Network
try:
    from cognitive_app.engine import query, STATS, ANOM, CONTEXT, CORR, HISTORY, PRED, QUESTIONS, GRAPH
except ModuleNotFoundError as exc:
    if exc.name != 'cognitive_app':
        raise
    from engine import query, STATS, ANOM, CONTEXT, CORR, HISTORY, PRED, QUESTIONS, GRAPH
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='AirGraph | Qualité de l’air',layout='wide')
@st.cache_data
def data():
    return pd.read_csv(ROOT/'data/eda_air_quality.csv',parse_dates=['timestamp','target_timestamp'])
@st.cache_resource
def model():
    return joblib.load(ROOT/'models/best_model.joblib')
def table(rows):
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
def graph():
    net=Network(height='650px',width='100%',directed=True,bgcolor='#ffffff',font_color='#182c42',cdn_resources='in_line')
    colors={'Sensor':'#e9a8dc','Pollutant':'#84d4ac','Measurement':'#85baff','TimePeriod':'#58c8dc','Prediction':'#b9a4ee','Anomaly':'#f2a17c','EnvironmentalFactor':'#f1d48a'}
    seen=set()
    for row in query(GRAPH):
        for k in ('a','b'):
            ident=row[k]
            if ident is None or ident in seen: continue
            seen.add(ident); p=row[k+'p']; labels=row[k+'l']; group=next((x for x in colors if x in labels),'Other')
            label=next((str(p[x]) for x in ('code','sensorId','measurementId','predictionId','anomalyId','factorName','timestamp') if p.get(x) is not None),ident)
            net.add_node(ident,label=label,title=group,color=colors.get(group,'#aaaaaa'))
        if row['rel']: net.add_edge(row['a'],row['b'],title=row['rel'],arrows='to')
    net.set_options('{"physics":{"stabilization":{"iterations":300}},"interaction":{"navigationButtons":true,"hover":true},"edges":{"smooth":false}}')
    html=net.generate_html(); components.html(html,height=670,scrolling=True); st.download_button('Exporter le graphe interactif HTML',html,'AirGraph.html','text/html')
st.sidebar.title('AirGraph')
page=st.sidebar.radio('Navigation',['Vue d’ensemble cognitive','Analyse','Prévision','Anomalies','Graphe de connaissances','Questions métier'])
st.title(page+' | AirGraph')
try:
    if page=='Vue d’ensemble cognitive':
        st.markdown('Prototype local de surveillance, analyse et prévision du CO à t+1. Source : [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality).')
        st.write('EDA → ML → Ontologie OWL → Neo4j → Requêtes cognitives → Streamlit')
        s=query(STATS)[0]; cols=st.columns(3)
        for c,k,l in zip(cols,['nodes','relations','types'],['Nœuds','Relations','Types de relations']): c.metric(l,s[k])
        st.info('Graphe : échantillon raisonné de 20 heures. Analyse : 1 500 observations EDA historiques.')
    elif page=='Analyse':
        d=data(); v=st.selectbox('Variable',['co_gt','c6h6_gt','nox_gt','no2_gt','temperature','relative_humidity','absolute_humidity']); st.plotly_chart(px.line(d,x='timestamp',y=v),use_container_width=True); st.plotly_chart(px.histogram(d,x=v),use_container_width=True); st.dataframe(d.select_dtypes('number').describe()); st.caption('Données prétraitées, pouvant inclure des imputations.')
    elif page=='Prévision':
        metrics=json.loads((ROOT/'data/metrics.json').read_text()); st.write(metrics['model']); table([{'ensemble':k,**metrics[k]} for k in ('validation','test')]); st.caption('Métriques du modèle reproduit, distinctes des scores du notebook original.')
        d=data(); features=json.loads((ROOT/'models/features.json').read_text()); ready=d.loc[d.is_model_ready].dropna(subset=features).sort_values('timestamp'); ready=ready.iloc[int(len(ready)*.9):]; i=st.selectbox('Instant historique du jeu de test',ready.index,format_func=lambda i:str(ready.loc[i,'timestamp'])); row=ready.loc[[i]]; pred=float(model().predict(row[features])[0]); st.metric('CO prédit à t+1 (mg/m³)',f'{pred:.4f}'); st.write('Date cible :',str(row.target_timestamp.iloc[0])); st.write('Observation :',float(row.target_co_t1.iloc[0])); st.warning('Prévision rétrospective. L’interpolation EDA peut utiliser des observations futures ; pas de garantie prospective.')
        p=pd.DataFrame(query(PRED)); st.subheader('Prévisions présentes dans Neo4j'); st.dataframe(p); 
        if not p.empty:
            valid=p.dropna(subset=['prediction','observation']); err=valid.prediction-valid.observation
            if len(err): st.write(f'MAE : {abs(err).mean():.4f} ; RMSE : {np.sqrt((err**2).mean()):.4f} ; n = {len(err)}')
    elif page=='Anomalies':
        a=query(ANOM); table(a); raw=pd.read_csv(ROOT/'data/anomalies.csv'); st.write('Anomalies descriptives dans le fichier EDA :',len(raw)); st.dataframe(raw.groupby('pollutant').size().rename('nombre')); st.dataframe(raw)
        if a:
            item=st.selectbox('Anomalie du graphe',a,format_func=lambda x:x['id']); st.write(f"{item['polluant']} : {item['valeur']} {item['unite']} le {item['date']}, seuil supérieur {item['seuil']}."); st.subheader('Contexte environnemental'); table(query(CONTEXT,id=item['id'])); st.subheader('Polluants corrélés'); table(query(CORR,id=item['id'])); h=pd.DataFrame(query(HISTORY,id=item['id']));
            if not h.empty: st.plotly_chart(px.line(h,x='date',y=['valeur','seuil'],markers=True),use_container_width=True)
        st.caption('Anomalies statistiques, non réglementaires. Corrélation et contexte ne prouvent pas la causalité.')
    elif page=='Graphe de connaissances': graph()
    else:
        name=st.selectbox('Question métier',list(QUESTIONS)); q,explanation=QUESTIONS[name]; params={}
        if name=='Historique du CO':
            params={'debut':st.text_input('Début ISO','2005-02-01T03:00:00'),'fin':st.text_input('Fin ISO','2005-02-01T19:00:00')}
        st.code(q,language='cypher'); rows=query(q,**params); table(rows); st.write(explanation,f'{len(rows)} résultat(s).')
except Exception as e:
    st.error('Impossible de terminer cette opération. Vérifie le serveur Neo4j, le fichier .env et les dépendances.'); st.caption(type(e).__name__)
