import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase, READ_ACCESS
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
def query(cypher, **params):
    with GraphDatabase.driver(os.getenv('NEO4J_URI','neo4j://localhost:7687'), auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD'])) as driver:
        with driver.session(database=os.getenv('NEO4J_DATABASE','neo4j'),default_access_mode=READ_ACCESS) as session:
            return session.execute_read(lambda tx: [r.data() for r in tx.run(cypher, **params)])
STATS = '''MATCH (n) WITH count(n) AS nodes OPTIONAL MATCH ()-[r]->() RETURN nodes,count(r) AS relations,count(DISTINCT type(r)) AS types'''
ANOM = '''MATCH (a:Anomaly)-[:REFERS_TO]->(m:PollutantMeasurement)-[:CONCERNS]->(p:Pollutant) MATCH (m)-[:RECORDED_AT]->(t:TimePeriod) RETURN a.anomalyId AS id,p.code AS polluant,toString(t.timestamp) AS date,m.value AS valeur,m.unit AS unite,a.upperThreshold AS seuil,a.detectionMethod AS methode ORDER BY date'''
CONTEXT = '''MATCH (a:Anomaly {anomalyId:$id})-[:REFERS_TO]->(m)-[:HAS_CONTEXT]->(e)-[:OBSERVES_FACTOR]->(f) RETURN f.factorName AS facteur,e.value AS valeur,e.unit AS unite'''
CORR = '''MATCH (a:Anomaly {anomalyId:$id})-[:REFERS_TO]->(m)-[:CONCERNS]->(p)-[r:CORRELATED_WITH]-(q) RETURN q.code AS polluant,r.absoluteCorrelation AS correlation ORDER BY correlation DESC'''
HISTORY = '''MATCH (a:Anomaly {anomalyId:$id})-[:REFERS_TO]->(m)-[:CONCERNS]->(p) MATCH (m)-[:RECORDED_AT]->(ta) MATCH (o:PollutantMeasurement)-[:CONCERNS]->(p) MATCH (o)-[:RECORDED_AT]->(t) WHERE t.timestamp >= ta.timestamp-duration('PT3H') AND t.timestamp <= ta.timestamp+duration('PT3H') RETURN toString(t.timestamp) AS date,o.value AS valeur,a.upperThreshold AS seuil ORDER BY date'''
PRED = '''MATCH (p:Prediction)-[:PREDICTS]->(c:Pollutant) MATCH (p)-[:PREDICTED_FOR]->(t) OPTIONAL MATCH (m:PollutantMeasurement)-[:CONCERNS]->(c), (m)-[:RECORDED_AT]->(t) RETURN p.predictionId AS id,p.modelName AS modele,toString(t.timestamp) AS date,p.predictedValue AS prediction,m.value AS observation ORDER BY date'''
QUESTIONS = {
'Historique du CO': ('''MATCH (m:PollutantMeasurement)-[:CONCERNS]->(:Pollutant {code:'CO'}) MATCH (m)-[:RECORDED_AT]->(t) WHERE t.timestamp >= localdatetime($debut) AND t.timestamp <= localdatetime($fin) RETURN toString(t.timestamp) AS date,m.value AS valeur,m.unit AS unite ORDER BY date''','Concentrations de CO dans la période choisie.'),
'Dernière mesure de chaque polluant': ('''MATCH (m:PollutantMeasurement)-[:CONCERNS]->(p) MATCH (m)-[:RECORDED_AT]->(t) WITH p,m,t ORDER BY t.timestamp DESC WITH p,head(collect({date:toString(t.timestamp),valeur:m.value,unite:m.unit})) AS x RETURN p.code AS polluant,x.date AS date,x.valeur AS valeur,x.unite AS unite''','Dernière observation disponible dans le graphe, pas en temps réel.'),
'Anomalies contextualisées': (ANOM,'Polluant, instant, valeur et seuil statistique des anomalies enregistrées.'),
'Prévisions et observations': (PRED,'Prévisions historiques et observations associées par période cible.'),
'Facteurs environnementaux du CO': ('''MATCH (m:PollutantMeasurement)-[:CONCERNS]->(:Pollutant {code:'CO'}) MATCH (m)-[:RECORDED_AT]->(t) MATCH (m)-[:HAS_CONTEXT]->(e)-[:OBSERVES_FACTOR]->(f) RETURN toString(t.timestamp) AS date,m.value AS CO,f.factorName AS facteur,e.value AS valeur,e.unit AS unite ORDER BY date,facteur''','Contexte simultané, sans preuve de causalité.')}
GRAPH = '''MATCH (n) OPTIONAL MATCH (n)-[r]->(m) RETURN elementId(n) AS a,labels(n) AS al,properties(n) AS ap,elementId(m) AS b,labels(m) AS bl,properties(m) AS bp,type(r) AS rel'''
