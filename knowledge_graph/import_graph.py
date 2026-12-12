"""Reconstruction atomique sur une base vide uniquement. --dry-run sans serveur."""
import argparse,json,os
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--dry-run',action='store_true'); args=p.parse_args()
g=json.loads((ROOT/'graph.json').read_text(encoding='utf-8')); nodes=g['nodes']; edges=g['edges']
assert len(nodes)==279 and len(edges)==1048
assert all(e['a'] in nodes and e['b'] in nodes for e in edges)
print(f'{len(nodes)} noeuds, {len(edges)} relations')
if args.dry_run: raise SystemExit(0)
from dotenv import load_dotenv
from neo4j import GraphDatabase
load_dotenv(ROOT.parent/'.env')
keys={'Sensor':'sensorId','Pollutant':'pollutantName','Measurement':'measurementId','TimePeriod':'timestamp','Prediction':'predictionId','Anomaly':'anomalyId','EnvironmentalFactor':'factorName'}
with GraphDatabase.driver(os.getenv('NEO4J_URI','neo4j://localhost:7687'),auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD'])) as driver:
 with driver.session(database=os.getenv('NEO4J_DATABASE','neo4j')) as s:
  if s.run('MATCH (n) RETURN count(n) AS n').single()['n']: raise SystemExit('Base non vide : aucune modification. Utiliser une instance vide distincte.')
  for label,key in keys.items(): s.run(f'CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE').consume()
  def build(tx):
   if tx.run('MATCH (n) RETURN count(n) AS n').single()['n']: raise RuntimeError('Base non vide')
   for k,n in nodes.items():
    props=dict(n['props']);
    if 'timestamp' in props: props['timestamp']=datetime.fromisoformat(props['timestamp'])
    labels=':'.join(n['labels']); tx.run(f'CREATE (n:{labels}) SET n=$props, n.airgraphKey=$key',props=props,key=k).consume()
   for e in edges: tx.run(f"MATCH (a {{airgraphKey:$a}}),(b {{airgraphKey:$b}}) CREATE (a)-[r:{e['r']}]->(b) SET r=$props",a=e['a'],b=e['b'],props=e['props']).consume()
  s.execute_write(build)
  print(s.run('MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes,count(r) AS relations').single().data())
