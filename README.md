# AirGraph — Qualité de l’air

Prototype intelligent de surveillance, d’analyse et de prévision de la qualité de l’air, combinant :

- des données atmosphériques ;
- des modèles d’apprentissage automatique ;
- une ontologie OWL ;
- un graphe de connaissances Neo4j ;
- une interface interactive Streamlit.

## Fonctionnalités réalisées

### Prétraitement et analyse exploratoire

- Nettoyage et harmonisation des jeux de données horaires ou journaliers.
- Détection des horodatages, des colonnes numériques et des stations/zones.
- Gestion des valeurs absentes et des lignes irrégulières.
- Analyses statistiques et graphiques : séries temporelles, distributions, corrélations et profils horaires.
- Export des données préparées au format CSV et Parquet.

### Prévision avec apprentissage automatique

- Prévision d’un polluant au pas de temps suivant : une heure ou un jour.
- Modèles `HistGradientBoosting` entraînés sur des variables lagées et des caractéristiques temporelles.
- Découpage chronologique entre apprentissage, validation et test.
- Calcul des métriques MAE, RMSE et R².
- Comparaison avec une méthode de persistance.
- Bande d’incertitude configurable à 80 %, 90 % ou 95 %.
- Détection des valeurs hors des plages observées pendant l’entraînement.
- Formulaire interactif permettant de saisir les mesures récentes ou de coller des tableaux depuis Excel.

### Entraînement depuis l’interface

- Import CSV, Parquet ou Excel.
- Reconnaissance automatique de la fréquence temporelle et des zones.
- Sélection de la variable cible et des variables explicatives.
- Découpage chronologique automatique ou personnalisable.
- Recherche de réglages puis réentraînement sur toutes les données exploitables.
- Affichage des scores d’apprentissage, de validation et de test.
- Enregistrement local ou partage des modèles via Supabase.

### Catalogue partagé avec Supabase

Le projet peut publier les modèles entraînés dans Supabase :

- fichiers `.joblib` stockés dans un bucket ;
- métadonnées enregistrées dans une table ;
- chargement partagé des modèles depuis l’application Streamlit ;
- repli sur les modèles locaux lorsque Supabase n’est pas configuré.

### Ontologie et graphe de connaissances

- Ontologie OWL créée pour le domaine de la qualité de l’air.
- Modélisation des capteurs, polluants, mesures, périodes, facteurs environnementaux, prévisions et anomalies.
- Import des entités dans Neo4j.
- Représentation en JSON du graphe pour la visualisation locale.
- Exploration interactive des nœuds et relations.

### Interface cognitive

L’application cognitive comprend six espaces :

- **Vue d’ensemble cognitive** : synthèse du système et métriques du graphe.
- **Analyse** : séries temporelles, histogrammes et statistiques descriptives.
- **Prévision** : modèle historique et prévisions rétrospectives.
- **Anomalies** : anomalies descriptives IQR et résultats présents dans Neo4j.
- **Graphe de connaissances** : visualisation interactive exportable en HTML.
- **Questions métier** : requêtes Cypher prédéfinies avec résultats tabulaires.

## Architecture

```text
Fichiers CSV / Parquet / Excel
             |
             v
Nettoyage et préparation temporelle
             |
             v
Variables retardées + caractéristiques temporelles
             |
             v
HistGradientBoosting
             |
             +-----------------------------+
             |                             |
             v                             v
Prévision + incertitude          Modèle JSON/JOBLIB
             |                             |
             v                             v
Interface Streamlit                 Stockage local / Supabase

Données préparées --> Ontologie OWL --> Graphe Neo4j --> Questions Cypher
```

## Organisation du dépôt

```text
airgraph-co-forecast/
├── app.py                         # Application Streamlit unifiée
├── streamlit/
│   ├── app.py                     # Application standalone de prévision
│   ├── pages/
│   │   ├── Donnees.py             # Description des données et modèles
│   │   ├── Previsions.py          # Saisie et prévision
│   │   └── Entrainer.py           # Import, entraînement et publication
│   ├── air_quality_pipeline.py    # Chargement, validation et préparation
│   ├── train_hgb.py               # Entraînement HistGradientBoosting
│   ├── predict_hgb.py             # Chargement et prédiction
│   ├── model_store.py             # Stockage local et Supabase
│   ├── form_inputs.py             # Construction des formulaires
│   └── models/                    # Modèles locaux UCI et Beijing
├── cognitive_app/
│   ├── app.py                     # Interface d’analyse cognitive
│   ├── engine.py                  # Requêtes Neo4j et agrégations
│   ├── data/                      # Données EDA, prédictions, anomalies et métriques
│   └── models/                    # Modèle reproduit et liste des variables
├── data/
│   ├── AirQualityUCI.csv          # Jeu UCI source
│   └── eda_air_quality.*          # Données préparées et dictionnaire
├── knowledge_graph/
│   ├── import_graph.py            # Importation Neo4j
│   └── graph.json                 # Graphe sérialisé
├── ontology/
│   └── air_quality.owl            # Ontologie OWL
├── ML/
│   └── *.ipynb                    # EDA et expérimentation ML
├── reports/figures/               # Figures du rapport
├── requirements.txt
└── README.md
```

## Données disponibles

Le dépôt contient notamment :

- le jeu UCI Air Quality ;
- des données préparées pour l’analyse exploratoire ;
- un modèle UCI ;
- un modèle Beijing PM2.5 ;
- des prédictions, anomalies et métriques historiques pour l’application cognitive.

Les données doivent être nettoyées avant toute utilisation. Les codes absents du jeu UCI doivent être traités comme des valeurs manquantes. Les métriques de l’application cognitive sont celles d’un modèle reproduit pour Streamlit ; elles peuvent différer des résultats expérimentaux des notebooks.

## Prérequis

- Windows, Linux ou macOS ;
- Python 3.10 ou supérieur ;
- Python 3.11 recommandé pour l’environnement fourni ;
- Neo4j Community Edition facultatif pour l’application cognitive ;
- Compte Supabase facultatif pour partager les modèles.

## Installation

À la racine du dépôt :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sous Linux/macOS :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer l’application

Application unifiée avec les pages de prévision, d’entraînement et d’analyse cognitive :

```powershell
streamlit run app.py
```

Application ML standalone :

```powershell
streamlit run streamlit/app.py
```

Application cognitive standalone :

```powershell
streamlit run cognitive_app/app.py
```

## Configuration Neo4j

Pour l’application cognitive, copier le modèle de configuration :

```powershell
Copy-Item cognitive_app/.env.example cognitive_app/.env
```

Puis modifier `cognitive_app/.env` :

```dotenv
NEO4J_URI=neo4j://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=VOTRE_MOT_DE_PASSE
NEO4J_DATABASE=neo4j
```

Démarrer Neo4j, puis importer le graphe :

```powershell
python knowledge_graph/import_graph.py
```

Ne publiez jamais le fichier `.env` ni des mots de passe dans Git.

## Configuration du stockage Supabase

Dans les Secrets Streamlit, ajouter :

```toml
SUPABASE_URL = "https://VOTRE-PROJET.supabase.co"
SUPABASE_SECRET_KEY = "VOTRE-CLE-SERVEUR"
```

La clé utilisée côté serveur doit rester secrète. Avec cette configuration, l’entraînement publie automatiquement le nouveau modèle dans le catalogue partagé.

## Limites actuelles

- Les prévisions sont calculées pour un seul pas de temps.
- Les prévisions rétrospectives ne garantissent pas une utilisation prospective.
- Une anomalie statistique ne signifie pas automatiquement un dépassement réglementaire.
- Les corrélations observées dans le graphe ne démontrent pas une causalité.
- Les résultats dépendent de la qualité, de la zone géographique et de la période du jeu de données.
- Le modèle ne connaît pas les événements futurs tels que les incendies, travaux ou épisodes exceptionnels.

## Équipe

- **Hadil BARZANI**
- **Meryem EL ATIFI**
- **Hind ELYOUBI**
