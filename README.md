# airgraph-co-forecast

**Système intelligent de surveillance, d’analyse et de prévision de la qualité de l’air fondé sur un graphe de connaissances**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Ontology](https://img.shields.io/badge/Ontology-Prot%C3%A9g%C3%A9%20OWL-purple)
![Graph DB](https://img.shields.io/badge/Graph%20DB-Neo4j%20Community-green)
![Interface](https://img.shields.io/badge/App-Streamlit-red)

---

## Table des matières

1. [Présentation et problématique](#présentation-et-problématique)
2. [Architecture fonctionnelle](#architecture-fonctionnelle)
3. [Organisation des fichiers](#organisation-des-fichiers)
4. [Jeu de données et périmètre](#jeu-de-données-et-périmètre)
5. [Prérequis et installation](#prérequis-et-installation)
6. [Pipeline et exécution](#pipeline-et-exécution)
7. [Modélisation par apprentissage automatique](#modélisation-par-apprentissage-automatique)
8. [Ontologie OWL et graphe de connaissances Neo4j](#ontologie-owl-et-graphe-de-connaissances-neo4j)
9. [Détection d’anomalies](#détection-danomalies)
10. [Interface locale Streamlit](#interface-locale-streamlit)
11. [Livrables du projet](#livrables-du-projet)
12. [Auteurs](#auteurs)

---

## Présentation et problématique

`airgraph-co-forecast` est un prototype fonctionnel exécutable localement qui combine une chaîne d’apprentissage automatique supervisé et une représentation sémantique des connaissances pour analyser, surveiller et contextualiser la qualité de l’air.

**Problématique centrale :** Comment combiner apprentissage automatique et représentation sémantique des connaissances pour produire une analyse et une prévision contextualisées de la qualité de l’air ?

Le système répond à deux objectifs complémentaires :

- **Prévision temporelle :** Estimer la concentration de monoxyde de carbone à l’heure suivante (\(Y_t = CO_{t+1}\)) à partir des mesures physico-chimiques et météorologiques disponibles à l’instant \(t\), tout en garantissant l’absence de fuite de données (*data leakage*).
- **Exploitation cognitive :** Formaliser les concepts du domaine (capteurs, polluants, mesures, facteurs environnementaux, prévisions et anomalies statistiques) dans une ontologie OWL et un graphe Neo4j afin de produire des réponses contextualisées par requêtes Cypher multi-relations.



## Architecture fonctionnelle

```text
                 Jeu de données UCI
                         |
                         v
              Prétraitement avec Pandas
                         |
             +-----------+-----------+
             |                       |
             v                       v
      Analyse exploratoire    Variables temporelles
                                     |
                                     v
                              Modèles ML
                           (régression / RF)
                                     |
                                     v
                                Prévisions
                                     |
                                     v
       Ontologie OWL (Protégé) --> Graphe Neo4j
                                     |
                                     v
                              Requêtes Cypher
                                     |
                                     v
                            Interface Streamlit
````

## **Organisation des fichiers**

```
airgraph-co-forecast/
│
├── data/
│   ├── AirQualityUCI.csv              # Jeu de données brut conservé sans modification
│   └── air_quality_clean.csv          # Extrait chronologique nettoyé (1 500 lignes)
│
├── notebooks/
│   ├── 01_data_preparation_eda.ipynb  # Nettoyage, gestion des valeurs manquantes et EDA
│   └── 02_forecasting.ipynb           # Décalage cible, entraînement ML, métriques et anomalies
│
├── ontology/
│   └── air_quality.owl                # Ontologie métier conçue sous Protégé (format OWL)
│
├── graph/
│   ├── import_graph.py                # Script Python d'alimentation de la base Neo4j
│   └── queries.cypher                 # Requêtes Cypher métier et requête cognitive
│
├── models/
│   └── best_model.joblib              # Modèle de régression retenu et liste des variables
│
├── app.py                             # Navigation et accueil communs des applications Streamlit
├── cognitive_app/                     # Analyse cognitive, données et modèle Neo4j
├── streamlit/                         # Prévision, données, entraînement et modèles ML
│
├── reports/
│   ├── report.pdf                     # Rapport synthétique du projet (8 à 12 pages)
│   └── figures/                       # Graphiques EDA/ML, captures Protégé et Neo4j
│
├── requirements.txt                   # Dépendances Python exactes
└── README.md                          # Documentation du dépôt
```

## **Jeu de données et périmètre**

- **Source officielle :** [UCI Machine Learning Repository — Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality?utm_source=chatgpt.com) (`DOI: 10.24432/C59K5F`).
- **Volume retenu :** 1 500 observations horaires consécutives extraites dans l’ordre chronologique parmi les 9 358 enregistrements du jeu initial, afin de maintenir un temps de calcul et une taille de graphe adaptés à une exécution locale.
- **Traitement des valeurs manquantes :** Les valeurs sentinelles codées à `-200` sont converties en `NaN`. Leur traitement repose sur une stratégie documentée (suppression ciblée, imputation médiane ou interpolation temporelle locale sans traverser de longues plages manquantes).
- **Contrainte matérielle :** Exécution entièrement locale ; 8 Go de RAM sont recommandés. Aucun GPU, cluster Spark/Hadoop ou service API externe n’est requis.

## **Prérequis et installation**

### **Environnement logiciel**

- Python 3.10 ou version ultérieure
- Jupyter Notebook ou JupyterLab
- Protégé (pour consulter ou valider `ontology/air_quality.owl`)
- Neo4j Community Edition et Neo4j Browser (instance locale sur `bolt://localhost:7687`)

### **Installation**

**1. Cloner le dépôt :**

```
git clone https://github.com/VOTRE-UTILISATEUR/airgraph-co-forecast.git
cd airgraph-co-forecast
```

**2. Créer et activer un environnement virtuel :**

```
python -m venv venv
```

Sous Linux / macOS :

```
source venv/bin/activate
```

Sous Windows PowerShell :

```
.\venv\Scripts\Activate.ps1
```

Sous Windows (Invite de commandes) :

```
venv\Scripts\activate.bat
```

**3. Installer les dépendances :**

```
pip install -r requirements.txt
```

## **Pipeline et exécution**

### **Étape 1 : Prétraitement et analyse exploratoire (EDA)**

Exécuter le notebook `notebooks/01_data_preparation_eda.ipynb` afin de :

- Construire et vérifier la régularité des horodatages à partir de `Date` et `Time`.
- Remplacer les codes `-200` et appliquer la stratégie de nettoyage documentée.
- Extraire les 1 500 observations horaires consécutives et exporter `data/air_quality_clean.csv`.
- Générer les statistiques descriptives, l’évolution temporelle du CO, les distributions et la matrice de corrélation.

### **Étape 2 : Prévision ML et détection d’anomalies**

Exécuter le notebook `notebooks/02_forecasting.ipynb` afin de :

- Construire la variable cible décalée \\(Y_t = CO\_{t+1}\\) (`shift(-1)`) et les variables explicatives disponibles à l’instant \\(t\\).
- Séparer les données chronologiquement (70 % apprentissage / 30 % test) sans mélange aléatoire.
- Entraîner, comparer et sauvegarder le meilleur modèle dans `models/best_model.joblib`.
- Identifier les observations statistiquement atypiques.

### **Étape 3 : Construction du graphe Neo4j**

Démarrer l’instance locale Neo4j Community Edition, configurer les paramètres de connexion utilisés par `graph/import_graph.py`, puis importer les entités et les relations.

Avant l’import, vérifier que Neo4j est démarré et que les paramètres de connexion du script correspondent à votre instance locale. Ne publiez pas d’identifiants ni de mots de passe dans le dépôt.

```
python graph/import_graph.py
```

### **Étape 4 : Lancement de l’interface Streamlit**

Démarrer l’application unifiée depuis la racine du dépôt. Son accueil commun donne accès aux pages de prévision ML et à l’application cognitive :

```
streamlit run app.py
```

Les pages de prévision et d'entraînement utilisent les modèles du dossier `streamlit/models/`. L'exploration cognitive conserve ses données et son modèle dans `cognitive_app/data/` et `cognitive_app/models/`, et ses réglages Neo4j dans `cognitive_app/.env` (à créer depuis `.env.example`). Les deux applications d'origine restent disponibles : l'application cognitive peut aussi être lancée séparément depuis `cognitive_app/` avec `python -m streamlit run app.py`.

## **Modélisation par apprentissage automatique**

| Élément                    | Spécification retenue                                                                                                       |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Tâche**                  | Régression supervisée                                                                                                       |
| **Variable cible**         | Concentration de CO à l’heure suivante (\\(Y_t = CO\_{t+1}\\))                                                              |
| **Variables explicatives** | Mesures courantes à l’instant \\(t\\) (autres polluants, variables météorologiques, valeurs retardées telles que `CO_lag1`) |
| **Découpage**              | Séparation chronologique stricte : 70 % apprentissage / 30 % test                                                           |
| **Modèles comparés**       | Régression linéaire (référence) et Random Forest Regressor (extension possible : Gradient Boosting)                         |
| **Métriques d’évaluation** | MAE, RMSE et \\(R^2\\)                                                                                                      |

## **Ontologie OWL et graphe de connaissances Neo4j**

L’ontologie (`ontology/air_quality.owl`) formalise le vocabulaire métier dans Protégé : classes, sous-classes, propriétés objet, propriétés de données, domaines et portées.

Sa cohérence peut être vérifiée à l’aide d’un raisonneur. Le graphe Neo4j représente les entités et les relations exploitées par les requêtes Cypher.

### **Nœuds du graphe Neo4j**

- `Sensor` : capteur de mesure.
- `Pollutant` : polluant atmosphérique surveillé.
- `Measurement` : observation horaire enregistrée.
- `TimePeriod` : instant ou période horaire.
- `EnvironmentalFactor` : facteur météorologique ou physico-chimique associé.
- `Prediction` : prévision générée par un modèle ML.
- `Anomaly` : observation statistiquement atypique.

### **Relations principales**

```
(:Sensor)-[:MEASURES]->(:Pollutant)

(:Sensor)-[:DETECTS]->(:Measurement)

(:Measurement)-[:CONCERNS]->(:Pollutant)

(:Measurement)-[:RECORDED_AT]->(:TimePeriod)

(:Measurement)-[:INFLUENCED_BY]->(:EnvironmentalFactor)

(:Prediction)-[:PREDICTS]->(:Pollutant)

(:Anomaly)-[:REFERS_TO]->(:Measurement)
```

### **Exploitation cognitive**

Le fichier `graph/queries.cypher` regroupe les requêtes Cypher répondant aux questions métier ainsi qu’une requête cognitive multi-relations permettant d’expliquer une anomalie ou une prévision en reliant l’observation, le polluant concerné, l’horodatage et le contexte environnemental.

## **Détection d’anomalies**

Les observations statistiquement atypiques sont détectées à l’aide d’une méthode statistique justifiée (score Z avec seuil \\(|Z| > 3\\) ou méthode de l’écart interquartile IQR).

Les anomalies retenues sont intégrées sous forme de nœuds `Anomaly` dans Neo4j et reliées aux nœuds `Measurement` correspondants.

*Note méthodologique : une anomalie statistique signale un comportement atypique dans la distribution des données et ne constitue ni un dépassement réglementaire automatique ni un diagnostic sanitaire.*

## **Interface locale Streamlit**

L’application unifiée `app.py` propose un accueil commun, les pages de prévision ML et l'exploration cognitive. Cette dernière conserve ses six vues :

| Page          | Fonctionnalités                                                                                           |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| **Accueil**   | Présentation de l’objectif, du périmètre, de la source UCI et de l’architecture du système                |
| **Analyse**   | Consultation des statistiques descriptives, séries temporelles et matrices de corrélation                 |
| **Prévision** | Sélection d’un instant \\(t\\), affichage de la prévision \\(CO\_{t+1}\\) et comparaison des métriques ML |
| **Anomalies** | Visualisation et liste filtrable des observations statistiquement atypiques                               |
| **Graphe**    | Exploration et visualisation des entités et relations stockées dans Neo4j                                 |
| **Questions** | Exécution interactive de requêtes Cypher prédéfinies avec interprétation en langage naturel               |

## **Livrables du projet**

- `data/` : fichier brut `AirQualityUCI.csv` et jeu nettoyé `air_quality_clean.csv`.
- `notebooks/` : notebooks de préparation/EDA et de prévision ML commentés.
- `models/` : modèle sauvegardé (`best_model.joblib`) et liste des variables.
- `ontology/` : ontologie `air_quality.owl` et captures Protégé (hiérarchie des classes et propriétés).
- `graph/` : script d’importation `import_graph.py`, requêtes `queries.cypher` et captures Neo4j.
- `app/` : code complet de l’interface Streamlit.
- `reports/` : rapport synthétique PDF (8 à 12 pages hors annexes) et support de soutenance.

## **Auteurs**

- **Hadil BARZANI** — Rôle / Contributions
- **Meryem EL ATIFI** — Rôle / Contributions
- **Hind ELYOUBI** — Rôle / Contributions (le cas échéant)

```

**Note :** J'ai conservé les spécifications du document initial. Vérifie simplement que les noms de fichiers, les six pages Streamlit et les fonctionnalités décrites correspondent bien à l'implémentation réelle du projet avant publication.
```
