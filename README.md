# DriftAware RAG — RAG Sentinel

Projet MLOps réalisé à l’ENSA de Fès (ISDIA3) par Farah et Abderrahmane.

DriftAware RAG est une application de support client pour NovaTel, un opérateur télécom fictif. Elle répond aux questions à partir d’un corpus documentaire versionné, surveille l’évolution des requêtes et des documents, signale les anomalies et évalue des stratégies de réindexation.

## Fonctionnalités

- **RAG** — découpage des documents, embeddings multilingues E5, recherche vectorielle FAISS, contrôle des sources et abstention si les sources sont insuffisantes.
- **NLP** — prétraitement des questions Bitext, classification des intentions et catégories, détection hors domaine (OOD).
- **Monitoring** — dérives lexicale, des intentions, sémantique et du corpus, métriques de qualité et alertes.
- **Simulation** — scénarios synthétiques sur plusieurs semaines et comparaison des politiques de remédiation dans des environnements isolés.
- **MLOps** — API FastAPI, interface web, suivi MLflow, tests pytest, Docker, GitHub Actions et pipeline DVC optionnel.

Les données de trafic et les documents NovaTel sont synthétiques. Le mode déterministe fonctionne sans clé de fournisseur LLM.

## Prérequis

- Python **3.11** 64 bits, recommandé par le projet.
- PowerShell pour les commandes Windows ci-dessous.
- Accès Internet à la première installation et au premier téléchargement du modèle E5, si le cache n’existe pas.
- Docker Desktop uniquement pour la démonstration en conteneur.

Exécuter les commandes depuis la racine du dépôt, là où se trouvent `requirements.txt` et `configs/`.

## 1. Installer l’environnement

Si un environnement virtuel compatible existe déjà, l’activer et passer à la section suivante.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
~~~

Si PowerShell bloque l’activation, utiliser directement `.\.venv\Scripts\python.exe` à la place de `python`, ou autoriser l’activation pour le processus courant.

~~~powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
~~~

## 2. Configurer une exécution locale

Le fichier `configs/rag.yaml` contient les paramètres par défaut. Le fichier `.env` est facultatif et les variables d’environnement ont priorité sur le YAML.

Pour reproduire les expériences locales dans le terminal courant, utiliser les paramètres suivants.

~~~powershell
$env:LLM_MODE = "deterministic"
$env:ALLOW_CLOUD_FALLBACK = "false"
$env:RETRIEVAL_THRESHOLD = "0.87"
$env:MLFLOW_TRACKING_URI = "sqlite:///storage/mlflow.db"
~~~

Le seuil `0.87` est un choix expérimental manuel de récupération. Il ne correspond pas au seuil de détection OOD. Les seuils de monitoring se trouvent dans `configs/monitoring.yaml` et les scénarios dans `configs/scenarios.yaml`.

Ne pas copier de clé API dans le dépôt. Le mode local ne nécessite ni Gemini ni Mistral. Si un fichier `.env` existe, vérifier qu’il ne modifie pas les chemins de données ou les paramètres souhaités.

## 3. Préparer les données et le modèle

Cette section est utile pour une installation neuve. Si les CSV préparés, les index et le cache E5 sont déjà présents et compatibles, passer à la section 4.

Télécharger ou vérifier Bitext, puis créer les partitions groupées train, validation et test.

~~~powershell
python -m src.data.download
python -m src.data.split --seed 42
~~~

Le découpage écrit les fichiers de `data/processed/`. Sauvegarder les résultats existants avant de le relancer. Les groupes de formulations similaires restent dans une seule partition.

Télécharger E5 si nécessaire et initialiser le premier index v1.

~~~powershell
python -m scripts.initialize --prepare-model
~~~

Cette commande autorise le téléchargement du modèle fixé dans la configuration. Si un index actif existe déjà, elle le vérifie et le conserve. Sans téléchargement, utiliser `python -m scripts.initialize` avec un cache E5 déjà disponible.

Les corpus versionnés et les annotations d’évaluation doivent être présents sous `data/corpus/` et `data/evaluation/`.

## 4. Reproduire les expériences principales

### Exécution automatisée

~~~powershell
python -m scripts.finalize_project --n-queries 30 --policy-limit 30
~~~

Le script vérifie les dépendances, initialise les éléments nécessaires, réutilise les artefacts NLP compatibles ou les réentraîne, puis lance une campagne de huit semaines. Il compare les politiques de remédiation, évalue la récupération sur les corpus v1/v2/v3 et lance les tests. Les journaux et le résumé sont enregistrés dans un nouveau dossier `storage/reports/finalization-*/`.

La campagne utilise des requêtes synthétiques et une fraction Bitext de 20 %. Les 30 requêtes par semaine sont un format rapide. Pour une campagne plus grande, augmenter `--n-queries` et `--policy-limit`.

Options utiles

- `--full-nlp` ajoute l’entraînement E5 + régression logistique à la comparaison des classificateurs. Cette option peut être longue sur CPU et remplacer les artefacts NLP.
- `--skip-tests` reporte les tests.
- `--skip-comparison` omet la comparaison des politiques.
- `--skip-final-retrieval` omet l’évaluation finale de récupération.
- `--skip-v2-calibration` omet la calibration v2 si elle manque.

Le script peut écrire dans `storage/`. Faire une copie du projet ou de ses données avant une reproduction si les résultats existants doivent rester intacts. Consulter `summary.json` et les journaux, notamment si un test optionnel échoue.

### Exécution étape par étape

Les commandes suivantes permettent de reproduire séparément les étapes. L’entraînement et l’évaluation NLP écrivent dans `storage/models/nlp/`.

~~~powershell
python -m scripts.train_nlp --fast
python -m scripts.train_nlp --evaluate-test
python -m scripts.run_simulation --check --split test --bitext-fraction 0.2
python -m scripts.run_simulation --n-queries 30 --split test --bitext-fraction 0.2 --experimental-replay
~~~

La dernière commande affiche l’identifiant de la campagne. Pour comparer les politiques sur cette campagne, remplacer l’identifiant ci-dessous par celui d’une campagne terminée.

~~~powershell
$campagne = "CAMP-IDENTIFIANT"
python -m scripts.compare_remediation_policies --campaign-id $campagne --limit 30
python -m scripts.evaluate_final
python -m pytest -q
~~~

Le rejeu expérimental utilise un index isolé. Une comparaison ne vaut pas approbation d’un déploiement en production.

### Expériences complémentaires

Pour comparer le corpus actif aux versions officielles, sans modifier l’index actif.

~~~powershell
python -m scripts.diagnose_corpus_drift --official-versions v1 v2 v3 --run-name readme-corpus-drift --local-files-only
~~~

Pour reproduire la calibration et le reranking sur v3, créer d’abord un index candidat v3. La commande affiche son identifiant, à reporter dans la variable `$indexV3`. Le nom de chaque rapport doit être libre.

~~~powershell
python -m scripts.build_index --corpus-version v3 --local-files-only
$indexV3 = "idx-v3-IDENTIFIANT"
python -m scripts.calibrate_retrieval --index-version $indexV3 --official-versions v3 --run-name readme-calibration-v3 --local-files-only
python -m scripts.experiment_reranking --calibration-run readme-calibration-v3 --run-name readme-reranking-v3
python -m scripts.validate_reranking_pipeline --reranking-run readme-reranking-v3 --run-name readme-pipeline-v3 --local-files-only
~~~

La validation du pipeline peut retourner un code non nul si ses critères ne sont pas atteints. Consulter le rapport produit avant de conclure. Le reranking expérimental ne modifie pas automatiquement la configuration de production.

Pour prévisualiser une remédiation avec contrôles de qualité.

~~~powershell
python -m scripts.run_remediation --official-version v3 --run-name readme-remediation-v3 --local-files-only
~~~

Sans `--apply`, la commande ne demande pas l’activation du candidat. La revue humaine des réponses nécessite une annotation séparée.

Si le correctif OOD sémantique est installé et que son script existe, sa calibration expérimentale peut être évaluée séparément. L’activation modifie un artefact local.

~~~powershell
python -m scripts.calibrate_semantic_ood
python -m scripts.calibrate_semantic_ood --apply
python -m scripts.calibrate_semantic_ood --evaluate-test
~~~

## 5. Consulter les résultats

| Résultat | Emplacement |
| --- | --- |
| NLP sur test | `storage/models/nlp/test_metrics.json` |
| Modèles et paramètres NLP | `storage/models/nlp/manifest.json` |
| Campagne et métriques hebdomadaires | `storage/reports/CAMP-*/campaign.json` et `weekly_*.json` |
| Dérive et alertes | `storage/reports/CAMP-*/query_*.json` et `alerts_*.json` |
| Comparaison des politiques | `storage/reports/comparison-*/summary.json` |
| Récupération sur test | `storage/reports/final-test-*/report.json` |
| Calibration | `storage/reports/retrieval-calibration-*/report.json` |
| Reranking et remédiation | `storage/reports/reranking-*/report.json` et `storage/reports/remediation-*/report.json` |

Les rapports distinguent les mesures sur validation et sur test. Une valeur `null` indique une mesure indisponible ou non applicable. La précision des sources ne mesure pas à elle seule l’exactitude factuelle des réponses. Les seuils et les décisions de remédiation restent expérimentaux.

## 6. Démarrer l’interface

Dans un terminal avec l’environnement activé.

~~~powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
~~~

Ouvrir [l’interface](http://127.0.0.1:8001) ou [la documentation API](http://127.0.0.1:8001/docs). Les pages permettent de consulter le chatbot, la simulation, le tableau de bord et les alertes.

Pour afficher MLflow dans un deuxième terminal, avec la même configuration de stockage.

~~~powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///storage/mlflow.db"
python -m mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///storage/mlflow.db
~~~

Ouvrir [MLflow](http://127.0.0.1:5001). Les ports 8001 et 5001 sont des exemples. Les remplacer si Docker ou une autre application les utilise.

## 7. Exécution avec Docker

Préparer d’abord les données, le cache E5 et les index comme indiqué plus haut. Le Dockerfile utilise Python 3.11 et fonctionne hors ligne pour E5.

~~~powershell
docker build -t driftaware-rag .
docker run --rm --name driftaware-rag-demo `
  -p 127.0.0.1:8001:8000 `
  -p 127.0.0.1:5001:5000 `
  --mount "type=bind,source=$($PWD.Path)\storage,target=/app/storage" `
  --mount "type=bind,source=$($PWD.Path)\data,target=/app/data" `
  driftaware-rag
~~~

L’interface est disponible sur le port 8001 et MLflow sur le port 5001. Les volumes conservent les données après l’arrêt du conteneur. Si les ports ou le nom sont déjà utilisés, choisir des valeurs libres. Sur Linux, vérifier les droits d’écriture du compte du conteneur.

## Organisation du dépôt

~~~text
api/                  Routes FastAPI et services
frontend/             Interface web
src/rag/              Ingestion, embeddings, index et pipeline RAG
src/nlp/              Classification et analyse des requêtes
src/monitoring/       Métriques, dérives, alertes et remédiation
src/simulation/      Scénarios et campagnes
src/evaluation/      Mesures et comparaison des résultats
src/tracking/         Intégration MLflow
data/                 Corpus, annotations et données préparées
configs/              Paramètres et scénarios
scripts/              Commandes d’entraînement et d’évaluation
tests/                Tests automatisés
notebooks/            Analyses et expériences
storage/              Artefacts locaux et rapports générés
~~~

Le contrat détaillé se trouve dans [docs/CONTRACT.md](docs/CONTRACT.md). La CI est définie dans `.github/workflows/ci.yml`. DVC est configuré dans `dvc.yaml` pour certaines étapes. Avant `dvc repro`, sauvegarder les sorties locales que vous souhaitez conserver.

## Données et confidentialité

Bitext Telco provient du jeu de données public référencé dans `data/raw/manifest.json`. Les versions NovaTel et les scénarios de trafic sont fictifs. Les manifestes enregistrent la provenance et les empreintes des données.

Ne pas publier les clés API, le fichier `.env`, les bases SQLite, les caches de modèles ou les interactions privées. Les rapports de chaque campagne permettent de vérifier les résultats sans partager ces éléments.
