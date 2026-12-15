# RAG Sentinel — Contrat de collaboration et d'intégration

**Version 2.1 — 14 décembre 2026**  
**Projet 2 : Surveillance du drift d'un RAG de support client — MLOps / ISDIA3**  
**Binôme : Farah (F), Abderrahmane (A)**

Ce document remplace intégralement la version 2.0 (et les versions antérieures). La version 2.1 modifie uniquement les conventions Git : travail direct sur la branche unique `main`. Ce document est la référence normative du dépôt. Les choix ci-dessous sont des conventions de conception à valider par le binôme, non des fonctionnalités déjà implémentées. Toute modification d'interface, de format ou de responsabilité doit être acceptée par les deux membres avant publication sur `main`.

## 1. Objectif et périmètre

NovaTel est un opérateur télécom fictif. Construire un vrai RAG avec embeddings locaux, recherche FAISS, génération optionnelle, monitoring du drift et remédiation mesurable. Aucun mini-RAG n'a été fourni par le professeur. Le mode déterministe doit fonctionner sans LLM ni clé API. Les données publiques de Bitext sont synthétiques; les événements temporels et les politiques de NovaTel sont fictifs. Ne jamais présenter les simulations comme du trafic réel.

- P0 : données, corpus versionné, E5/FAISS, fallback/abstention, simulation, cinq KPI, drift lexical/thématique/sémantique, alertes, correction et comparaison avant/après, API, interface web, MLflow, conteneur unique, tests.
- P1 : comparaison des trois classificateurs, OOD, comparaison lexical/E5 et des trois politiques de remédiation, quatre adaptateurs LLM, clustering des thèmes émergents, DVC, CI. Les adaptateurs doivent pouvoir être testés par mocks; une intégration réelle par fournisseur dépend de ses ressources et accès.
- P2 : MMD avec test de permutation, HDBSCAN, circuit breaker, rollback avancé, comparaison des LLM sur échantillon annoté.
- Pas de Streamlit, React, Kubernetes, microservices, Docker Compose multiservices, Airflow, Redis, Celery ni fine-tuning de LLM. HTML/CSS/JS et Chart.js local; FastAPI sert l'interface. Python 3.11, CPU par défaut. Un Dockerfile, une image, un conteneur; Ollama/llama.cpp facultatifs sur l'hôte, Gemini/Mistral distants facultatifs.
- Livrables : dépôt reproductible, notebook commenté ou rapport 7–8 pages, soutenance 10 min + 2 min de démonstration (énoncé du projet). Préserver la priorité scientifique sur l'interface.

## 2. Propriété des fichiers

F = Farah, A = Abderrahmane, C = commun avec validation des deux (un seul éditeur désigné). Les fichiers générés ne sont pas à modifier à la main. A écrit `storage/reports/<campaign_id>/corpus_*.json` et `remediation_*.json` si nécessaire; F écrit `weekly_*.json`, `query_*.json` et `alerts_*.json`; les résultats sont assemblés par le runner. Chaque membre peut lire/importer les fichiers de l'autre sans les éditer. Les `__init__.py` nécessaires aux packages peuvent être ajoutés par leur propriétaire; `src/__init__.py` et `api/__init__.py` par A. Respecter l'arborescence; aucun nouveau dossier métier sans accord.

```text
rag-sentinel/
├── docs/
│   └── CONTRACT.md                        [C, A intègre]
├── data/
│   ├── raw/                               [F, généré]
│   ├── processed/                         [F, généré]
│   ├── corpus/
│   │   ├── v1/                            [A]
│   │   ├── v2/                            [A]
│   │   └── v3/                            [A]
│   ├── traffic/                           [F, généré]
│   └── evaluation/                        [A]
├── src/
│   ├── config.py                          [A, schéma validé C]
│   ├── data/
│   │   ├── download.py                    [F]
│   │   ├── preprocessing.py               [F]
│   │   └── split.py                       [F]
│   ├── rag/
│   │   ├── ingestion.py                   [A]
│   │   ├── chunking.py                    [A]
│   │   ├── embeddings.py                  [A]
│   │   ├── indexer.py                     [A]
│   │   ├── retriever.py                   [A]
│   │   ├── guard.py                       [A]
│   │   └── pipeline.py                    [A]
│   ├── llm/
│   │   ├── base.py                        [A]
│   │   ├── gemini.py                      [A]
│   │   ├── mistral.py                     [A]
│   │   ├── ollama.py                      [A]
│   │   ├── llama_cpp.py                   [A]
│   │   ├── fallback.py                    [A]
│   │   └── router.py                      [A]
│   ├── nlp/
│   │   ├── preprocessing.py               [F]
│   │   ├── lexical_analysis.py            [F]
│   │   ├── intent_classifier.py            [F]
│   │   ├── ood_detector.py                [F]
│   │   └── topic_discovery.py              [F]
│   ├── monitoring/
│   │   ├── query_drift.py                 [F]
│   │   ├── semantic_drift.py              [F]
│   │   ├── corpus_drift.py                [A]
│   │   ├── health_metrics.py              [A]
│   │   ├── llm_metrics.py                 [A]
│   │   ├── alert_engine.py                [F]
│   │   └── remediation.py                 [A]
│   ├── simulation/
│   │   ├── traffic_generator.py           [F]
│   │   ├── scenarios.py                   [F]
│   │   └── runner.py                      [F]
│   ├── evaluation/
│   │   ├── retrieval.py                   [A]
│   │   └── generation.py                  [A]
│   ├── tracking/
│   │   ├── mlflow_config.py                [A]
│   │   ├── experiment_tracker.py          [A]
│   │   └── tracing.py                     [A]
│   └── storage/
│       ├── database.py                    [A]
│       └── repositories.py                [A]
├── api/
│   ├── main.py                            [A]
│   ├── schemas.py                         [A]
│   └── routes/
│       ├── chatbot.py                     [A]
│       ├── monitoring.py                  [F]
│       ├── simulation.py                  [F]
│       ├── corpus.py                      [A]
│       └── providers.py                   [A]
├── frontend/
│   ├── index.html                         [A]
│   ├── chatbot.html                       [A]
│   ├── dashboard.html                     [F]
│   ├── simulation.html                    [F]
│   ├── alerts.html                        [F]
│   ├── css/
│   │   ├── style.css                      [A]
│   │   ├── chatbot.css                    [A]
│   │   └── dashboard.css                  [F]
│   ├── js/
│   │   ├── api.js                         [A]
│   │   ├── chatbot.js                     [A]
│   │   ├── dashboard.js                   [F]
│   │   ├── charts.js                      [F]
│   │   ├── simulation.js                  [F]
│   │   └── alerts.js                      [F]
│   └── assets/                            [A]
├── notebooks/
│   ├── 01_eda.ipynb                       [F]
│   ├── 02_nlp_experiments.ipynb            [F]
│   ├── 03_retrieval_evaluation.ipynb       [A]
│   ├── 04_drift_analysis.ipynb             [F]
│   └── 05_remediation.ipynb                [A]
├── configs/
│   ├── rag.yaml                           [A]
│   ├── monitoring.yaml                    [F]
│   └── scenarios.yaml                     [F]
├── storage/                               [A, généré; F écrit ses artefacts via chemins contractuels]
├── tests/                                 [F/A, préfixes distincts]
├── scripts/
│   ├── initialize.py                      [A]
│   ├── train_nlp.py                       [F]
│   ├── build_index.py                     [A]
│   ├── run_simulation.py                  [F]
│   └── entrypoint.sh                      [A]
├── .github/workflows/
│   └── ci.yml                             [A]
├── Dockerfile                             [A]
├── .dockerignore                          [A]
├── .env.example                           [A]
├── .gitignore                             [A]
├── requirements.txt                       [A, F propose ses dépendances]
├── dvc.yaml                               [A, étapes F validées ensemble]
└── README.md                              [A, F fournit sa section scientifique]
```

Farah (F) : Data Engineering, NLP, Query Drift, simulation, calibration des alertes et dashboard. Abderrahmane (A) : RAG, Corpus Drift, évaluation factuelle et documentaire, politiques de remédiation et infrastructure MLOps. Chacun mène ses propres expériences et défend ses propres résultats scientifiques. A possède le corpus NovaTel, le Golden Dataset, les index, les métriques de santé du RAG et les actions correctives. F possède le trafic, les détecteurs Query Drift, le moteur d'alertes et le dashboard. Aucun doublon de calcul dans JavaScript. A implémente les routes chatbot/corpus/providers, F les routes monitoring/simulation, A assemble les routeurs dans `api/main.py`. A possède le CSS global et `api.js`; F utilise ces conventions et possède les pages de monitoring. `monitoring.yaml` est édité par F après accord sur les seuils proposés et calibrés par A pour le corpus/retrieval. `src/monitoring/__init__.py` et `api/routes/__init__.py` sont édités par A uniquement après accord de F.

Les tâches scientifiques priment : F compare les représentations et détecteurs, A compare les retrievers, les détecteurs de corpus et les politiques de correction. Charge cible indicative comparable (environ 60 h chacun, à réévaluer après le premier point d'intégration), sans garantie. Si nécessaire réduire le frontend, le nombre de providers testés réellement et les méthodes avancées plutôt que les expériences centrales.

## 3. Git et démarrage parallèle

1. A initialise GitHub, crée l'arborescence (fichiers `.gitkeep` si nécessaires), ce contrat, les fichiers de configuration et les interfaces minimales. F et A approuvent le contrat, puis A publie ce socle directement sur `main`. Si le dépôt existe déjà, utiliser le dépôt existant sans le réinitialiser.
2. Chacun clone le même dépôt ou réutilise son clone existant. **Une seule branche : `main`, locale et distante.** Aucun développement sur une branche feature, aucune Pull Request requise. Vérifier avec `git branch --show-current` que la branche active est `main`.
3. Avant chaque session, vérifier `git status` et synchroniser l'arbre propre avec `git pull --rebase origin main`. Chacun modifie exclusivement ses fichiers (section 2). Avant commit, vérifier `git diff`, exécuter les tests concernés, ajouter explicitement ses fichiers (`git add <chemins>`), contrôler `git diff --cached` et créer un commit petit et descriptif (`feat(nlp): train intent classifier`, `feat(rag): implement retrieval`). Ne pas utiliser `git add .` pour les contributions courantes.
4. Après chaque commit et avant publication, exécuter `git pull --rebase origin main` puis `git push origin main`. En cas de conflit, ne pas écraser le travail de l'autre : examiner `git status`, se concerter, résoudre les conflits puis `git add <fichiers-résolus>` et `git rebase --continue`; si nécessaire, `git rebase --abort` permet d'annuler le rebase en cours. Ne jamais lancer de force-push ni de reset destructif. Si des modifications non committées empêchent la synchronisation, les sauvegarder d'abord par commit ciblé ou stash explicite. Si un push est refusé car le distant a avancé, refaire le pull avec rebase, les tests concernés et le push. Vérifier la CI après publication; corriger rapidement toute régression. Pour une modification commune, obtenir l'accord du binôme avant édition et publication, puis communiquer le changement; un seul éditeur désigné modifie le contrat et les interfaces partagées.

Exemple PowerShell pour une contribution courante (remplacer le chemin et le message par ceux du travail réalisé) :

```powershell
git switch main
git status
git pull --rebase origin main
# Modifier et tester ses propres fichiers
git add chemin/du/fichier.py
git diff --cached
git commit -m "feat: description de la contribution"
git pull --rebase origin main
# Reexecuter les tests concernes si le rebase a integre des changements
git push origin main
```

5. Aucun secret, environnement virtuel, base SQLite, cache HF, index FAISS, modèle GGUF, artefact MLflow ou gros dataset dans Git. DVC optionnel pour les données/artéfacts reproductibles; conserver la provenance et respecter la licence. `.gitkeep` et petits fixtures synthétiques autorisés. Ne pas configurer un remote DVC privé sans accord.
6. Développement indépendant : F teste ses calculs avec fake embedder, fake RAG, fake tracker et fake repository. A teste le RAG sur un petit corpus fixture indépendant (uniquement sous tests) et peut utiliser un NLP neutre dans les tests. Le mode intégré doit charger les artefacts réels et exposer les composants manquants, jamais faire passer des mocks pour des résultats scientifiques. Pas de duplication des modules de l'autre.

## 4. Configuration, chemins, conventions

Exécution depuis la racine : `python -m scripts.initialize`, `python -m scripts.train_nlp`, `python -m scripts.build_index`, `python -m scripts.run_simulation` (modules à développer). Imports absolus `from src...`; `pathlib.Path`, UTF-8, JSON/JSONL UTF-8, CSV avec en-têtes. Aucun chemin Windows absolu. Dates UTC ISO 8601, durées en ms, montants fictifs en MAD, seed par défaut 42. Python 3.11, type hints, docstrings pour interfaces publiques; pas d'accès réseau ni de chargement de modèle à l'import.

`src/config.py` expose `get_settings()` (configuration validée, attributs snake_case). `.env` écrase les valeurs YAML; ne jamais enregistrer les secrets. Les YAML appartiennent aux propriétaires de la section 2. Paramètres : `data_dir`, `storage_dir`, `seed`, `embedding_model`, `embedding_revision` (révision fixée après téléchargement), `device`, `top_k`, `chunk_size`, `chunk_overlap`, `retrieval_threshold` (null jusqu'à calibration), `llm_mode`, `llm_provider`, `allow_cloud_fallback`, `gemini_api_key`, `gemini_model`, `mistral_api_key`, `mistral_model`, `ollama_base_url`, `ollama_model`, `llama_cpp_base_url`, `llama_cpp_model`, `llm_timeout_s`, `llm_total_timeout_s`, `mlflow_tracking_uri`, `trace_enabled`, `database_url`. Seuils NLP/drift dans `configs/monitoring.yaml` avec versions de calibration; intensités et seeds dans `configs/scenarios.yaml`.

Valeurs initiales : `intfloat/multilingual-e5-small`, CPU, dimension 384, chunk 256 tokens / overlap 32, top_k 5, génération `deterministic` par défaut, cloud désactivé sauf autorisation explicite, LLM timeout par tentative 15 s et budget total 45 s (configurables). Les seuils de décision de production doivent être calibrés et versionnés; aucun score arbitraire ne sera présenté comme validé. Une config non calibrée est visible comme telle.

Chemins :

```text
storage/
  app.db
  mlflow.db
  mlflow_artifacts/
  cache/                   # HF_HOME, cache embeddings si nécessaire
  models/nlp/              # Farah: pipeline.joblib, ood.joblib, lexical.joblib, manifest.json
  indexes/<index_version>/ # A: index.faiss, chunks.json, manifest.json
  indexes/CURRENT.json     # A: pointeur index actif
  reports/<campaign_id>/   # F: rapport agrégé, alertes; A: résultats corpus/qualité et remédiation, sous-fichiers distincts
```

Les artefacts NLP sont chargés seulement depuis une origine de confiance. Les manifests incluent versions Python/libs, modèle et révision, hash des entrées, seed, date, version du schéma (`1`), paramètres et références de calibration. Version de corpus et version d'index sont distinctes. Les écritures d'artefacts/pointeurs sont atomiques (temp puis replace).

## 5. Données, corpus et vérité terrain — F (Bitext/trafic), A (corpus/évaluation)

Dataset : Bitext Telco LLM Chatbot Training Dataset, 26 000 exemples synthétiques anglais, 26 intentions, 7 catégories. Source : https://huggingface.co/datasets/bitext/Bitext-telco-llm-chatbot-training-dataset ; CSV : https://huggingface.co/datasets/bitext/Bitext-telco-llm-chatbot-training-dataset/resolve/main/bitext-telco-llm-chatbot-training-dataset.csv?download=true . Licence CDLA-Sharing 1.0 : https://cdla.dev/sharing-1-0/ ; vérifier les obligations avant distribution, attribuer Bitext Innovations (2024), garder les mentions de licence. Enregistrer révision source et SHA-256 du CSV dans le manifest.

- Raw (F) : `data/raw/bitext-telco-llm-chatbot-training-dataset.csv` colonnes `tags,instruction,category,intent,response` (ordre indifférent).
- Processed (F) : `data/processed/{train,validation,test}.csv` et `manifest.json`. Colonnes `query_id,query,category,intent,tags,response,group_id`. ID stable, texte original conservé (hors anonymisation si nécessaire). Prétraitement de classification distinct du texte envoyé à E5. Split indicatif 70/15/15 stratifié par intention et groupé par formulations proches; publier tailles réelles. Aucun groupe partagé. Fit TF-IDF, PCA et classificateur sur train ou référence appropriée, jamais sur test. Validation pour seuils, test réservé au bilan et au trafic tenu à l'écart; ne pas ajuster après observation du test. Utiliser des jeux OOD de calibration et de test distincts.
- Corpus (A) : `data/corpus/v1/documents.jsonl`, idem v2, v3 + `manifest.json` chacun. Snapshots complets de documents valides; les anciennes versions restent archivées dans leurs snapshots, pas dans le nouvel index actif. Corpus indépendant des réponses de test; procédures NovaTel écrites et validées manuellement. A définit d'abord un référentiel métier (offres, prix MAD, engagements, procédures, dates, règles), puis rédige 30–50 documents en anglais couvrant les intentions, en s'inspirant des thèmes Bitext et, si utile, des FAQ publiques d'opérateurs (sources et date d'accès documentées; ne pas copier leurs tarifs comme ceux de NovaTel). Un LLM peut assister à la rédaction à partir de faits fixés, mais A valide les faits, les références et la cohérence des snapshots. Toutes les offres NovaTel sont explicitement fictives. Les réponses Bitext ne sont ni la base documentaire ni la vérité terrain. F mesure leur redondance exacte/sémantique dans l'EDA, et ne les utilise pas comme features du classificateur. Pas d'indexation massive de QA Bitext. Résoudre ou supprimer les placeholders `{{...}}` dans les documents de production. Couvrir les 26 intentions initiales, même si plusieurs partagent un document. Ne pas affirmer qu'une réponse peut réaliser une action réelle sur un compte.
- Ordre canonique : **v1** initial sans 5G; **v2** v1 + documents 5G; **v3** v2 + modifications de tarifs/politiques (versions incrémentées). `document_id` stable pour une même politique; nouvelle offre = nouvel ID. Dates simulées explicites; le manifest officiel d'une semaine fait foi, jamais la date réelle du PC.

Un document par ligne :

```json
{"document_id":"DOC-002","version":1,"title":"Fiber plans","category":"SUBSCRIPTION","language":"en","content":"The fictional NovaTel Fiber 100 Mbps plan costs 299 MAD per month.","valid_from":"2026-01-05T00:00:00Z","valid_to":null,"status":"active","source":"novatel_synthetic"}
```

Manifest corpus minimal : `schema_version, corpus_version, effective_at, documents_sha256, document_count`. Versions entières positives; `valid_to` nullable et exclusif. La validité opérationnelle est déterminée par la présence de `(document_id,version)` actif dans le snapshot officiel à la date simulée. Un document V1 peut donc être obsolète dans un snapshot ultérieur malgré son ancien champ `valid_to:null`.

Trafic (F) : `data/traffic/<campaign_id>/S01.jsonl` ... `S08.jsonl`. Évaluation (A) : `data/evaluation/{validation,test}.jsonl` (200–300 questions distinctes au total, cible indicative, couvrant les cas normaux, 5G, changements de version et non répondables). F conserve ses jeux OOD indépendants dans `data/processed/{ood_validation,ood_test}.jsonl`. A remet à F une table de correspondance `data/evaluation/intent_document_map.json` (intent -> liste de documents candidats, non assimilée à une annotation), et les références annotées par snapshot. F génère le trafic à partir des requêtes Bitext tenues à l'écart et des scénarios, en incluant un sous-ensemble annoté représentatif de chaque scénario pour calculer les métriques supervisées; A valide les annotations factuelles pour un sous-ensemble ou pour les questions issues du Golden Dataset. Ne pas déduire une pertinence certaine du seul label d'intention. Pour une requête non annotée, `expected_documents`, `answerable` et `reference_answer` valent null; pour une question annotée non répondable, liste vide, false et réponse null. Le même `query_id` peut être évalué sous plusieurs snapshots; clé de jointure `(query_id, official_corpus_version)`. Le test est figé avant les campagnes finales, pas utilisé pour optimiser ou calibrer.  Une ligne de trafic ou d'évaluation respecte :

```json
{"query_id":"Q-0001","query":"How much is the fiber plan?","language":"en","intent":"sign_up_for_plan","category":"SUBSCRIPTION","topic":"fiber","is_ood":false,"week":1,"timestamp":"2026-01-05T10:00:00Z","scenario":"baseline","official_corpus_version":"v1","expected_documents":[{"document_id":"DOC-002","version":1}],"answerable":true,"reference_answer":"299 MAD per month"}
```

`expected_documents` désigne les références pertinentes et valides dans le corpus OFFICIEL, pas dans l'index déployé. `answerable` = répondable selon les connaissances officielles; false pour hors domaine ou manque réel de politique, liste vide dans ce cas. Le lancement 5G doit avoir une documentation officielle v2 prête mais absente de l'index v1; il est donc répondable en vérité terrain et échoue si le RAG n'a pas ces documents. Les labels, `reference_answer`, `expected_documents` et `is_ood` ne sont jamais transmis au retriever, au NLP ou au LLM. Un nouveau produit peut relever d'une intention connue. Pour les questions hors domaine : `intent="UNKNOWN"`, `category="UNKNOWN"`. Toutes les données générées portent une provenance dans leur manifest.

## 6. Interfaces publiques Python

Les types ci-dessous sont les signatures normatives (pseudo-signatures Python 3.11). Utiliser `dict` JSON-compatible aux frontières, numpy uniquement pour calculs/embeddings; Pydantic dans API, pas de dépendance de `src` vers `api`. Les services sont injectés au démarrage, sans imports circulaires. A peut créer des stubs typés dans ses propres fichiers, F dans les siens. Les erreurs de configuration ou d'artefacts doivent être explicites; absence optionnelle renvoie `null` et un statut, pas un zéro inventé.

### 6.1. RAG et LLM (A)

```python
# src/rag/ingestion.py
load_documents(corpus_dir: Path) -> list[dict]
# src/rag/chunking.py
chunk_documents(documents: list[dict], tokenizer, chunk_size: int, overlap: int) -> list[dict]
# src/rag/embeddings.py
class EmbeddingService:
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
# src/rag/indexer.py
build_index(corpus_dir: Path, output_dir: Path, embedder, *, top_k: int, chunk_size: int, overlap: int) -> dict
activate_index(index_version: str, *, storage_dir: Path) -> None
# src/rag/retriever.py
class Retriever:
    def search(self, query: str, top_k: int = 5) -> list[dict]: ...
# src/rag/guard.py
validate_context(hits: list[dict], official_documents: list[dict], threshold: float, as_of: str) -> dict
# src/rag/pipeline.py
class RAGPipeline:
    def answer(self, query: str, *, context: dict | None = None, mode: str | None = None) -> dict: ...
# src/llm/base.py
class BaseLLMProvider:
    def is_available(self) -> bool: ...
    def generate(self, prompt: str) -> dict: ...
# src/llm/router.py
class LLMRouter:
    def generate(self, prompt: str, *, query: str, accepted_hits: list[dict], mode: str) -> dict: ...
```

E5 : `query: ` / `passage: `, texte naturel, batch, float32 de forme `(n,384)`, normalisation L2, modèle/révision identiques entre index et analyse de drift. `IndexFlatIP` FAISS, scores cosinus, tri décroissant; gérer index vide et `top_k > n`, ne jamais indexer l'ID FAISS -1. Les chunks comportent `chunk_id,document_id,version,title,category,language,text,corpus_version`; ID stable pour contenu/version/position. Hit = chunk + `score` (float), `rank` (1-based). Le manifest de l'index ajoute `index_version,corpus_version,embedding_model,embedding_revision,dimension,chunk_size,overlap,metric,chunk_count,documents_sha256`. Le retriever utilise un snapshot cohérent; rechargement de l'index par échange atomique sous verrou, pas de mutation pendant les recherches.

`validate_context` renvoie `accepted_hits,rejected_hits,reason`; contrôle de seuil calibré et de version/date via corpus officiel. Les hits bruts sont conservés dans le log même s'ils sont rejetés, pour mesurer le corpus drift sans délivrer une réponse fausse. Pas de LLM quand aucune source acceptable. Les citations finales doivent référencer uniquement les hits acceptés, vérifier que les identifiants existent et s'abstenir si réponse non conforme. La validité d'un identifiant ne prouve pas la fidélité sémantique; l'évaluer séparément.

Provider `generate` renvoie `text,provider,model,latency_ms,prompt_tokens,completion_tokens` (tokens nullable). Erreurs techniques remontées au router; ne pas renvoyer une erreur en texte comme une réponse. Modes `deterministic`, `offline`, `local_first`, `cloud_first`; ordre configurable via `llm_provider` (favori compatible avec le mode). Offline jamais de cloud; en auto cloud interdit sans consentement explicite. Appels bornés par timeout et budget, log des tentatives. `fallback` extrait fidèlement les passages acceptés et cite leurs IDs; `abstention` si aucun passage acceptable. Pas de génération de faits nouveaux ni de citation fabriquée. Les prompts traitent les documents et questions comme données non fiables, sans exécuter leurs instructions.

`context` (métadonnées autorisées) : `request_id, campaign_id, query_id, week, scenario, timestamp, official_corpus_version` (facultatifs hors simulation; défauts résolus par pipeline). A contrôle l'index actif; pas d'ID d'index arbitraire via le client. `mode=None` utilise la config. Le pipeline orchestre le NLP de F par injection et partage le même embedder. Le pipeline renvoie un `Interaction` canonique (section 7) et persiste/traces une seule fois. Le runner ne double pas ces écritures.

### 6.2. NLP (F)

```python
# src/nlp/preprocessing.py
normalize_text(text: str) -> str
# src/nlp/lexical_analysis.py
fit_lexical(texts: list[str]) -> object
compare_lexical(reference: list[str], current: list[str], vectorizer) -> dict
# src/nlp/intent_classifier.py
train_intent_classifier(train: pd.DataFrame, validation: pd.DataFrame, *, embedder=None, seed: int = 42) -> dict
class IntentClassifier:
    def predict(self, text: str, *, embedding=None) -> dict: ...
# src/nlp/ood_detector.py
class OODDetector:
    def predict(self, text: str, *, embedding=None, intent_prediction: dict | None = None) -> dict: ...
# src/nlp/topic_discovery.py
discover_topics(queries: list[str], embeddings: np.ndarray, *, seed: int = 42) -> list[dict]
```

Intent prediction = `intent,category,confidence` (nullable; LinearSVC non calibré ne fournit pas de probabilité). OOD = `is_ood,score,threshold,reason` (bool/float nullable si indisponible). Les scores OOD doivent croître avec la nouveauté; seuils validés. Topics = `topic_id,size,keywords,example_queries` (anonymisés). `compare_lexical` = `distance,new_terms,length_reference,length_current`; vocabulaire de référence figé et détection des mots nouveaux séparée. Si un artefact NLP manque, le RAG peut répondre en état dégradé, métriques NLP null et statut `unavailable`; aucune fausse classe. Les classificateurs n'empêchent pas par défaut la recherche RAG.

### 6.3. Évaluation et monitoring du corpus (A); Query Drift, alertes et simulation (F)

```python
# src/evaluation/retrieval.py
evaluate_retrieval(interactions: list[dict], ground_truth: list[dict], *, k: int = 5) -> dict
# src/evaluation/generation.py
evaluate_generation(interactions: list[dict], ground_truth: list[dict]) -> dict
# src/monitoring/query_drift.py
compute_query_drift(reference: list[dict], current: list[dict], *, lexical_vectorizer=None) -> dict
# src/monitoring/semantic_drift.py
compute_semantic_drift(reference_embeddings: np.ndarray, current_embeddings: np.ndarray, *, seed: int = 42) -> dict
# src/monitoring/corpus_drift.py
compute_corpus_drift(interactions: list[dict], official_documents: list[dict], *, indexed_documents: list[dict] | None = None, reference_interactions: list[dict] | None = None, embedder=None) -> dict
# src/monitoring/health_metrics.py
compute_health_metrics(interactions: list[dict], ground_truth: list[dict] | None = None) -> dict
# src/monitoring/llm_metrics.py
compute_llm_metrics(interactions: list[dict]) -> dict
# src/monitoring/alert_engine.py
evaluate_alerts(report: dict, thresholds: dict) -> list[dict]
# src/monitoring/remediation.py
plan_remediation(alerts: list[dict], *, official_version: str, deployed_version: str) -> dict
apply_remediation(plan: dict, *, build_candidate, evaluate_candidate, activate_candidate) -> dict
# src/simulation/traffic_generator.py
generate_traffic(scenario: dict, *, seed: int, n_queries: int) -> list[dict]
# src/simulation/scenarios.py
load_scenarios(path: Path) -> list[dict]
# src/simulation/runner.py
run_campaign(scenarios: list[dict], *, rag, repository, tracker, embedder, index_manager, seed: int = 42, mode: str = "deterministic") -> dict
```

Les fonctions scientifiques de F et A ne dépendent pas de FastAPI. F possède `query_drift`, `semantic_drift`, `alert_engine` et `simulation`; A possède `evaluation`, `corpus_drift`, `health_metrics`, `llm_metrics` et `remediation`. Le runner assemble les fonctions de A et de F, sans les réimplémenter. `run_campaign` appelle `rag.answer(query, context=..., mode=mode)` sans vérité terrain (mode déterministe par défaut; S08 surcharge le mode et utilise un routeur injecté avec providers en panne simulée, voir section 9); calcule ensuite métriques avec labels à part. `repository` fournit les méthodes de section 8; `tracker` enregistre les runs; `index_manager` expose `build_candidate(corpus_version: str) -> dict`, `activate_candidate(index_version: str) -> None`, `get_active_index() -> dict`, `set_official_version(corpus_version: str) -> None` (A l'implémente dans indexer/service existant). `evaluate_candidate` est une fonction d'évaluation de A, avec retriever isolé fourni par A : aucun changement de pointeur actif avant validation. `apply_remediation` vérifie plan et gates, utilise les callbacks; n'écrit jamais `CURRENT.json` directement. A intègre les commandes d'administration et fournit l'état officiel au pipeline. Le runner ne doit pas importer `api` ni créer un second routeur LLM.

## 7. Contrat Interaction (JSON / SQLite / API)

Une interaction réussie techniquement (y compris abstention) retourne :

```json
{
  "schema_version": 1,
  "request_id": "REQ-0001",
  "trace_id": null,
  "campaign_id": "CAMP-001",
  "query_id": "Q-0001",
  "timestamp": "2026-01-05T10:00:00Z",
  "week": 1,
  "scenario": "baseline",
  "query": "How much is the fiber plan?",
  "predicted_intent": "sign_up_for_plan",
  "predicted_category": "SUBSCRIPTION",
  "intent_confidence": 0.91,
  "is_ood": false,
  "ood_score": 0.10,
  "nlp_status": "ready",
  "official_corpus_version": "v1",
  "indexed_corpus_version": "v1",
  "index_version": "idx-v1-example",
  "retrieval_score": 0.89,
  "retrieved_documents": [{"chunk_id":"DOC-002-v1-0","document_id":"DOC-002","version":1,"title":"Fiber plans","category":"SUBSCRIPTION","language":"en","text":"The plan costs 299 MAD per month.","corpus_version":"v1","score":0.89,"rank":1}],
  "accepted_chunk_ids": ["DOC-002-v1-0"],
  "citations": [{"document_id":"DOC-002","version":1,"chunk_id":"DOC-002-v1-0"}],
  "answer": "The plan costs 299 MAD per month.",
  "generation_mode": "fallback",
  "provider": "fallback",
  "model": null,
  "requested_mode": "deterministic",
  "fallback_used": false,
  "provider_attempts": [],
  "abstention_reason": null,
  "latency_ms": 120.0,
  "prompt_tokens": null,
  "completion_tokens": null,
  "status": "ok",
  "error_code": null
}
```

Exemple fictif. `generation_mode`: `llm|fallback|abstention|none`; `provider`: `gemini|mistral|ollama|llama_cpp|fallback|null`. `fallback_used=true` uniquement pour un basculement subi depuis un mode LLM vers fallback; mode déterministe demandé = false. `provider_attempts` contient `provider,model,status,latency_ms,error_code` sans secrets. `retrieval_score` = meilleur score brut, null si aucun hit. Champs de simulation null pour trafic réel; `trace_id` null si tracking indisponible, erreur visible en santé. `status=error` si échec technique, `generation_mode=none`, champs indisponibles null, listes vides. `status=ok` pour abstention normale; `answer` explique l'absence de source. Les labels de vérité terrain restent hors interaction. Pour joindre une interaction aux annotations, utiliser query_id et official_corpus_version; les observations non annotées restent exclues des métriques supervisées et leur nombre est indiqué. Pas de NaN/Infinity en JSON, pas de `None` transformé en 0. Requêtes/texte redacts avant persistance et traces; pas de log d'embeddings bruts volumineux en MLflow. Recalculer ou cacher les embeddings par hash versionné si nécessaire.

## 8. Persistance et MLflow (infrastructure A, expériences A/F)

`src/storage/database.py` initialise des tables SQLite `interactions`, `campaigns`, `weekly_reports`, `alerts`, `remediations`, `system_state` (noms contractuels). Identifiants uniques, transactions courtes, WAL et busy timeout si compatible; connexions par opération/requête, pas de connexion globale partagée non protégée. Pas de SQL direct côté F ni côté frontend.

```python
# src/storage/repositories.py
class Repository:
    def save_interaction(self, record: dict) -> None: ...
    def list_interactions(self, *, campaign_id: str | None = None, week: int | None = None) -> list[dict]: ...
    def save_campaign(self, campaign: dict) -> None: ...
    def get_campaign(self, campaign_id: str) -> dict | None: ...
    def save_report(self, report: dict) -> None: ...
    def list_reports(self, *, campaign_id: str | None = None) -> list[dict]: ...
    def save_alerts(self, alerts: list[dict]) -> None: ...
    def list_alerts(self, *, campaign_id: str | None = None) -> list[dict]: ...
    def save_remediation(self, result: dict) -> None: ...
```

Écritures idempotentes par IDs; reports versionnés par `(campaign_id,week,phase)`; erreurs de DB explicites. Le runner possède les écritures campagnes/rapports/alertes, le pipeline possède les interactions. A enregistre les actions manuelles via API avec les mêmes méthodes.

```python
# src/tracking/mlflow_config.py
configure_mlflow(settings) -> None
# src/tracking/experiment_tracker.py
class ExperimentTracker:
    def log_run(self, experiment: str, run_name: str, *, params: dict, metrics: dict, artifacts: list[Path], tags: dict | None = None) -> str | None: ...
# src/tracking/tracing.py
# Instrumenter les étapes sans modifier les contrats; retourner trace_id si disponible.
```

Expériences `nlp-intent-classification`, `rag-retrieval`, `query-drift`, `corpus-drift`, `llm-comparison`, `remediation`, `traffic-simulation`. F et A utilisent le tracker commun pour leurs propres expériences et rapports, A gère le SDK et les traces. Le rapport hebdomadaire agrégé est journalisé une seule fois par F; A enregistre séparément ses expériences de retrieval et de remédiation, pas de duplication du même run. F possède les expériences NLP/query-drift/traffic-simulation, A rag-retrieval/corpus-drift/llm-comparison/remediation; les deux associent les runs aux mêmes campagnes. Une trace par requête (embedding, NLP, retrieval, guard, routeur/tentatives, réponse); éviter spans contenant clés, prompts non anonymisés ou objets énormes. Un run par expérience/modèle/semaine/phase selon le cas, tags `campaign_id,week,phase,index_version,corpus_version,seed`; paramètres et artefacts des seuils/manifests; métriques numériques finies seulement. Un run ne doit pas être ouvert autour d'une simulation entière si cela produit des conflits entre threads; isoler les contextes. Si MLflow indisponible, les résultats locaux restent disponibles et le dashboard indique tracking dégradé; ne pas déclarer l'expérience enregistrée si elle ne l'est pas. `storage/mlflow.db` distinct de `app.db`.

## 9. Protocole expérimental commun — simulation/alertes (F), corpus/qualité/remédiation (A)

Une campagne a un `campaign_id`, seed, configuration, date de lancement et versions des artefacts; F définit des fixtures de trafic annoté avec A dès J2, puis utilise les mêmes entrées pour toutes les politiques; toutes les semaines sont simulées, pas d'attente réelle. 300–500 requêtes par semaine par défaut; mode déterministe pour les campagnes massives. Les proportions sont paramétrables, et les labels ne doivent jamais entrer dans les prédictions. En démo, utiliser un échantillon plus petit ou charger une campagne réelle préexécutée et clairement identifiée. Utiliser une référence figée S1; calibration sur fenêtres distinctes de validation. S2 reformulations : changement lexical sans nécessairement changer de sens; S3 changement de fréquence des intentions sans forcément dégrader la qualité. Le drift sémantique peut persister après correction du corpus. L'incident LLM est distinct du data drift.

| Semaine | Scénario (code) | Corpus officiel | Index au début | Action / contrôle |
|---|---|---|---|---|
| S01 | `baseline` | v1 | v1 | Mesurer la référence |
| S02 | `lexical_drift` | v1 | v1 | Reformulations, bruit; surveiller les fausses alertes |
| S03 | `intent_drift` | v1 | v1 | Incident réseau, proportion accrue de réclamations |
| S04 | `new_product` | v2 | v1 | 5G officielle absente de l'index, alerte de couverture |
| S05 | `product_remediation` | v2 | v1 puis v2 | Rejouer exactement les questions S04 avec les mêmes labels et date métier cohérente; correction |
| S06 | `stale_corpus` | v3 | v2 | Changement de politique/tarifs; mesurer hits obsolètes et abstentions |
| S07 | `corpus_remediation` | v3 | v2 puis v3 | Rejouer exactement S06 et comparer |
| S08 | `llm_outage` | v3 | v3 | Simuler pannes des providers avec doubles de test explicites; contrôler fallback |

Les pannes simulées S08 doivent demander un mode LLM, pas `deterministic`, et injecter des providers qui échouent sans appels réseau. Les scénarios manuels doivent être isolés d'une campagne active; une seule simulation/réindexation à la fois. Rejouer S04/S06 avec `request_id` nouveaux, `query_id` conservés et `phase` distincte dans rapports, afin de ne pas écraser les observations.

### KPI principaux (calcul A, prédiction OOD fournie par F; taux 0–1, affichage % au frontend)

| Clé | Définition |
|---|---|
| `mean_retrieval_score` | Moyenne des meilleurs scores bruts disponibles, exclut requêtes sans hit; rapporter nombre observé |
| `no_source_rate` | Réponses non abstentionnelles sans citation / réponses non abstentionnelles réussies; exclut abstentions et erreurs |
| `no_relevant_document_rate` | Requêtes répondables annotées sans aucun document officiel pertinent et valide dans top-k brut / requêtes répondables annotées réussies. Sans labels = null; un proxy de score reste séparé |
| `stale_citation_rate` | Citations obsolètes (paire document/version absente du corpus officiel actif) / citations émises; aucune citation = null |
| `ood_rate` | Prédictions OOD true / prédictions OOD disponibles; sans détecteur = null |

Compléments indispensables au diagnostic : `stale_retrieval_rate` = hits bruts obsolètes / hits bruts; `stale_query_rate` = requêtes avec au moins un hit obsolète / requêtes réussies; `abstention_rate`, `correct_abstention_rate`, `retrieval_reject_rate`, `error_rate`, `fallback_rate` (basculements effectifs / requêtes en mode LLM avec tentative), `latency_p95_ms`, `recall_at_5`, `hit_rate_at_5`, `mrr_at_5`. Les taux sans dénominateur sont null, jamais zéro. Pour chaque métrique rapporter numérateur/dénominateur ou nombre d'observations. Le guard peut maintenir `stale_citation_rate=0` malgré drift du corpus : la détection doit alors s'appuyer sur `stale_retrieval_rate` et mismatch officiel/index, pas désactiver la protection. Évaluer retrieval par paires uniques `(document_id,version)`, rang du premier chunk, pas par nombre de chunks dupliqués; Recall@K = moyenne de la fraction des documents pertinents récupérés par requête répondable; HitRate@K = fraction avec au moins un résultat pertinent; MRR@K = moyenne du rang réciproque du premier résultat pertinent, zéro si aucun. Precision@K = moyenne du nombre de documents pertinents distincts dans les K premiers résultats documentaires dédupliqués divisé par K (places manquantes comptées non pertinentes); pour ces métriques, dédupliquer par paire document/version en conservant le rang du premier hit, puis prendre les K premiers résultats documentaires disponibles et documenter si le retriever ne fournit que K chunks. Exclure les requêtes non répondables du Recall/MRR, les évaluer via abstention. Rapporter métriques conditionnelles sur succès ET taux d'erreur, éventuellement métriques end-to-end incluant échecs comme misses. Évaluer la génération avec vérification factuelle sur échantillon annoté, citations et abstention; pas d'égalité textuelle comme unique vérité.

Query Drift (F) : `intent_js_distance` = racine de divergence Jensen-Shannon base 2, distributions sur union des classes incluant UNKNOWN et sans NLP exclu/rapporté; `lexical_distance` (définition fixée dans manifest), `new_terms`, `query_length_wasserstein`, `centroid_cosine_distance`; `mmd` optionnel, protocole de permutation et taille d'échantillon documentés; PCA fit sur référence uniquement puis transform des autres semaines. Comparer la distribution prédite à la vraie distribution offline pour vérifier les biais du classificateur. `ood` distingue nouveauté, hors domaine et couverture; une seule métrique ne suffit pas. Tester aussi `query_length_ks_statistic` et sa p-value, et comparer les détecteurs à plusieurs intensités et seeds. Seuils obtenus par calibration et bootstrap/fenêtres stables; mesurer faux positifs et drifts manqués, documenter sensibilité et limites. Macro-F1 et confusion matrix pour les trois classificateurs; modèle sélectionné sur validation, test final tenu à l'écart. Les scores de similarité E5 ne sont pas des probabilités de pertinence.

### Corpus Drift et expériences de retrieval (A)

A compare au minimum TF-IDF (ou BM25) et E5 sur le même jeu d'évaluation; E5/FAISS reste le moteur cible. Tester chunking, Top-K, seuil, pertinence et latence en gardant le jeu final hors calibration. Recherche hybride facultative. `compute_corpus_drift` compare les paires document/version et SHA-256 des contenus normalisés avec le snapshot indexé (manifest), calcule `missing_document_count`, `obsolete_document_count`, `modified_document_count`, `version_mismatch`, `document_coverage` (paires officielles présentes / paires officielles), `stale_retrieval_rate` et, si données disponibles, `retrieval_score_wasserstein`, `retrieval_score_ks_statistic`, `retrieval_score_ks_pvalue`, `document_semantic_change` (distance cosinus des versions d'un même document). Hash identique ou score sémantique élevé n'implique pas un prix valide : conserver contrôle des versions et vérification factuelle. Pour le diagnostic des scores, comparer aussi à requêtes fixes pour distinguer le changement du trafic de l'effet corpus; préciser limites des tests sur requêtes répétées. Seuils de retrieval et de qualité calibrés par A sur validation, transmis à F pour `monitoring.yaml`. Le calcul OOD vient de F; A agrège le KPI à partir des interactions, sans nouvel entraînement.

### Rapport hebdomadaire (assemblage F à partir des modules A/F)


```json
{"schema_version":1,"campaign_id":"CAMP-001","week":4,"phase":"before","scenario":"new_product","reference_week":1,"official_corpus_version":"v2","indexed_corpus_version":"v1","index_version":"idx-v1-example","n_queries":500,"health":{"mean_retrieval_score":0.75,"no_source_rate":0.0,"no_relevant_document_rate":0.40,"stale_citation_rate":0.0,"ood_rate":0.30},"drift":{"intent_js_distance":0.31,"lexical_distance":0.22,"centroid_cosine_distance":0.13,"new_terms":["5g"]},"corpus":{"stale_retrieval_rate":0.0,"version_mismatch":true},"evaluation":{"recall_at_5":0.60,"mrr_at_5":0.55},"llm":{"fallback_rate":null,"error_rate":0.0,"latency_p95_ms":200.0},"counts":{},"alerts":[],"tracking_run_id":null}
```

Exemple de structure uniquement, chiffres fictifs. Les valeurs réellement calculées et leurs dénominateurs vont dans `counts`. `phase=normal|before|after`. Rapport de campagne : `schema_version,campaign_id,status,seed,started_at,finished_at,reports,remediations,error_code` ; statut `pending|running|completed|failed`. Alertes : `alert_id,campaign_id,week,phase,code,severity,metric,value,threshold,message,recommended_action,status,created_at`; gravité `info|warning|critical`, statut `open|acknowledged|resolved`, codes `QUERY_DRIFT`, `SEMANTIC_DRIFT`, `KNOWLEDGE_GAP`, `CORPUS_STALE`, `RETRIEVAL_DEGRADED`, `LLM_OUTAGE`. Règles : drift seul -> surveillance; qualité réduite + manque de couverture -> ajout de documents officiels; version mismatch/hits obsolètes -> correction index; panne LLM -> fallback. Aucun document commercial produit automatiquement par LLM. Seuils null = non calibré, alerte de configuration au lieu de verdict vert. `monitoring.yaml` fixe seuils, sens des comparaisons, et conditions de support minimal; F en est responsable, avec validation des seuils corpus/retrieval de A. Les seuils retrieval utilisés par le guard ont une source canonique dans rag.yaml; monitoring.yaml référence leur version au lieu de les redéfinir.

Remédiation (A) : construire candidat sur snapshot officiel, vérifier versions, hash, Recall@K, tests de régression sur questions habituelles, absence de citations obsolètes, cas non répondables et latence acceptable; activer si gates validés. Comparer sur mêmes requêtes sans adapter les seuils sur le test. Échec -> garder ancien index et bloquer docs obsolètes; rollback uniquement vers index compatible avec politique officielle. Résultat `remediation_id,campaign_id,week,old_index_version,candidate_index_version,official_corpus_version,status,before,after,gates,reason,timestamp`, statut `applied|rejected|failed`. Ne pas prétendre que le drift des requêtes a disparu après correction documentaire. A compare trois politiques sur les mêmes scénarios, graines, requêtes et calendrier officiel : `never` (aucune réindexation), `periodic` (période fixée avant le test), `on_alert` (seuils calibrés et alertes F). Utiliser des index/snapshots isolés, réinitialiser l'état entre politiques, et garder le guard actif pour chacune. Comparer qualité factuelle, Recall@K, abstentions, exposition aux hits obsolètes, nombre et durée des réindexations; rapporter les coûts réels mesurés. La comparaison peut être exécutée sur un sous-ensemble annoté en mode déterministe pour limiter le coût. F fournit les mêmes séquences de trafic et le moteur d'alertes; A pilote la comparaison via son notebook 05 et `remediation.py`. Ajouter `policy` aux tags MLflow et utiliser un campaign_id distinct par politique. Les seuils et tests sont figés avant comparaison.

## 10. API et interface web (A : socle/chatbot/corpus; F : monitoring/simulation/dashboard)

Toutes les réponses JSON utilisent snake_case et `schema_version:1` quand applicable. Dates UTC. Les erreurs API suivent `{"detail":{"code":"...","message":"..."}}` (y compris validation personnalisée si nécessaire), HTTP 400/422 validation, 404 absent, 409 conflit, 503 index indisponible. Une abstention normale = HTTP 200; une panne de provider avec fallback valide = HTTP 200. API ne calcule pas ses propres KPI : elle appelle les services A/F et lit les rapports. Frontend ne recalcule pas les métriques; il les affiche, convertit taux en %, distingue 0 de null et présente le scénario/seed/version. Ne pas afficher de résultats d'exemple comme mesurés.

| Méthode / URL | Entrée / sortie |
|---|---|
| GET `/health` | `status,components` (DB, tracking, NLP, index, providers); aucun appel cloud obligatoire |
| GET `/ready` | 200 si index et embedder prêts; 503 sinon; LLM non requis |
| POST `/v1/chat` | `{"query":"...","mode":"deterministic"}` (mode facultatif et soumis à politique cloud) -> Interaction (filtrer texte brut des hits côté public si besoin, garder clés et scores/citations) |
| GET `/v1/providers` | `providers:[{provider,available,model,reason}],default_mode`; aucune clé |
| GET `/v1/monitoring/metrics?campaign_id=...&week=...` | `reports:[...]` filtrés, pas de campagne mélangeée par défaut (dernière campagne terminée, ID retourné) |
| GET `/v1/monitoring/drift?campaign_id=...` | `reports:[...]` avec drift/corpus |
| GET `/v1/monitoring/alerts?campaign_id=...` | `alerts:[...]` |
| POST `/v1/simulation/run` | `scenario` (code ou `all`), `n_queries` 1–1000, `seed`, `intensity` 0–1 (facultatif), `mode` ; 202 avec `campaign_id,status` |
| GET `/v1/simulation/{campaign_id}` | campagne, statut et progression `completed_weeks,total_weeks`; polling JS |
| GET `/v1/corpus/versions` | `official_version,indexed_version,index_version,available_versions` |
| POST `/v1/corpus/reindex` | `{"corpus_version":"v2"}` -> résultat remédiation ou 409; uniquement snapshot validé officiel |

Job de simulation borné dans processus principal (thread/executor à une tâche, pas de conteneur worker); persistance statut dans SQLite, redémarrage marque job interrompu failed; verrou partagé avec remédiation manuelle. Appel réseau/mode cloud explicite, limite nombre de requêtes cloud. Si campagne manuelle isolée nécessaire, restaurer état initial sous verrou; documenter restauration et version. L'API de démo reste locale; endpoints d'administration protégés au minimum par accès local et/ou token configuré, ne jamais distribuer un token secret dans JS. Ne pas exposer sur Internet sans authentification et configuration adéquates. Frontend servi par FastAPI : `/`, `/chatbot`, `/dashboard`, `/simulation`, `/alerts`; assets locaux Chart.js, fetch same-origin, échappement HTML (`textContent`), erreurs visibles, liens MLflow. Dashboard contient vue globale, query/corpus drift, comparaisons, alertes et LLM; la page simulation expose scénario, taille, intensité, mode, statut et déclenchement/rejeu. Page chatbot montre réponse, citations et mode/provider réel, pas seulement demandé.

## 11. Docker, lancement et reproductibilité (A)

Une image CPU Python 3.11, un seul conteneur, deux processus supervisés (Uvicorn sur 8000, MLflow Tracking sur 5000), démarrage propre, gestion SIGTERM et arrêt si un processus critique meurt. L'entrypoint ne réentraîne pas les modèles à chaque lancement et n'exige aucune clé API. Initialisation explicite/idempotente; readiness false si artefacts absents; fournir une commande de bootstrap documentée. Préparer modèle E5 dans l'image ou cache/volume initialisé; vérifier que le mode offline fonctionne après bootstrap (aucun téléchargement implicite). Fixer dépendances après tests de compatibilité Python/CPU et version MLflow compatible tracing. Chart.js fourni localement. Le Dockerfile, .dockerignore, CI ne copient pas de secrets. Utiliser volumes pour persistance des artefacts, DB et cache; les données sources et artefacts nécessaires à bootstrap doivent être accessibles dans image/volume selon README. Exécuter en utilisateur non-root si possible et s'assurer des permissions du volume.

Commandes cibles à tester (PowerShell, depuis la racine) :

```powershell
Copy-Item .env.example .env
# Premier build
 docker build -t rag-sentinel .
# Port localhost uniquement; volume persistant
 docker run -d --name rag-sentinel -p 127.0.0.1:8000:8000 -p 127.0.0.1:5000:5000 --env-file .env -v rag-sentinel-storage:/app/storage rag-sentinel
# Bootstrap si nécessaire, après lancement des services
 docker exec rag-sentinel python -m scripts.initialize
```

A documentera commandes réelles de bootstrap et ordre (download/split/train/index si manquants), et options de campagne. `scripts.initialize` orchestre scripts des deux membres, n'écrase pas les artefacts valides sans option explicite, initialise DB et index v1. Si l'initialisation produit des données hors `/app/storage`, documenter montage ou persistance et permissions. Local : `OLLAMA_BASE_URL=http://host.docker.internal:11434`, `LLAMA_CPP_BASE_URL=http://host.docker.internal:8080` (Docker Desktop; Linux peut nécessiter `--add-host=host.docker.internal:host-gateway`). Serveurs hôte doivent être accessibles depuis Docker, ne pas exposer publiquement. Les LLM locaux ne sont pas installés dans l'image; modèle optionnel et téléchargé séparément. API cloud désactivée par défaut, clés dans `.env` ignoré. Les URLs d'hôte et choix de modèles configurables. MLflow Tracking : `http://127.0.0.1:5000` depuis conteneur, SQLite backend et artefacts sous storage; vérifier configuration de service artefact et accès depuis client. Depuis navigateur `http://localhost:5000`. Aucun conteneur additionnel.

## 12. Tests, critères d'acceptation et planning

### Tests et intégration continue

Tests F : `tests/test_data.py`, `test_nlp.py`, `test_drift.py`, `test_alerts.py` ,`test_simulation.py`, `test_dashboard_api.py`.

Tests A : `tests/test_embeddings.py`, `test_rag.py`, `test_corpus_drift.py`, `test_metrics.py`, `test_evaluation.py`, `test_remediation.py`, `test_llm.py`, `test_storage.py`, `test_tracking.py`, `test_api.py`, `test_e2e.py`.

Les fichiers de tests sont nommés selon les fonctionnalités testées.
Chaque membre reste responsable de ses fichiers de tests.

A possède `test_e2e.py`, F valide les assertions scientifiques.
Les fixtures sont nommées selon leur rôle fonctionnel.
Le fichier `conftest.py` est géré par A avec l'accord de F.

Exécution de tous les tests : `pytest -q`.
Exécution ciblée par fichier : `pytest -q tests/test_rag.py`.
Sélection par fonctionnalité : `pytest -q -k "drift"`.

Tests unitaires déterministes sans clés API, réseau ni téléchargement ; intégrations réelles marquées `integration` et documentées.

Tests de dépendances manquantes, index vide, query invalide, taille k, obsolescence, labels absents, aucun dénominateur, taux limites, mocks pannes/timeouts, fallback volontaire vs subi, isolation des campagnes et idempotence.

CI Python 3.11, lint léger si retenu, tests unitaires et build Docker si possible.

Ne pas masquer les échecs par des `try/except` silencieux.

Validation finale (sans fixer de scores scientifiques inventés) :

- Dataset et split reproductibles, 0 groupe partagé entre splits, provenance et licence documentées; corpus versionné sans fuite de test.
- Modèles NLP comparés avec métriques réelles; seuils documentés; même espace embeddings tout au long de l'expérience.
- Le RAG retourne les sources valides ou s'abstient; après indisponibilité LLM, fallback sur passages valides; test réel au moins d'un LLM si accès disponible, les autres adaptateurs testés par mocks et limites précisées.
- Exécution S1–S8 avec logs, rapports et alertes; montrer drift sans dégradation et drift avec dégradation; démontrer S4/S5 et S6/S7 par rejeu apparié. Rapporter résultats négatifs honnêtement.
- MLflow : runs avec paramètres, métriques, artefacts; traces retrouvables via `trace_id`; aucune donnée sensible ni secret. Dashboard reflète les résultats persistés, erreurs et valeurs null.
- Docker : build + run sur installation propre, bootstrap documenté, chatbot déterministe, API, dashboard et MLflow accessibles, persistance après redémarrage, mode offline vérifié après acquisition des artefacts.
- Tous tests unitaires et intégration prévue exécutés, limitations notées. Rapport et démo reproductibles.

| Période | Farah | Abderrahmane | Point de synchronisation |
|---|---|---|---|
| J1–J2 | Dataset, EDA, split, fixtures | Repo, config, corpus v1 minimal, 10 questions annotées | Socle publié sur main, corpus v1 et 10 questions annotées |
| J3–J5 | NLP, analyse lexicale, OOD | Corpus v2/v3, E5, FAISS, guard, fallback, évaluation retrieval | RAG répond via interface canonique; NLP peut être chargé |
| J6–J8 | Query Drift, scénarios, seuils et alertes | Corpus Drift, KPI, SQLite, MLflow, providers | Campagne déterministe S1–S4 intégrée |
| J9–J11 | S5–S8, dashboard, routes monitoring/simulation, expériences | Remédiation, comparaison des politiques, chatbot/API, Docker, CI | Campagne complète et conteneur unique |
| J12–J14 | Analyse résultats, rapport, préparation orale | Tests E2E, README, démo, rapport commun | Validation finale et soutenance |

Points de synchronisation minimaux : contrat approuvé; corpus v1 + fixtures; NLP artefacts + pipeline; rapports réels + dashboard; campagne finale et Docker. Prioriser P0 si temps limité. Tout changement doit conserver compatibilité ou être accompagné d'une migration convenue. Aucun membre n'est autorisé à modifier seul les choix d'architecture, la propriété des fichiers, la vérité terrain, les KPI ou la politique de confidentialité.
