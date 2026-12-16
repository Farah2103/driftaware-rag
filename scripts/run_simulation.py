"""Lance une campagne RAG Sentinel isolée, déterministe par défaut."""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path
from uuid import uuid4

from src.llm.base import BaseLLMProvider, PROVIDER_NAMES, ProviderError
from src.simulation.runner import (
    CampaignBusy, SimulationDependencyError, load_science, load_thresholds, run_campaign,
)
from src.simulation.scenarios import load_scenarios

ROOT = Path(__file__).resolve().parents[1]


class SimulatedFailureProvider(BaseLLMProvider):
    """Double local réservé au scénario S08. Aucun accès réseau."""

    def __init__(self, name):
        super().__init__(name, "simulated-outage")

    def is_available(self):
        return True

    def generate(self, prompt, *, timeout_s=15.):
        raise ProviderError("PROVIDER_ERROR")


def make_outage_router():
    """Utilise le routeur existant avec des providers qui échouent réellement."""
    from src.llm.router import LLMRouter
    return LLMRouter([SimulatedFailureProvider(name) for name in PROVIDER_NAMES],
                     allow_cloud_fallback=False)


class CampaignRAG:
    """Sélectionne le RAG injecté pour S08 et persiste une seule fois par requête."""

    supports_simulated_outage = True

    def __init__(self, normal, outage, outage_codes):
        self.normal, self.outage = normal, outage
        self.outage_codes = frozenset(outage_codes)

    def answer(self, query, *, context=None, mode=None):
        service = self.outage if context and context.get("scenario") in self.outage_codes else self.normal
        return service.answer(query, context=context, mode=mode)


def check_inputs(settings, scenarios, *, diagnostic=False):
    """Retourne les blocages sans créer de campagne ni charger E5."""
    errors = []
    try:
        load_science()
    except SimulationDependencyError as exc:
        errors.append(str(exc))
    try:
        load_thresholds(ROOT / "configs" / "monitoring.yaml")
    except (OSError, ValueError, SimulationDependencyError) as exc:
        errors.append(str(exc))
    if settings.retrieval_threshold is None and not diagnostic:
        errors.append("retrieval_threshold non calibré dans la configuration RAG")
    data = Path(settings.data_dir)
    required = [data / "processed" / "train.csv",
                data / "evaluation" / "manifest.json",
                data / "evaluation" / "query_groups.json"]
    for split in sorted({s["split"] for s in scenarios}):
        required.append(data / "evaluation" / f"{split}.jsonl")
        if any(s["split"] == split and s["bitext_fraction"] > 0 for s in scenarios):
            required.append(data / "processed" / f"{split}.csv")
    for version in sorted({s["official_corpus_version"] for s in scenarios}):
        required.extend([data / "corpus" / version / "manifest.json",
                         data / "corpus" / version / "documents.jsonl"])
    errors.extend(f"Fichier absent : {path}" for path in required if not path.is_file())
    for package in ("numpy", "faiss", "sentence_transformers"):
        if importlib.util.find_spec(package) is None:
            errors.append(f"Dépendance Python absente : {package}")
    return errors


def _isolated_manager(settings, embedder, runtime):
    """Copie un index v1 vérifié ou construit le premier index dans le runtime."""
    from src.rag.index_manager import IndexManager
    from src.rag.indexer import activate_index

    isolated = settings.model_copy(update={"storage_dir": runtime})
    manager = IndexManager(embedder, settings=isolated, official_version="v1")
    source = IndexManager(embedder, settings=settings, official_version="v1")
    indexes = Path(settings.storage_dir) / "indexes"
    candidates = []
    for path in sorted(indexes.glob("idx-*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("corpus_version") == "v1":
            candidates.append(path.parent.name)
    if candidates:
        index = candidates[0]
        source.inspect_candidate(index)
        target = runtime / "indexes" / index
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(indexes / index, target)
        manager.inspect_candidate(index)
    else:
        index = manager.build_candidate("v1")["index_version"]
    # Publication initiale dans le répertoire privé de cette campagne seulement.
    if (runtime / "indexes" / "CURRENT.json").exists():
        raise ValueError("Le runtime de campagne possède déjà un index actif")
    activate_index(index, storage_dir=runtime)

    name = os.environ.get("REMEDIATION_CALIBRATION_RUN")
    if name:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
            raise ValueError("Nom de calibration invalide")
        origin = Path(settings.storage_dir) / "reports" / name / "report.json"
        dest = runtime / "reports" / name / "report.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)
    return manager


def make_campaign_rag(settings, embedder, repository, manager, scenarios):
    """Compose les services existants, avec un routeur de panne sans réseau."""
    from src.llm.providers import providers_from_settings
    from src.llm.router import LLMRouter
    from src.rag.persisted import PersistedRAG
    from src.rag.pipeline import RAGPipeline
    from src.rag.retriever import Retriever
    from src.tracking.tracing import RAGTracer, TracedRAG, TracedRetriever, TracedRouter

    isolated = manager.settings
    retriever = Retriever(embedder, storage_dir=isolated.storage_dir)
    tracer = RAGTracer(settings)
    search = TracedRetriever(retriever, tracer)
    normal_router = LLMRouter(providers_from_settings(settings), settings=settings)
    from src.nlp.service import NLPService, NLPAugmentedRAG
    nlp = NLPService(settings, embedder)

    def build(router):
        pipeline = RAGPipeline(search, settings=isolated, official_corpus_version="v1",
                               llm_router=TracedRouter(router, tracer))
        return PersistedRAG(NLPAugmentedRAG(TracedRAG(pipeline, tracer), nlp), repository)

    return CampaignRAG(build(normal_router), build(make_outage_router()),
                       [s["code"] for s in scenarios if s.get("simulate_provider_failure")])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-queries", type=int, default=300)
    parser.add_argument("--mode", choices=("deterministic", "offline"), default="deterministic")
    parser.add_argument("--split", choices=("validation", "test"), default=None)
    parser.add_argument("--bitext-fraction", type=float, default=None)
    parser.add_argument("--campaign-id", default=None)
    parser.add_argument("--through", default="all")
    parser.add_argument("--intensity", type=float, default=None)
    parser.add_argument("--experimental-replay", action="store_true", help="Réindexation de rejeu isolée, jamais approuvée en production")
    parser.add_argument("--check", action="store_true", help="Vérifier sans lancer de campagne")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Autorise un essai dégradé si le seuil retrieval est nul")
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed doit être positif ou nul")
    if not 1 <= args.n_queries <= 1000:
        parser.error("--n-queries doit être entre 1 et 1000")
    from src.config import get_settings
    settings = get_settings()
    scenarios = load_scenarios(ROOT / "configs" / "scenarios.yaml")
    if args.through != "all":
        codes = [s["code"] for s in scenarios]
        if args.through not in codes:
            parser.error("Unknown scenario")
        scenarios = scenarios[:codes.index(args.through)+1]
    if args.intensity is not None:
        if not 0 <= args.intensity <= 1:
            parser.error("--intensity must be 0–1")
        source = scenarios[-1].get("replay_of", scenarios[-1]["code"])
        scenarios = [dict(s, intensity=args.intensity) if s["code"]==source or s.get("replay_of")==source else s for s in scenarios]
    if args.split:
        scenarios = [dict(s, split=args.split) for s in scenarios]
    if args.bitext_fraction is not None:
        if not 0 <= args.bitext_fraction <= 1:
            parser.error("--bitext-fraction must be 0–1")
        scenarios = [dict(s, bitext_fraction=args.bitext_fraction) for s in scenarios]
    errors = check_inputs(settings, scenarios, diagnostic=args.diagnostic)
    if args.diagnostic and settings.retrieval_threshold is None:
        print("Attention : seuil retrieval non calibré. Le guard refusera les sources. "
              "Les résultats seront diagnostiques.", file=sys.stderr)
    if errors:
        print("Campagne non lancée. Éléments manquants ou non configurés :", file=sys.stderr)
        for error in errors:
            print(" -", error, file=sys.stderr)
        return 2
    if args.check:
        print("Contrôles des fichiers et fonctions réussis. E5 sera chargé au lancement.")
        print("Vérifier aussi l'intégration NLP du RAG avant un bilan scientifique.")
        return 0

    from src.rag.embeddings import EmbeddingService
    from src.storage.database import create_database
    from src.storage.repositories import Repository
    from src.tracking.experiment_tracker import ExperimentTracker

    seed = scenarios[0]["seed"] if args.seed is None else args.seed
    campaign_id = args.campaign_id or "CAMP-" + uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", campaign_id):
        parser.error("Invalid campaign id")
    reports = Path(settings.storage_dir) / "reports"
    root = reports / campaign_id
    # Aucun téléchargement implicite du modèle.
    from src.simulation.embedding_cache import CachedEmbedder
    embedder = CachedEmbedder(EmbeddingService(settings, local_files_only=True))
    root.mkdir(parents=True, exist_ok=False)
    runtime = root / "runtime"
    manager = _isolated_manager(settings, embedder, runtime)
    repository = Repository(create_database(settings.database_url))
    rag = make_campaign_rag(settings, embedder, repository, manager, scenarios)
    thresholds = load_thresholds(ROOT / "configs" / "monitoring.yaml")
    options = dict(campaign_id=campaign_id, n_queries=args.n_queries,
                   data_dir=str(settings.data_dir), report_dir=str(reports),
                   lock_dir=str(settings.storage_dir), thresholds=thresholds,
                   diagnostic=args.diagnostic, retrieval_threshold=settings.retrieval_threshold,
                   experimental_replay=args.experimental_replay)
    campaign = run_campaign([dict(s, **options) for s in scenarios], rag=rag,
                            repository=repository, tracker=ExperimentTracker(settings),
                            embedder=embedder, index_manager=manager, seed=seed, mode=args.mode)
    print("Campagne :", campaign["campaign_id"], campaign["status"])
    print("Rapports :", root)
    for warning in campaign["warnings"]:
        print("Attention :", warning)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SimulationDependencyError, CampaignBusy, ValueError, OSError) as exc:
        print("Simulation interrompue :", exc, file=sys.stderr)
        sys.exit(2)
