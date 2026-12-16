"""Orchestration des services existants pour une campagne de trafic fictif."""

import csv
import hashlib
import importlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from uuid import uuid4

import yaml

from src.simulation.traffic_generator import build_rag_context, generate_traffic

_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_LOCK = Lock()
_REQUIRED = {
    "src.nlp.lexical_analysis": ("fit_lexical",),
    "src.monitoring.query_drift": ("compute_query_drift",),
    "src.monitoring.semantic_drift": ("compute_semantic_drift",),
    "src.monitoring.alert_engine": ("evaluate_alerts",),
    "src.monitoring.corpus_drift": ("compute_corpus_drift",),
    "src.monitoring.health_metrics": ("compute_health_metrics",),
    "src.monitoring.llm_metrics": ("compute_llm_metrics",),
}


class SimulationDependencyError(RuntimeError):
    """Un service scientifique requis manque."""


class CampaignBusy(RuntimeError):
    """Une campagne ou une remédiation détient déjà le verrou."""


def load_science():
    """Vérifie les fonctions contractuelles sans charger de modèle."""
    functions, missing = {}, []
    for module_name, names in _REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            missing.append(f"{module_name} ({type(exc).__name__})")
            continue
        for name in names:
            function = getattr(module, name, None)
            if callable(function):
                functions[name] = function
            else:
                missing.append(f"{module_name}.{name}")
    if missing:
        raise SimulationDependencyError("Services manquants : " + ", ".join(missing))
    return SimpleNamespace(**functions)


def load_thresholds(path: Path) -> dict:
    """Charge la configuration entière, avec ses métadonnées de calibration."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or not data:
        raise SimulationDependencyError(f"Configuration de monitoring vide : {path}")
    return data


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _write(path, text):
    """Écrit un fichier complet par remplacement atomique."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def campaign_lock(storage_dir):
    """Verrou interprocessus local, réutilisable par les routes de remédiation."""
    directory = Path(storage_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".rag-simulation.lock"
    token = f"{os.getpid()}:{uuid4().hex}"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise CampaignBusy("Une simulation ou remédiation est déjà en cours") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token)
        yield
    finally:
        if path.exists() and path.read_text(encoding="utf-8") == token:
            path.unlink()


def _training_texts(data_dir):
    path = Path(data_dir) / "processed" / "train.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "query" not in (reader.fieldnames or []):
            raise ValueError(f"Colonne query absente : {path}")
        texts = [row["query"] for row in reader if row["query"] and row["query"].strip()]
    if not texts:
        raise ValueError(f"Entraînement vide : {path}")
    return texts


def _prepare_traffic(scenarios, seed, n_queries):
    """Fige les entrées et réutilise les lignes du scénario source pour un rejeu."""
    traffic = {}
    for scenario in scenarios:
        code = scenario["code"]
        source = scenario.get("replay_of")
        if source:
            if source not in traffic:
                raise ValueError(f"{code}: scénario source absent de la campagne")
            rows = [dict(row, week=scenario["week"], scenario=code,
                         timestamp=scenario["timestamp"]) for row in traffic[source]]
            if any(r["official_corpus_version"] != scenario["official_corpus_version"]
                   for r in rows):
                raise ValueError(f"{code}: snapshot de rejeu différent")
        else:
            rows = generate_traffic(scenario, seed=seed, n_queries=n_queries)
        traffic[code] = rows
    return traffic


def _merge_drift(query, semantic):
    result = {**query, **semantic}
    result["counts"] = {**query.get("counts", {}), **semantic.get("counts", {})}
    return result


def _report(scenario, interactions, truth, reference, reference_embeddings,
            current_embeddings, manager, services, lexical, campaign_id, embedder):
    official, _ = manager.get_official_snapshot()
    active = manager.get_active_index()
    _, indexed = manager.inspect_candidate(active["index_version"])
    annotations = list({(r["query_id"], r["official_corpus_version"]): r for r in truth}.values())
    health = services.compute_health_metrics(interactions, annotations, official_documents=official)
    corpus = services.compute_corpus_drift(
        interactions, official, indexed_documents=indexed,
        reference_interactions=reference, embedder=embedder)
    llm = services.compute_llm_metrics(interactions)
    query = services.compute_query_drift(reference, interactions, lexical_vectorizer=lexical)
    semantic = services.compute_semantic_drift(reference_embeddings, current_embeddings, seed=scenario["seed"])
    drift = _merge_drift(query, semantic)
    from src.nlp.topic_discovery import discover_topics
    drift["topics"] = discover_topics([r["query"] for r in interactions], current_embeddings, seed=scenario["seed"])
    evaluation = {key: health.get(key) for key in (
        "recall_at_5", "precision_at_5", "hit_rate_at_5", "mrr_at_5", "citation_precision")}
    nlp_states = {row.get("nlp_status") for row in interactions}
    nlp_status = ("ready" if nlp_states == {"ready"} else
                  "unavailable" if nlp_states == {"unavailable"} else "partial")
    counts = {}
    for group, values in (("health", health), ("drift", drift), ("corpus", corpus), ("llm", llm)):
        for key, value in values.get("counts", {}).items():
            if key in counts and counts[key] != value:
                counts[f"{group}.{key}"] = value
            else:
                counts[key] = value
    return {
        "schema_version": 1, "campaign_id": campaign_id, "week": scenario["week"],
        "phase": scenario["phase"], "scenario": scenario["code"], "reference_week": 1,
        "official_corpus_version": scenario["official_corpus_version"],
        "indexed_corpus_version": active["corpus_version"], "index_version": active["index_version"],
        "n_queries": len(interactions), "nlp_status": nlp_status,
        "health": health, "drift": drift, "corpus": corpus,
        "evaluation": evaluation, "llm": llm, "counts": counts, "alerts": [],
        "tracking_run_id": None,
    }


def _remediate(manager, repository, alerts, campaign_id, week):
    from src.monitoring.remediation_service import RemediationService
    return RemediationService(manager, repository).run_for_alerts(
        alerts, campaign_id=campaign_id, week=week)


def _validate(scenarios, mode):
    if mode not in {"deterministic", "offline", "local_first", "cloud_first"}:
        raise ValueError("Mode invalide")
    if not scenarios or scenarios[0]["code"] != "baseline" or scenarios[0]["week"] != 1:
        raise ValueError("La campagne doit commencer par baseline en S01")
    seen, previous = set(), 0
    for s in scenarios:
        if s["code"] in seen or s["week"] <= previous:
            raise ValueError("Scénarios dupliqués ou désordonnés")
        if s.get("replay_of") and s["replay_of"] not in seen:
            raise ValueError("Le scénario source du rejeu doit précéder le rejeu")
        seen.add(s["code"])
        previous = s["week"]


def run_campaign(scenarios: list[dict], *, rag, repository, tracker, embedder,
                 index_manager, seed: int = 42, mode: str = "deterministic") -> dict:
    """Exécute une campagne sur un gestionnaire d'index isolé.

    Le RAG injecté persiste chaque interaction. Pour S08, il doit annoncer
    supports_simulated_outage et utiliser des providers défaillants injectés.
    Les scénarios portent les options d'exécution ajoutées par la composition.
    """
    _validate(scenarios, mode)
    first = scenarios[0]
    if any(s.get("simulate_provider_failure") for s in scenarios) and not getattr(
            rag, "supports_simulated_outage", False):
        raise ValueError("S08 exige un RAG avec providers de panne injectés")
    services = load_science()
    thresholds = first.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise SimulationDependencyError("Configuration de monitoring manquante")
    n_queries = first.get("n_queries", 300)
    data_dir = Path(first.get("data_dir", _ROOT / "data"))
    report_root = Path(first["report_dir"]).resolve()
    campaign_id = first.get("campaign_id") or "CAMP-" + uuid4().hex
    import re
    if not isinstance(campaign_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", campaign_id):
        raise ValueError("Identifiant de campagne invalide")
    root = report_root / campaign_id
    # L'index actif d'origine ne doit jamais être la cible de cette campagne.
    if Path(index_manager.settings.storage_dir).resolve() != root / "runtime":
        raise ValueError("Le gestionnaire doit utiliser report_dir/campaign_id/runtime")
    if not _LOCAL_LOCK.acquire(blocking=False):
        raise CampaignBusy("Une campagne est déjà en cours")
    try:
        with campaign_lock(first["lock_dir"]):
            lock = index_manager.remediation_lock
            if not lock.acquire(blocking=False):
                raise CampaignBusy("Une remédiation est déjà en cours")
            try:
                return _execute(scenarios, rag, repository, tracker, embedder, index_manager,
                                seed, mode, services, thresholds, n_queries, data_dir, root, campaign_id)
            finally:
                lock.release()
    finally:
        _LOCAL_LOCK.release()


def _execute(scenarios, rag, repository, tracker, embedder, manager, seed, mode,
             services, thresholds, n_queries, data_dir, root, campaign_id):
    from src.storage.repositories import redact

    if repository.get_campaign(campaign_id) or any(root.glob("weekly_*.json")):
        raise ValueError("Identifiant de campagne déjà utilisé")
    if manager.get_active_index()["corpus_version"] != "v1":
        raise ValueError("La campagne doit démarrer sur un index v1 isolé")
    lexical = services.fit_lexical(_training_texts(data_dir))
    resolved = [dict(s, data_dir=str(data_dir), seed=seed) for s in scenarios]
    traffic = _prepare_traffic(resolved, seed, n_queries)
    traffic_dir = data_dir / "traffic" / campaign_id
    traffic_dir.mkdir(parents=True, exist_ok=False)
    root.mkdir(parents=True, exist_ok=True)
    campaign = {
        "schema_version": 1, "campaign_id": campaign_id, "status": "running",
        "seed": seed, "started_at": _now(), "finished_at": None, "reports": [],
        "remediations": [], "error_code": None, "completed_weeks": 0,
        "total_weeks": len(resolved), "warnings": [],
        "configuration": {"n_queries": n_queries, "mode": mode, "thresholds": thresholds,
                          "diagnostic": bool(scenarios[0].get("diagnostic", False)),
                          "retrieval_threshold": scenarios[0].get("retrieval_threshold"),
                          "experimental_replay": bool(scenarios[0].get("experimental_replay")),
                          "scenarios": [{k: s.get(k) for k in (
                              "code", "week", "split", "selection", "intensity",
                              "bitext_fraction", "official_corpus_version", "phase",
                              "simulate_provider_failure")} for s in resolved]},
    }
    if scenarios[0].get("experimental_replay"):
        campaign["warnings"].append("Reindexation expérimentale en runtime isolé; gates de production non approuvés")
    if scenarios[0].get("diagnostic", False):
        campaign["warnings"].append("Campagne diagnostique : ne pas utiliser comme bilan validé")
        if scenarios[0].get("retrieval_threshold") is None:
            campaign["warnings"].append("Seuil retrieval non calibré : aucune source acceptée par le guard")
    if resolved[0].get("bitext_fraction", 0) == 0:
        campaign["warnings"].append("Référence sans trafic Bitext traité")
    repository.save_campaign(campaign)
    reference = reference_embeddings = None
    previous_alerts = {}
    try:
        _write(root / "campaign.json", _json(redact(campaign)) + "\n")
        # Les fichiers de trafic contiennent la vérité terrain et restent hors du RAG.
        for s in resolved:
            rows = traffic[s["code"]]
            _write(traffic_dir / f"S{s['week']:02d}.jsonl",
                   "".join(_json(redact(row)) + "\n" for row in rows))
        for s in resolved:
            source = s.get("replay_of")
            if source:
                old_alerts = previous_alerts[source]
                actionable = [a for a in old_alerts if a.get("status", "open") != "resolved"
                              and a.get("code") in {"KNOWLEDGE_GAP", "CORPUS_STALE"}]
                if actionable:
                    # La décision appartient à la semaine qui a produit les alertes.
                    source_week = next(x["week"] for x in resolved if x["code"] == source)
                    if scenarios[0].get("experimental_replay"):
                        from src.simulation.experimental_replay import replay_reindex
                        result = replay_reindex(manager, repository, campaign_id=campaign_id, week=source_week, root=root)
                    else:
                        result = _remediate(manager, repository, actionable, campaign_id, source_week)
                    campaign["remediations"].append(result)
                    if result["status"] != "applied":
                        campaign["warnings"].append(f"{s['code']}: correction {result['status']}")
                else:
                    campaign["warnings"].append(f"{s['code']}: aucune alerte de correction exploitable")
            manager.set_official_version(s["official_corpus_version"])
            expected = s.get("initial_index_corpus_version")
            actual = manager.get_active_index()["corpus_version"]
            if not source and expected and actual != expected:
                campaign["warnings"].append(f"{s['code']}: index {actual}, attendu {expected}")
            rows = traffic[s["code"]]
            requested = s["requested_mode"] if s.get("simulate_provider_failure") else mode
            if s.get("simulate_provider_failure") and requested == "deterministic":
                raise ValueError("Une panne simulée exige un mode LLM")
            interactions = []
            embeddings = embedder.encode_queries([r["query"] for r in rows])
            for row in rows:
                context = build_rag_context(row, campaign_id=campaign_id, request_id="REQ-" + uuid4().hex)
                record = rag.answer(row["query"], context=context, mode=requested)
                if any(record.get(k) != v for k, v in context.items()):
                    raise ValueError("Le RAG a modifié les métadonnées de la requête")
                interactions.append(record)
            if s.get("simulate_provider_failure"):
                attempts = [a for row in interactions for a in row.get("provider_attempts", [])]
                if not attempts:
                    campaign["warnings"].append(f"{s['code']}: aucune tentative LLM, panne non observée")
                elif any(a.get("status") != "error" for a in attempts):
                    raise ValueError("Un provider a réussi pendant la panne simulée")
            if reference is None:
                reference, reference_embeddings = interactions, embeddings
            if any(r.get("nlp_status") == "unavailable" for r in interactions):
                if "Prédictions NLP indisponibles pour certaines interactions" not in campaign["warnings"]:
                    campaign["warnings"].append("Prédictions NLP indisponibles pour certaines interactions")
            # Les labels restent dans truth, jamais dans l'appel rag.answer.
            report = _report(s, interactions, rows, reference, reference_embeddings,
                             embeddings, manager, services, lexical, campaign_id, embedder)
            if scenarios[0].get("diagnostic", False):
                report["diagnostic"] = True
            report["experimental_replay"] = bool(scenarios[0].get("experimental_replay"))
            report["alerts"] = services.evaluate_alerts(report, thresholds)
            previous_alerts[s["code"]] = report["alerts"]
            report["traffic_sha256"] = hashlib.sha256(_json(redact(rows)).encode("utf-8")).hexdigest()
            report["simulated_provider_failure"] = bool(s.get("simulate_provider_failure"))
            phase = s["phase"]
            stem = f"{s['week']:02d}_{phase}"
            path = root / f"weekly_{stem}.json"
            _write(path, _json(redact(report)) + "\n")
            _write(root / f"query_{stem}.json", _json(redact(report["drift"])) + "\n")
            _write(root / f"alerts_{stem}.json", _json(redact(report["alerts"])) + "\n")
            run_id = None
            if tracker is not None:
                metrics = {f"{group}.{key}": value
                           for group in ("health", "drift", "corpus", "evaluation", "llm")
                           for key, value in report[group].items()
                           if key not in {"schema_version", "n_queries", "n_successful", "n_errors"}
                           and type(value) in (int, float) and math.isfinite(value)}
                try:
                    run_id = tracker.log_run(
                        "traffic-simulation", f"{campaign_id}-S{stem}",
                        params={"n_queries": len(rows), "mode": requested,
                                "selection": s["selection"], "intensity": s["intensity"],
                                "split": s["split"], "bitext_fraction": s["bitext_fraction"]},
                        metrics=metrics, artifacts=[path],
                        tags={"campaign_id": campaign_id, "week": s["week"], "phase": phase,
                              "index_version": report["index_version"],
                              "corpus_version": report["official_corpus_version"], "seed": seed})
                except Exception:
                    # Le rapport local est déjà écrit. Le suivi reste dégradé.
                    run_id = None
            report["tracking_run_id"] = run_id
            report["tracking_status"] = "recorded" if run_id else "degraded"
            if not run_id and "MLflow indisponible ou non configuré" not in campaign["warnings"]:
                campaign["warnings"].append("MLflow indisponible ou non configuré")
            _write(path, _json(redact(report)) + "\n")
            repository.save_report(report)
            repository.save_alerts(report["alerts"])
            campaign["reports"].append({"week": s["week"], "phase": phase, "file": path.name})
            campaign["completed_weeks"] += 1
            repository.save_campaign(campaign)
            _write(root / "campaign.json", _json(redact(campaign)) + "\n")
        campaign["status"] = "completed"
    except Exception as exc:
        campaign.update(status="failed", error_code=type(exc).__name__)
        raise
    finally:
        campaign["finished_at"] = _now()
        repository.save_campaign(campaign)
        _write(root / "campaign.json", _json(redact(campaign)) + "\n")
    return campaign
