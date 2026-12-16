"""Compare remediation policies on identical, frozen weekly traffic."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from time import perf_counter
from uuid import uuid4

POLICIES = ("never", "periodic", "on_alert")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def policy_trigger(policy, *, week, period, alerts):
    if policy not in POLICIES or type(week) is not int or week < 1:
        raise ValueError("Invalid policy or week")
    if type(period) is not int or period < 1:
        raise ValueError("Period must be a positive integer")
    if policy == "never":
        return False
    if policy == "periodic":
        return week > 1 and (week - 1) % period == 0
    return any(a.get("status", "open") != "resolved" and
               a.get("code") in ("CORPUS_STALE", "KNOWLEDGE_GAP")
               for a in alerts)


@dataclass
class Runtime:
    manager: object
    repository: object
    service: object
    rag: object


class _SettingsView:
    def __init__(self, original, storage_dir):
        self._original = original
        self.storage_dir = storage_dir

    def __getattr__(self, name):
        return getattr(self._original, name)


class IsolatedRuntime:
    """Copy the initial immutable index into a fresh policy-specific directory."""
    def __init__(self, source_manager, directory, policy, calibration_runs=None):
        self.source = source_manager
        self.directory = Path(directory)
        self.policy = policy
        self.calibration_runs = calibration_runs

    @contextmanager
    def open(self):
        from src.rag.index_manager import IndexManager
        from src.rag.indexer import activate_index
        from src.storage.database import create_database
        from src.storage.repositories import Repository
        from src.monitoring.remediation_service import RemediationService
        from src.rag.retriever import Retriever
        from src.rag.pipeline import RAGPipeline

        # Caller must not publish to the source while preparing the comparison.
        with self.source.remediation_lock:
            pointer = self.source.get_active_index()
            index = pointer["index_version"]
            self.source.inspect_candidate(index)
            source_root = Path(self.source.settings.storage_dir)
            self.directory.mkdir(parents=True, exist_ok=False)
            target = self.directory / "indexes" / index
            target.parent.mkdir(parents=True)
            shutil.copytree(source_root / "indexes" / index, target)
            # Copy only the configured calibration report, if present.
            import os
            names = (self.calibration_runs.values() if self.calibration_runs is not None
                     else [os.environ.get("REMEDIATION_CALIBRATION_RUN")])
            for name in set(names) - {None, ""}:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
                    raise ValueError("Invalid calibration report name")
                dest = self.directory / "reports" / name
                dest.mkdir(parents=True)
                shutil.copy2(source_root / "reports" / name / "report.json", dest / "report.json")
        settings = _SettingsView(self.source.settings, self.directory)
        manager = IndexManager(self.source.embedder, settings=settings,
                               official_version=pointer["corpus_version"])
        manager.inspect_candidate(index)
        activate_index(index, storage_dir=self.directory)
        db = self.directory / "app.db"
        repo = Repository(create_database("sqlite:///" + db.resolve().as_posix()))
        service = RemediationService(manager, repo, policy=self.policy,
                                     calibration_runs=self.calibration_runs)
        retriever = Retriever(manager.embedder, storage_dir=self.directory)
        rag = RAGPipeline(retriever, settings=settings,
                          official_corpus_version=pointer["corpus_version"])
        yield Runtime(manager, repo, service, rag)


def compare_policies(weeks, *, source_manager, replay_week, output_dir,
                     seed=42, period=2, campaign_id=None, tracker=None,
                     calibration_runs=None, runtime_factory=None):
    """Replay frozen weeks with a callback from the simulation owner.

    Each week is {week: int, official_version: str, traffic: JSON value}.
    replay_week(runtime, week, phase, campaign_id, seed) returns
    {alerts: list[dict], metrics: dict}. It must keep labels out of predictions.
    """
    weeks = deepcopy(list(weeks))
    if not weeks or [w["week"] for w in weeks] != list(range(1, len(weeks) + 1)):
        raise ValueError("Weeks must be consecutive, starting at 1")
    if type(period) is not int or period < 1:
        raise ValueError("Invalid period")
    for week in weeks:
        if not re.fullmatch(r"v[1-9][0-9]*", week["official_version"]):
            raise ValueError("Invalid official version")
    fingerprints = [sha256(_json(w["traffic"]).encode()).hexdigest() for w in weeks]
    campaign_id = campaign_id or "comparison-" + uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", campaign_id):
        raise ValueError("Invalid campaign ID")
    if runtime_factory is None:
        runtime_factory = lambda source, directory, policy: IsolatedRuntime(
            source, directory, policy, calibration_runs=calibration_runs)
    with source_manager.remediation_lock:
        initial_index = source_manager.get_active_index()["index_version"]
    root = Path(output_dir) / campaign_id
    root.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "campaign_id": campaign_id, "seed": seed,
              "period": period, "initial_index": initial_index, "policies": {}}

    for policy in POLICIES:
        policy_id = f"{campaign_id}-{policy}"
        rows = []
        attempts = applied = 0
        remediation_ms = 0.0
        started = perf_counter()
        with runtime_factory(source_manager, root / policy, policy).open() as runtime:
            if runtime.manager.get_active_index()["index_version"] != initial_index:
                raise ValueError("Source index changed during comparison setup")
            for week, fingerprint in zip(weeks, fingerprints):
                number = week["week"]
                runtime.manager.set_official_version(week["official_version"])
                before_index = runtime.manager.get_active_index()["index_version"]
                before = replay_week(runtime, deepcopy(week), "before", policy_id, seed)
                alerts = before["alerts"]
                triggered = policy_trigger(policy, week=number, period=period, alerts=alerts)
                result = None
                if triggered:
                    attempts += 1
                    t = perf_counter()
                    if policy == "periodic":
                        result = runtime.service.reindex(week["official_version"],
                                                         campaign_id=policy_id, week=number)
                    else:
                        # Only actionable alerts trigger this policy. The service
                        # performs its own plan and quality checks.
                        result = runtime.service.run_for_alerts(
                            alerts, campaign_id=policy_id, week=number)
                    remediation_ms += (perf_counter() - t) * 1000
                    applied += int(result["status"] == "applied")
                after_index = runtime.manager.get_active_index()["index_version"]
                after = (replay_week(runtime, deepcopy(week), "after", policy_id, seed)
                         if after_index != before_index else before)
                rows.append({"week": number, "official_version": week["official_version"],
                             "traffic_sha256": fingerprint, "index_before": before_index,
                             "index_after": after_index, "metrics_before": before["metrics"],
                             "metrics_after": after["metrics"], "alerts": alerts,
                             "remediation": result})
        summary = {"campaign_id": policy_id, "attempts": attempts, "applied": applied,
                   "remediation_duration_ms": remediation_ms,
                   "duration_ms": (perf_counter() - started) * 1000}
        report["policies"][policy] = {"summary": summary, "weeks": rows}
        if tracker is not None:
            run_id = tracker.log_run("remediation", policy_id,
                params={"policy": policy, "period": period, "seed": seed},
                metrics={k: v for k, v in summary.items() if type(v) in (int, float)},
                artifacts=[], tags={"policy": policy, "campaign_id": policy_id, "seed": seed})
            report["policies"][policy]["tracking_run_id"] = run_id
    # Exclusive creation prevents overwriting an earlier comparison.
    with (root / "report.json").open("x", encoding="utf-8") as handle:
        handle.write(_json(report) + "\n")
    return report


def make_replay(*, annotations, enrich_report, evaluate_alerts, thresholds):
    """Build a replay adapter for frozen traffic and externally calibrated alerts.

    annotations are separate from traffic. enrich_report supplies F's drift
    metrics using the frozen S01 reference and returns a drift dictionary.
    """
    from src.evaluation._common import index_truth, join_key
    from src.evaluation.retrieval import evaluate_retrieval
    from src.evaluation.generation import evaluate_generation
    from src.monitoring.health_metrics import compute_health_metrics
    from src.monitoring.corpus_drift import compute_corpus_drift

    annotations = list(annotations)
    truth = index_truth(annotations)
    labels = {join_key(a): a for a in annotations}

    def replay(runtime, week, phase, campaign_id, seed):
        version = week["official_version"]
        official, _ = runtime.manager.get_official_snapshot()
        pointer = runtime.manager.get_active_index()
        _, indexed = runtime.manager.inspect_candidate(pointer["index_version"])
        interactions, selected = [], []
        for item in week["traffic"]:
            key = (item["query_id"], version)
            if key not in truth:
                raise ValueError("Missing annotation for a traffic query")
            context = {"query_id": item["query_id"], "campaign_id": campaign_id,
                       "week": week["week"], "official_corpus_version": version}
            for field in ("timestamp", "scenario"):
                if field in item:
                    context[field] = item[field]
            # Only query and allowed metadata enter the RAG.
            row = runtime.rag.answer(item["query"], context=context, mode="deterministic")
            runtime.repository.save_interaction(row)
            interactions.append(row)
            selected.append(labels[key])

        # Traffic may repeat a query. Each annotation is indexed only once.
        selected = list({join_key(a): a for a in selected}.values())
        health = compute_health_metrics(interactions, selected, official_documents=official)
        corpus = compute_corpus_drift(interactions, official, indexed_documents=indexed)
        evaluation = {**evaluate_retrieval(interactions, selected, k=5),
                      **evaluate_generation(interactions, selected)}
        report = {"schema_version": 1, "campaign_id": campaign_id,
                  "week": week["week"], "phase": phase,
                  "scenario": week.get("scenario"), "reference_week": 1,
                  "official_corpus_version": version,
                  "indexed_corpus_version": pointer["corpus_version"],
                  "index_version": pointer["index_version"], "n_queries": len(interactions),
                  "health": health, "corpus": corpus, "evaluation": evaluation,
                  "llm": {}, "counts": health.get("counts", {}), "tracking_run_id": None}
        report["drift"] = enrich_report(report, interactions, week, phase)
        alerts = evaluate_alerts(report, thresholds)
        report["alerts"] = alerts
        runtime.repository.save_report(report)
        runtime.repository.save_alerts(alerts)
        metrics = {"recall_at_5": health.get("recall_at_5"),
                   "abstention_rate": health.get("abstention_rate"),
                   "correct_abstention_rate": health.get("correct_abstention_rate"),
                   "stale_retrieval_rate": corpus.get("stale_retrieval_rate"),
                   "citation_precision": evaluation.get("citation_precision"),
                   "error_rate": health.get("error_rate"),
                   "latency_p95_ms": health.get("latency_p95_ms")}
        return {"alerts": alerts, "metrics": metrics}

    return replay
