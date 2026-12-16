"""Coordinate corpus remediation, validation, persistence and tracking."""
import json
import logging
import os
import re
from pathlib import Path

from src.monitoring.remediation import plan_remediation, apply_remediation
from src.storage.database import StorageError

log = logging.getLogger(__name__)


class RemediationService:
    """Share the manager across manual requests and the simulation runner.

    One process must own index publication. Quality approval and calibration
    references are server settings, never values accepted from an API caller.
    """
    def __init__(self, manager, repository, *, policy=None, calibration_runs=None):
        self.manager = manager
        self.repository = repository
        self.policy = policy
        self.calibration_runs = calibration_runs

    def versions(self):
        with self.manager.remediation_lock:
            active = self.manager.get_active_index()
            root = Path(self.manager.settings.data_dir) / "corpus"
            available = sorted(p.name for p in root.iterdir()
                               if p.is_dir() and re.fullmatch(r"v[1-9][0-9]*", p.name)
                               and (p / "manifest.json").is_file())
            return {"official_version": self.manager.official_version,
                    "indexed_version": active["corpus_version"],
                    "index_version": active["index_version"],
                    "available_versions": available}

    def run_for_alerts(self, alerts, *, campaign_id=None, week=None):
        """Entry point for the campaign runner. Trigger only from actual alerts."""
        with self.manager.remediation_lock:
            old = self.manager.get_active_index()
            plan = plan_remediation(alerts, official_version=self.manager.official_version,
                                    deployed_version=old["corpus_version"])
            if campaign_id is not None and plan["campaign_id"] not in (None, campaign_id):
                raise ValueError("Campaign mismatch")
            if week is not None and plan["week"] not in (None, week):
                raise ValueError("Week mismatch")
            plan.update(old_index_version=old["index_version"],
                        campaign_id=campaign_id or plan["campaign_id"],
                        week=week if week is not None else plan["week"])
            return self._execute(plan, old)

    def reindex(self, version, *, campaign_id=None, week=None):
        """Manual request for the currently official snapshot."""
        with self.manager.remediation_lock:
            if version != self.manager.official_version:
                raise ValueError("Requested corpus is not the official snapshot")
            old = self.manager.get_active_index()
            plan = {"schema_version": 1, "action": "reindex", "should_reindex": True,
                    "reason": "manual_reindex", "alert_codes": [],
                    "official_corpus_version": version,
                    "deployed_corpus_version": old["corpus_version"],
                    "old_index_version": old["index_version"], "campaign_id": campaign_id, "week": week}
            return self._execute(plan, old)

    def _execute(self, plan, old):
        # Lazy imports keep alert planning and unit tests lightweight.
        from scripts.calibrate_retrieval import read_validation
        from src.evaluation.candidate import collect_validation_interactions, evaluate_candidate
        from src.rag.pipeline import RAGPipeline
        from src.rag.retriever import Retriever

        manager = self.manager
        settings = manager.settings
        version = plan["official_corpus_version"]
        binding = {}
        official_manifest = None

        def build(target):
            nonlocal official_manifest
            # Verify the validation corpus before building any candidate.
            _, official_manifest = manager.get_official_snapshot()
            _, _, golden, _, _ = read_validation(settings.data_dir, [target])
            if official_manifest["documents_sha256"] != golden["source_corpora"][target]["documents_sha256"]:
                raise ValueError("Official corpus differs from annotated snapshot")
            candidate = manager.build_candidate(target)
            binding.update(candidate)
            return candidate

        def evaluate(candidate):
            annotations, groups, golden, val_sha, group_sha = read_validation(settings.data_dir, [version])
            official, manifest = manager.get_official_snapshot()
            if manifest != official_manifest:
                raise ValueError("Official snapshot changed")
            old_manifest, old_docs = manager.inspect_candidate(old["index_version"])
            new_manifest, new_docs = manager.inspect_candidate(candidate["index_version"])
            if new_manifest != candidate or old_manifest["corpus_version"] != old["corpus_version"]:
                raise ValueError("Index manifest changed")
            calibration = None
            name = (self.calibration_runs.get(version) if self.calibration_runs is not None
                    else os.environ.get("REMEDIATION_CALIBRATION_RUN"))
            if name:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
                    raise ValueError("Invalid calibration report name")
                calibration = json.loads((Path(settings.storage_dir) / "reports" / name /
                                          "report.json").read_text(encoding="utf-8"))
            results = []
            for index in (old["index_version"], candidate["index_version"]):
                retriever = Retriever(manager.embedder, storage_dir=settings.storage_dir, index_version=index)
                rag = RAGPipeline(retriever, settings=settings, official_corpus_version=version)
                results.append(collect_validation_interactions(rag, annotations, index))
            # A reviewed golden dataset and matching calibrated report are also
            # required by evaluate_candidate. This flag alone cannot approve an index.
            return evaluate_candidate(
                annotations, results[0], results[1], official_documents=official,
                indexed_before=old_docs, indexed_after=new_docs, old_manifest=old_manifest,
                candidate_manifest=candidate, group_by_query=groups,
                threshold=settings.retrieval_threshold, validation_sha256=val_sha,
                query_groups_sha256=group_sha, raw_top_k=settings.top_k,
                human_review_status=golden["provenance"]["human_review_status"],
                calibration_report=calibration,
                quality_policy_approved=os.environ.get("REMEDIATION_QUALITY_POLICY_APPROVED") == "true",
                activation_requested=True)

        def activate(index):
            if manager.get_official_snapshot()[1] != official_manifest:
                raise ValueError("Official snapshot changed")
            manager.activate_candidate(index, expected_old_index_version=old["index_version"],
                                       expected_manifest=binding)

        result = apply_remediation(plan, build_candidate=build, evaluate_candidate=evaluate,
                                   activate_candidate=activate)
        # Persist even rejected and failed attempts. If this fails, the caller
        # must inspect CURRENT before retrying because publication may have occurred.
        try:
            self.repository.save_remediation(result)
        except StorageError:
            log.error("Remediation audit failed; inspect active index before retrying")
            raise
        run_id = None
        try:
            from src.tracking.experiment_tracker import ExperimentTracker
            metrics = {"duration_ms": result.get("duration_ms"),
                       "build_duration_ms": result.get("build_duration_ms"),
                       "evaluation_duration_ms": result.get("evaluation_duration_ms")}
            for phase in ("before", "after"):
                health = (result.get(phase) or {}).get("health", {})
                for key in ("recall_at_5", "stale_citation_rate", "abstention_rate"):
                    metrics[f"{phase}.{key}"] = health.get(key)
            run_id = ExperimentTracker(settings).log_run(
                "remediation", result["remediation_id"],
                params={"status": result["status"], "reason": result["reason"]},
                metrics=metrics, artifacts=[],
                tags={"corpus_version": version, "index_version": old["index_version"],
                      "candidate_index_version": result.get("candidate_index_version") or "none",
                      "campaign_id": plan.get("campaign_id") or "manual",
                      "week": plan.get("week") or "none",
                      "policy": self.policy or "manual"})
        except Exception:
            log.warning("Remediation tracking unavailable")
        try:
            self.repository.set_state("remediation_tracking", {
                "remediation_id": result["remediation_id"],
                "status": "recorded" if run_id else "degraded",
                "run_id": run_id,
            })
        except StorageError:
            log.warning("Cannot persist remediation tracking status")
        return result
