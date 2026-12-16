"""Build/compare a candidate against the current index; preview by default."""

import argparse
import json
import re
from pathlib import Path

from scripts.calibrate_retrieval import read_validation
from src.evaluation.candidate import collect_validation_interactions, evaluate_candidate
from src.monitoring.remediation import plan_remediation, apply_remediation
from src.simulation.runner import CampaignBusy, campaign_lock


def _name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Invalid report name")
    return value


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-version", required=True, choices=("v1", "v2", "v3"))
    parser.add_argument("--run-name", default="remediation-preview")
    parser.add_argument("--candidate-index-version", help="Reuse an existing immutable candidate")
    parser.add_argument("--calibration-run", help="Reviewed calibration report directory name")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--apply", action="store_true",
                        help="Request activation only if every gate passes; default is preview")
    parser.add_argument("--approve-quality-policy", action="store_true",
                        help="Explicit approval of the recorded experimental quality bounds")
    args = parser.parse_args()

    from src.config import get_settings

    settings = get_settings()
    try:
        with campaign_lock(settings.storage_dir):
            return _run(args, settings, parser)
    except CampaignBusy as exc:
        parser.error(str(exc))


def _run(args, settings, parser):
    from src.rag.embeddings import EmbeddingService
    from src.rag.index_manager import IndexManager
    from src.rag.pipeline import RAGPipeline
    from src.rag.retriever import Retriever

    reports = Path(settings.storage_dir) / "reports"
    output = reports / _name(args.run_name)
    if output.exists():
        parser.error("Run exists; choose a new --run-name")
    annotations, groups, golden, validation_hash, group_hash = read_validation(
        settings.data_dir, [args.official_version])
    calibration = (_read(reports / _name(args.calibration_run) / "report.json")
                   if args.calibration_run else None)
    embedder = EmbeddingService(settings, local_files_only=args.local_files_only)
    manager = IndexManager(embedder, settings=settings, official_version=args.official_version)

    # Le verrou interprocessus est acquis par main. Le verrou du gestionnaire
    # protège aussi l'état dans ce processus. Le mode preview ne publie rien.
    with manager.remediation_lock:
        old = manager.get_active_index()
        official, official_manifest = manager.get_official_snapshot()
        if official_manifest["documents_sha256"] != golden["source_corpora"][args.official_version]["documents_sha256"]:
            raise ValueError("Official snapshot differs from Golden Dataset")
        old_manifest, old_docs = manager.inspect_candidate(old["index_version"])
        if old_manifest["corpus_version"] != old["corpus_version"]:
            raise ValueError("Active pointer and manifest disagree")
        plan = plan_remediation([], official_version=args.official_version, deployed_version=old["corpus_version"])
        plan["old_index_version"] = old["index_version"]
        print("Plan:", plan["action"], "| current:", old["index_version"], flush=True)
        candidate_binding = {}

        def build(version):
            if args.candidate_index_version:
                candidate, _ = manager.inspect_candidate(args.candidate_index_version)
                if candidate["corpus_version"] != version:
                    raise ValueError("Existing candidate does not target official corpus")
            else:
                candidate = manager.build_candidate(version)
            print("Candidate:", candidate["index_version"], "| CURRENT unchanged", flush=True)
            candidate_binding.clear()
            candidate_binding.update(candidate)
            return candidate

        def evaluate(candidate):
            manifest, candidate_docs = manager.inspect_candidate(candidate["index_version"])
            if manifest != candidate:
                raise ValueError("Candidate changed between build and evaluation")
            old_retriever = Retriever(embedder, storage_dir=settings.storage_dir, index_version=old["index_version"])
            new_retriever = Retriever(embedder, storage_dir=settings.storage_dir, index_version=candidate["index_version"])
            # Warm up the exact isolated index; label-free retrieval only.
            for retriever in (old_retriever, new_retriever):
                retriever.search(annotations[0]["query"], settings.top_k)
            old_rag = RAGPipeline(old_retriever, settings=settings, official_corpus_version=args.official_version)
            new_rag = RAGPipeline(new_retriever, settings=settings, official_corpus_version=args.official_version)
            print("Evaluating same validation questions, old then candidate...", flush=True)
            before = collect_validation_interactions(old_rag, annotations, old["index_version"])
            after = collect_validation_interactions(new_rag, annotations, candidate["index_version"])
            return evaluate_candidate(
                annotations, before, after, official_documents=official, indexed_before=old_docs,
                indexed_after=candidate_docs, old_manifest=old_manifest, candidate_manifest=candidate,
                group_by_query=groups, threshold=settings.retrieval_threshold,
                validation_sha256=validation_hash, query_groups_sha256=group_hash,
                raw_top_k=settings.top_k, human_review_status=golden["provenance"]["human_review_status"],
                calibration_report=calibration, quality_policy_approved=args.approve_quality_policy,
                activation_requested=args.apply)

        def activate(index_version):
            if not args.apply:
                raise RuntimeError("Preview cannot activate")
            if manager.get_official_snapshot()[1] != official_manifest:
                raise ValueError("Official snapshot changed after evaluation")
            manager.activate_candidate(index_version, expected_old_index_version=old["index_version"],
                                       expected_manifest=candidate_binding)

        result = apply_remediation(plan, build_candidate=build, evaluate_candidate=evaluate,
                                   activate_candidate=activate)
        observed = manager.get_active_index()
    result.update({
        "plan": plan, "split": "validation", "n_validation_questions": len(annotations),
        "validation_sha256": validation_hash, "query_groups_sha256": group_hash,
        "human_review_status": golden["provenance"]["human_review_status"],
        "configured_retrieval_threshold": settings.retrieval_threshold,
        "candidate_manifest": candidate_binding or None,
        "calibration_run": args.calibration_run,
        "activation_requested": args.apply, "observed_active_index": observed,
        "active_index_changed": old["index_version"] != observed["index_version"],
        "production_config_modified": False,
    })
    output.mkdir(parents=True, exist_ok=False)
    temp = output / ".report.tmp"
    temp.write_bytes((json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    temp.replace(output / "report.json")
    print("Status:", result["status"], "| reason:", result["reason"])
    if result["before"] is not None and result["after"] is not None:
        for key in ("recall_at_5", "stale_retrieval_rate", "abstention_rate", "stale_citation_rate"):
            print(f"{key}: {result['before']['health'][key]} -> {result['after']['health'][key]}")
        for name, gate in result["gates"].items():
            print(f"  {name}: {'PASS' if gate['passed'] else 'BLOCKED'}")
    if result.get("error_type"):
        print("Error type:", result["error_type"])
    print("Active index:", observed["index_version"])
    print("Report:", output / "report.json")


if __name__ == "__main__":
    main()
