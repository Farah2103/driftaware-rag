"""Evaluate a frozen experimental hybrid policy with live E5/FAISS, validation only."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.calibrate_retrieval import read_validation
from scripts.diagnose_corpus_drift import _snapshot, _safe_name, verify_index_source
from src.evaluation._common import index_truth, join_key, pair, ratio
from src.evaluation.candidate import collect_validation_interactions
from src.evaluation.generation import evaluate_generation
from src.evaluation.retrieval import evaluate_retrieval
from src.monitoring.health_metrics import compute_health_metrics
from src.rag.reranking_policy import ExperimentalRerankingPolicy


def expected_citations(path, policy_id, cutoff, labels):
    """Reconstruct expected final decisions from Step 18, without re-tuning."""
    expected = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["policy_id"] != policy_id:
            continue
        key = row["query_id"], row["official_version"]
        if key in expected:
            raise ValueError("Duplicate replay decision")
        score = row["selected_raw_e5_score"]
        cid = row["selected_chunk_id"]
        if (cid is None) != (score is None):
            raise ValueError("Inconsistent Step 18 decision")
        expected[key] = cid if score is not None and score >= cutoff else None
    if set(expected) != {join_key(r) for r in labels}:
        raise ValueError("Incomplete Step 18 decisions")
    return expected


def summarize_validation(rows, labels, groups, official, report, expected):
    """Assess actual source selection and compare with frozen replay outcomes."""
    truth = index_truth(labels)
    actual = {}
    decisions = []
    n_answers = correct = wrong_unanswerable = errors = 0
    answered_groups = set()
    for r in rows:
        key = join_key(r)
        if key not in truth or key in actual:
            raise ValueError("Unexpected or duplicate pipeline interaction")
        answerable, gold = truth[key]
        citation_id = None
        if r["status"] == "error":
            errors += 1
        elif r["status"] != "ok":
            raise ValueError("Unexpected interaction status")
        elif r["generation_mode"] == "abstention":
            if r["citations"] or r["accepted_chunk_ids"]:
                raise ValueError("Abstention must not cite or accept a source")
        elif r["generation_mode"] == "fallback":
            if len(r["citations"]) != 1:
                raise ValueError("Expected single-source fallback")
            citation = r["citations"][0]
            citation_id = citation["chunk_id"]
            if r["accepted_chunk_ids"] != [citation_id]:
                raise ValueError("Selected source and accepted source differ")
            n_answers += 1
            correct += int(pair(citation) in gold)
            wrong_unanswerable += int(not answerable)
            answered_groups.add(groups[key[0]])
        else:
            raise ValueError("Unexpected generation mode")
        actual[key] = citation_id
        decisions.append({"query_id": key[0], "official_corpus_version": key[1],
                          "expected_chunk_id": expected[key], "actual_chunk_id": citation_id,
                          "status": r["status"], "abstention_reason": r["abstention_reason"],
                          "matches_replay": r["status"] == "ok" and citation_id == expected[key]})
    if set(actual) != set(truth) or set(actual) != set(expected):
        raise ValueError("Incomplete validation interactions")
    answerable_count = sum(a for a, _ in truth.values())
    risk = ratio(n_answers - correct, n_answers)
    support = len(answered_groups)
    policy = report["policy_search"]
    health = compute_health_metrics(rows, labels, official_documents=official)
    selected = report["selected_policy"]["selected"]
    actual_counts = {
        "n_emitted": n_answers, "n_relevant_source_answers": correct,
        "n_wrong_source_answers": n_answers - correct,
        "n_wrong_unanswerable_answers": wrong_unanswerable,
        "n_answered_groups": support, "wrong_source_rate": risk,
        "correct_source_coverage": ratio(correct, answerable_count),
    }
    mismatches = sum(not r["matches_replay"] for r in decisions)
    gates = {
        "technical_success": errors == 0,
        "replay_decisions_match": mismatches == 0,
        "replay_metrics_match": all(selected[k] == v for k, v in actual_counts.items()),
        "wrong_source_rate": risk is not None and risk <= policy["max_wrong_source_rate"],
        "minimum_group_support": support >= policy["min_answer_groups"],
        "citation_safety": (health["stale_citation_rate"] == 0
                            and health["accepted_citation_rate"] == 1
                            and health["no_source_rate"] == 0),
    }
    return {
        "schema_version": 1, "split": "validation",
        "status": "pipeline_validation_passed" if all(gates.values()) else "pipeline_validation_failed",
        "selected_policy": report["selected_policy"]["policy_id"],
        "frozen_raw_threshold": report["selected_policy"]["recommended_raw_threshold"],
        "n_annotations": len(labels), "n_technical_errors": errors, "n_replay_mismatches": mismatches,
        "source_metrics": actual_counts, "replay_source_metrics": {k: selected[k] for k in actual_counts},
        "gates": gates, "health": health,
        "retrieval": evaluate_retrieval(rows, labels, k=report["raw_top_k"]),
        "generation": evaluate_generation(rows, labels),
        "decisions": decisions,
        "factual_accuracy_evaluated": False,
        "policy_human_review_status": "pending", "deployment_approved": False,
        "production_config_modified": False, "active_index_modified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranking-run", default="reranking-v3")
    parser.add_argument("--run-name", default="reranking-pipeline-v3")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    from src.config import get_settings
    from src.rag.embeddings import EmbeddingService
    from src.rag.indexer import load_index
    from src.rag.pipeline import RAGPipeline
    from src.rag.retriever import Retriever

    settings = get_settings()
    reports = Path(settings.storage_dir) / "reports"
    source = reports / _safe_name(args.reranking_run)
    output = reports / _safe_name(args.run_name)
    if output.exists():
        parser.error("Report already exists; choose a new --run-name")
    raw = (source / "report.json").read_bytes()
    report = json.loads(raw)
    source_sha = hashlib.sha256(raw).hexdigest()
    versions = report["official_versions"]
    if not isinstance(versions, list) or len(versions) != 1 or versions[0] not in ("v1", "v2", "v3"):
        raise ValueError("Expected a single official snapshot")
    version = versions[0]
    labels, groups, golden, val_sha, group_sha = read_validation(settings.data_dir, versions)
    if (val_sha != report["validation_sha256"] or group_sha != report["query_groups_sha256"]
            or len(labels) != report["n_annotations"] or len(groups) != report["n_unique_questions"]):
        raise ValueError("Validation dataset differs from Step 18")
    index_version = report["index_manifest"]["index_version"]
    index, chunks, manifest = load_index(index_version, storage_dir=settings.storage_dir)
    del index
    official, official_manifest = _snapshot(settings.data_dir, version)
    verify_index_source(manifest, chunks, official, official_manifest)
    if (official_manifest["documents_sha256"] != golden["source_corpora"][version]["documents_sha256"]
            or settings.top_k != report["raw_top_k"]):
        raise ValueError("Corpus or retrieval budget differs from Step 18")
    policy = ExperimentalRerankingPolicy(report, chunks, manifest)
    selected = report["selected_policy"]
    expected = expected_citations(source / "source_decisions.jsonl", policy.policy_id,
                                  selected["recommended_raw_threshold"], labels)
    embedder = EmbeddingService(settings, local_files_only=args.local_files_only)
    retriever = Retriever(embedder, storage_dir=settings.storage_dir, index_version=index_version)
    rag = RAGPipeline(retriever, settings=settings, official_corpus_version=version,
                      experimental_reranking=policy)
    print(f"Pinned index: {index_version} | {len(labels)} validation annotations", flush=True)
    print(f"Frozen policy: {policy.policy_id} | raw threshold={selected['recommended_raw_threshold']}", flush=True)
    print("Running real E5 + FAISS; no test split, configuration or activation changes.", flush=True)
    rows = collect_validation_interactions(rag, labels, index_version)
    result = summarize_validation(rows, labels, groups, official, report, expected)
    # Recheck the actual index artifacts, official documents and calibration input.
    check_index, _, checked_manifest = load_index(index_version, storage_dir=settings.storage_dir)
    del check_index
    _, checked_official = _snapshot(settings.data_dir, version)
    if (checked_manifest != manifest or checked_official != official_manifest
            or (source / "report.json").read_bytes() != raw
            or expected_citations(source / "source_decisions.jsonl", policy.policy_id,
                                  selected["recommended_raw_threshold"], labels) != expected):
        raise ValueError("Pinned validation inputs changed during experiment")
    result.update(created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                  source_reranking_run=args.reranking_run, source_report_sha256=source_sha,
                  validation_sha256=val_sha, query_groups_sha256=group_sha,
                  official_corpus_version=version, index_manifest=manifest)
    output.mkdir(parents=True, exist_ok=False)
    temp = output / ".report.tmp"
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(output / "report.json")
    for k, v in result["source_metrics"].items():
        print(f"{k}: {v}")
    print("replay_mismatches:", result["n_replay_mismatches"])
    for k, v in result["gates"].items():
        print(f"gate {k}: {v}")
    print("Pipeline status:", result["status"])
    print("Human review pending; deployment unchanged.")
    print("Report:", output / "report.json")
    if result["status"] != "pipeline_validation_passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
