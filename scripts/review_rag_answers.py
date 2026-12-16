"""Prepare and finalize a manual review of the frozen Step 19 validation run."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.calibrate_retrieval import read_validation
from scripts.diagnose_corpus_drift import _safe_name, _snapshot, verify_index_source
from scripts.validate_reranking_pipeline import expected_citations
from src.evaluation.human_review import FIELDS, build_review_rows, summarize_review
from src.rag.reranking_policy import ExperimentalRerankingPolicy


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(path):
    raw = path.read_bytes()
    return json.loads(raw), _digest(raw)


def evidence(settings, reports, run_name):
    pipeline, pipeline_sha = _json(reports / _safe_name(run_name) / "report.json")
    source_run = _safe_name(pipeline["source_reranking_run"])
    source = reports / source_run
    reranking, reranking_sha = _json(source / "report.json")
    version = pipeline["official_corpus_version"]
    if (version not in ("v1", "v2", "v3") or reranking["official_versions"] != [version]
            or reranking_sha != pipeline["source_report_sha256"]
            or pipeline["index_manifest"] != reranking["index_manifest"]
            or pipeline["selected_policy"] != reranking["selected_policy"]["policy_id"]
            or pipeline["frozen_raw_threshold"] != reranking["selected_policy"]["recommended_raw_threshold"]):
        raise ValueError("Mismatching pipeline and reranking reports")
    labels, groups, golden, val_sha, group_sha = read_validation(settings.data_dir, [version])
    if any(r["validation_sha256"] != val_sha or r["query_groups_sha256"] != group_sha
           for r in (pipeline, reranking)):
        raise ValueError("Validation data changed since experiment")
    from src.rag.indexer import load_index
    index, chunks, manifest = load_index(pipeline["index_manifest"]["index_version"],
                                         storage_dir=settings.storage_dir)
    del index
    docs, official = _snapshot(settings.data_dir, version)
    verify_index_source(manifest, chunks, docs, official)
    if (manifest != pipeline["index_manifest"] or official["documents_sha256"]
            != golden["source_corpora"][version]["documents_sha256"]):
        raise ValueError("Index or official snapshot changed")
    policy = ExperimentalRerankingPolicy(reranking, chunks, manifest)
    expected = expected_citations(source / "source_decisions.jsonl", policy.policy_id,
                                  pipeline["frozen_raw_threshold"], labels)
    rows = build_review_rows(labels, groups, docs, chunks, pipeline, expected)
    meta = {
        "schema_version": 1, "pipeline_run": run_name, "pipeline_report_sha256": pipeline_sha,
        "reranking_run": source_run, "reranking_report_sha256": reranking_sha,
        "official_corpus_version": version, "index_manifest": manifest,
        "validation_sha256": val_sha, "query_groups_sha256": group_sha,
        "selected_policy": policy.policy_id, "frozen_raw_threshold": pipeline["frozen_raw_threshold"],
        "n_rows": len(rows), "n_high_priority": sum(r["priority"] == "high" for r in rows),
        "answer_text_origin": "reconstructed from actual Step 19 citation and immutable deterministic fallback",
    }
    return rows, meta


def write_csv(path, rows):
    # French Excel normally recognizes semicolon-delimited UTF-8 with BOM.
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("CSV header changed; keep the original semicolon-delimited columns")
        rows = list(reader)
    if any(set(r) != set(FIELDS) or any(v is None for v in r.values()) for r in rows):
        raise ValueError("Malformed CSV review rows")
    return rows


def _write_json(path, data):
    # Exclusive creation; don't overwrite an earlier completed review.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--pipeline-run", default="reranking-pipeline-v3")
    prepare.add_argument("--run-name", default="human-review-v3")
    finalize = sub.add_parser("finalize")
    finalize.add_argument("--run-name", default="human-review-v3")
    finalize.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    from src.config import get_settings
    settings = get_settings()
    reports = Path(settings.storage_dir) / "reports"
    output = reports / _safe_name(args.run_name)
    if args.action == "prepare":
        if output.exists():
            parser.error("Review folder already exists; choose a new --run-name")
        rows, meta = evidence(settings, reports, args.pipeline_run)
        output.mkdir(parents=True, exist_ok=False)
        write_csv(output / "review.csv", rows)
        _write_json(output / "manifest.json", meta)
        print("Review status: pending")
        print("Total rows:", meta["n_rows"])
        print("High-priority rows:", meta["n_high_priority"])
        print("Edit only annotation_verdict, answer_verdict, notes.")
        print("Review file:", output / "review.csv")
    else:
        reviewer = args.reviewer.strip()
        if not reviewer or len(reviewer) > 120:
            parser.error("Provide a real reviewer name or identifier")
        meta, _ = _json(output / "manifest.json")
        rows, current = evidence(settings, reports, meta["pipeline_run"])
        if meta != current:
            raise ValueError("Review evidence changed; prepare a new review run")
        edited = read_csv(output / "review.csv")
        result = summarize_review(rows, edited)
        print("Review status:", result["status"])
        print("Reviewed rows:", result["n_completed"], "/", result["n_rows"])
        print("Pending rows:", result["n_pending"])
        print("Manual full correctness (reviewed emitted responses):",
              result["manual_full_correctness_rate_reviewed_emitted"])
        if result["n_pending"]:
            print("Complete remaining verdicts to save the final report.")
            return
        result.update(reviewer=reviewer, reviewed_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                      evidence=meta, review_csv_sha256=_digest((output / "review.csv").read_bytes()))
        _write_json(output / "review_report.json", result)
        print("Annotation verdicts:", result["annotation_verdict_counts"])
        print("Answer verdicts:", result["answer_verdict_counts"])
        print("Report:", output / "review_report.json")
        print("Deployment remains unchanged; no production approval granted.")


if __name__ == "__main__":
    main()
