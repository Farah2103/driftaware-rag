"""Replay a pinned Step 14 validation run and compare offline reranking policies."""

import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from scripts.calibrate_retrieval import read_validation
from scripts.diagnose_corpus_drift import (
    _json, _safe_name, _sha, _snapshot, replay_validation, verify_index_source,
)
from src.evaluation.reranking_experiment import run_reranking_experiment


def write_reports(output, report, grids, details):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".reranking-", dir=output.parent))
    try:
        (temp / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        rows = []
        for p in report["policies"]:
            selected = p["selected"] or {}
            closest = p["best_error_with_support"] or {}
            k = str(report["raw_top_k"])
            ranking = p["ranking_metrics"][k]
            rows.append({
                "policy_id": p["policy_id"], "alpha": p["alpha"], "min_margin": p["min_margin"],
                "status": p["status"], "recommended_raw_threshold": p["recommended_raw_threshold"],
                "mrr_at_k": ranking[f"mrr_at_{k}"],
                "recall_at_k": ranking[f"recall_at_{k}"],
                "hit_rate_at_1": p["ranking_metrics"]["1"]["hit_rate_at_1"],
                "source_precision": selected.get("source_precision"),
                "wrong_source_rate": selected.get("wrong_source_rate"),
                "correct_source_coverage": selected.get("correct_source_coverage"),
                "n_answered_groups": selected.get("n_answered_groups"),
                "min_wrong_source_rate_with_support": closest.get("wrong_source_rate"),
                "closest_threshold": closest.get("threshold"),
            })
        for filename, data in (
            ("policies.csv", rows),
            ("thresholds.csv", [{"policy_id": pid, **row} for pid, grid in grids.items() for row in grid]),
        ):
            with (temp / filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        with (temp / "source_decisions.jsonl").open("w", encoding="utf-8") as handle:
            for pid, decisions in details.items():
                for row in decisions:
                    handle.write(json.dumps({"policy_id": pid, **row}, ensure_ascii=False, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(f"Report already exists: {output}")
        temp.rename(output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-run", required=True, help="Name of existing calibration report")
    parser.add_argument("--run-name", default="reranking-v3")
    args = parser.parse_args()
    from src.config import get_settings
    from src.rag.indexer import load_index

    settings = get_settings()
    reports = Path(settings.storage_dir) / "reports"
    run = reports / _safe_name(args.calibration_run)
    output = reports / _safe_name(args.run_name)
    if output.exists():
        parser.error("Report already exists; choose a new --run-name")
    source = _json(run / "report.json")
    source_report_sha = _sha(run / "report.json")
    versions = source["official_versions"]
    if (not isinstance(versions, list) or not versions
            or len(set(versions)) != len(versions) or not set(versions) <= {"v1", "v2", "v3"}):
        raise ValueError("Invalid official snapshots in source report")
    index_version = source["index_manifest"]["index_version"]
    index, chunks, manifest = load_index(index_version, storage_dir=settings.storage_dir)
    del index
    replay, checked_source, hits_sha = replay_validation(
        run, settings.data_dir, versions, manifest, chunks)
    if checked_source != source or _sha(run / "report.json") != source_report_sha:
        raise ValueError("Source report changed while reading")
    labels, groups, golden, validation_sha, group_sha = read_validation(settings.data_dir, versions)
    if (validation_sha != source["validation_sha256"] or group_sha != source["query_groups_sha256"]
            or len(labels) != source["n_annotations"] or len(chunks) != source["n_chunks"]):
        raise ValueError("Source dataset differs from calibration report")
    indexed, indexed_manifest = _snapshot(settings.data_dir, manifest["corpus_version"])
    verify_index_source(manifest, chunks, indexed, indexed_manifest)
    if indexed_manifest["documents_sha256"] != golden["source_corpora"][manifest["corpus_version"]]["documents_sha256"]:
        raise ValueError("Indexed corpus differs from annotated corpus")
    snapshots = {}
    for v in versions:
        snapshots[v], official = _snapshot(settings.data_dir, v)
        if (official["documents_sha256"] != source["official_documents_sha256"][v]
                or official["documents_sha256"] != golden["source_corpora"][v]["documents_sha256"]):
            raise ValueError("Official corpus differs from source calibration and annotations")
    by_chunk = {c["chunk_id"]: c for c in chunks}
    hits_by_query = {}
    for observations in replay.values():
        for row in observations:
            qid = row["query_id"]
            hits = [{**by_chunk[h["chunk_id"]], "score": h["score"], "rank": h["rank"]}
                    for h in row["retrieved_documents"]]
            if qid in hits_by_query and hits_by_query[qid] != hits:
                raise ValueError("Raw results differ across repeated snapshots")
            hits_by_query[qid] = hits
    policy = source["calibration"]["selection_policy"]
    print(f"Pinned index: {index_version} | {len(groups)} validation queries | {len(labels)} annotations", flush=True)
    print("Replaying saved E5 hits; no encoding, test split, config write or index activation.", flush=True)
    report, grids, details = run_reranking_experiment(
        labels, chunks, hits_by_query, snapshots, groups,
        top_k=source["top_k"], max_wrong_source_rate=policy["max_wrong_source_rate"],
        min_answer_groups=policy["min_answer_groups"])
    prior = source["calibration"]
    baseline = report["policies"][0]
    if (grids["e5_baseline"] != prior["thresholds"]
            or baseline["status"] != prior["status"]
            or baseline["recommended_raw_threshold"] != prior["recommended_threshold"]):
        raise ValueError("Baseline replay does not reproduce original calibration")
    index_path = Path(settings.storage_dir) / "indexes" / index_version
    if (_json(index_path / "manifest.json") != manifest
            or _sha(index_path / "chunks.json") != manifest["chunks_sha256"]
            or _sha(index_path / "index.faiss") != manifest["index_sha256"]
            or _sha(run / "report.json") != source_report_sha
            or _sha(run / "validation_hits.jsonl") != hits_sha):
        raise ValueError("Pinned index or source observations changed during experiment")
    report.update({
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_calibration_run": args.calibration_run, "source_report_sha256": source_report_sha,
        "source_validation_hits_sha256": hits_sha, "baseline_calibration_reproduced": True,
        "validation_sha256": validation_sha, "query_groups_sha256": group_sha,
        "human_review_status": golden.get("provenance", {}).get("human_review_status", "unknown"),
        "policy_human_review_status": "pending",
        "official_versions": versions, "official_documents_sha256": source["official_documents_sha256"],
        "index_manifest": manifest, "active_index_modified": False,
        "deployment_approved": False,
    })
    write_reports(output, report, grids, details)
    k = str(report["raw_top_k"])
    for p in report["policies"]:
        metric = p["ranking_metrics"][k]
        closest = p["best_error_with_support"] or {}
        print(f"{p['policy_id']}: MRR@{k}={metric[f'mrr_at_{k}']:.4f} | "
              f"best wrong-source rate with support={closest.get('wrong_source_rate')} | "
              f"threshold={p['recommended_raw_threshold']}")
    print("Policy status:", report["status"])
    candidate = report["selected_policy"]
    print("Selected policy:", candidate["policy_id"] if candidate else None)
    print("Recommended raw threshold:", candidate["recommended_raw_threshold"] if candidate else None)
    print("Human review: pending; deployment unchanged.")
    print("Report:", output / "report.json")


if __name__ == "__main__":
    main()
