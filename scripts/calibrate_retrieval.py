"""Run TF-IDF/E5 validation comparison and save a read-only calibration proposal."""

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.evaluation.retrieval_experiment import run_experiment
from src.evaluation.tfidf_baseline import TfidfBaseline


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_validation(data_dir, official_versions):
    """Read validation and its manifest; never open test.jsonl."""
    folder = Path(data_dir) / "evaluation"
    manifest = _read_json(folder / "manifest.json")
    raw = (folder / "validation.jsonl").read_bytes()
    group_raw = (folder / "query_groups.json").read_bytes()
    if _sha(raw) != manifest.get("validation_sha256"):
        raise ValueError("Validation hash differs from Golden Dataset manifest")
    if _sha(group_raw) != manifest.get("query_groups_sha256"):
        raise ValueError("Question group hash differs from Golden Dataset manifest")
    groups = json.loads(group_raw)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    selected = [r for r in rows if r["official_corpus_version"] in official_versions]
    group_by_query = {}
    keys_by_version = {}
    for row in selected:
        qid = row["query_id"]
        info = groups.get(qid, {})
        if info.get("split") != "validation" or not info.get("group_id"):
            raise ValueError("Query not assigned to validation")
        group_by_query[qid] = info["group_id"]
        keys_by_version.setdefault(row["official_corpus_version"], set()).add(qid)
    if (set(keys_by_version) != set(official_versions) or not group_by_query
            or any(keys != set(group_by_query) for keys in keys_by_version.values())):
        raise ValueError("Validation questions must exist for each selected snapshot")
    return selected, group_by_query, manifest, _sha(raw), _sha(group_raw)


def _versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "faiss-cpu", "sentence-transformers", "torch", "transformers"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _write_artifacts(output, report, observations, cases):
    """Publish a new report directory only; refuse any existing run."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".retrieval-", dir=output.parent))
    try:
        (temp / "report.json").write_bytes(
            (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        for filename, rows in (("validation_hits.jsonl", observations),
                               ("calibration_cases.jsonl", cases)):
            (temp / filename).write_bytes("".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in rows).encode("utf-8"))
        rows = report["calibration"]["thresholds"]
        with (temp / "thresholds.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if output.exists():
            raise FileExistsError(f"Report already exists: {output}")
        temp.rename(output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-versions", nargs="+", choices=("v1", "v2", "v3"),
                        default=["v1", "v2", "v3"])
    parser.add_argument("--index-version", help="Existing immutable candidate; defaults to CURRENT at start")
    parser.add_argument("--run-name", default="retrieval-calibration-v1")
    parser.add_argument("--max-wrong-source-rate", type=float, default=0.10)
    parser.add_argument("--min-answer-groups", type=int, default=15)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_name):
        parser.error("Invalid run name")
    if not 0 <= args.max_wrong_source_rate <= 1 or args.min_answer_groups < 1:
        parser.error("Invalid calibration policy")
    official_versions = sorted(set(args.official_versions))

    from src.config import get_settings
    from src.rag.embeddings import EmbeddingService
    from src.rag.indexer import load_index
    from src.rag.ingestion import load_documents
    from src.rag.retriever import Retriever

    settings = get_settings()
    output = Path(settings.storage_dir) / "reports" / args.run_name
    if output.exists():
        parser.error("Run already exists; choose a new --run-name")
    annotations, groups, golden, validation_sha, group_sha = read_validation(
        settings.data_dir, official_versions)
    snapshots, snapshot_hashes = {}, {}
    for v in official_versions:
        folder = Path(settings.data_dir) / "corpus" / v
        before = (folder / "manifest.json").read_bytes()
        snapshots[v] = load_documents(folder)
        corpus = json.loads(before)
        if ((folder / "manifest.json").read_bytes() != before
                or corpus["corpus_version"] != v
                or corpus["documents_sha256"] != golden["source_corpora"][v]["documents_sha256"]):
            raise ValueError(f"Official snapshot differs from annotated corpus: {v}")
        snapshot_hashes[v] = corpus["documents_sha256"]
    index_version = args.index_version
    pointer_version = None
    if index_version is None:
        pointer = _read_json(Path(settings.storage_dir) / "indexes" / "CURRENT.json")
        index_version, pointer_version = pointer["index_version"], pointer["corpus_version"]
    index, chunks, manifest = load_index(index_version, storage_dir=settings.storage_dir)
    del index
    if (manifest["corpus_version"] not in golden["source_corpora"]
            or manifest["documents_sha256"] != golden["source_corpora"][manifest["corpus_version"]]["documents_sha256"]):
        raise ValueError("Pinned index was not built from an annotated NovaTel snapshot")
    if pointer_version is not None and pointer_version != manifest["corpus_version"]:
        raise ValueError("CURRENT pointer differs from pinned index manifest")
    if (manifest["embedding_model"] != settings.embedding_model
            or manifest["embedding_revision"] != settings.embedding_revision
            or manifest["chunk_size"] != settings.chunk_size
            or manifest["overlap"] != settings.chunk_overlap):
        raise ValueError("Index/config model or chunking mismatch; evaluate the intended configuration")
    tfidf = TfidfBaseline(chunks)
    embedder = EmbeddingService(settings, local_files_only=args.local_files_only)
    retriever = Retriever(embedder, storage_dir=settings.storage_dir, index_version=index_version)
    print(f"Pinned index: {index_version} | {len(groups)} validation queries | {len(annotations)} annotations",
          flush=True)
    print("Comparing TF-IDF and E5; no index activation or config write.", flush=True)
    report, observations, cases = run_experiment(
        annotations, chunks, {"tfidf": tfidf.search, "e5": retriever.search},
        snapshots, groups, top_k=settings.top_k, configured_threshold=settings.retrieval_threshold,
        max_wrong_source_rate=args.max_wrong_source_rate, min_answer_groups=args.min_answer_groups)
    report.update({
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "validation_sha256": validation_sha, "query_groups_sha256": group_sha,
        "human_review_status": golden.get("provenance", {}).get("human_review_status", "unknown"),
        "official_documents_sha256": snapshot_hashes,
        "index_manifest": manifest, "device": str(settings.device),
        "seed": settings.seed, "library_versions": _versions(),
        "production_config_modified": False,
        "calibration_scope": "only the selected index, chunking, E5 revision, raw top_k and validation snapshots",
    })
    # Detect unexpected mutation of this immutable index while running.
    dir_path = Path(settings.storage_dir) / "indexes" / index_version
    if (_read_json(dir_path / "manifest.json") != manifest
            or _sha((dir_path / "chunks.json").read_bytes()) != manifest["chunks_sha256"]
            or _sha((dir_path / "index.faiss").read_bytes()) != manifest["index_sha256"]):
        raise ValueError("Index changed during experiment")
    _write_artifacts(output, report, observations, cases)
    k = settings.top_k
    for v in report["official_versions"]:
        print(f"Official={v}; indexed={manifest['corpus_version']}")
        for name in ("tfidf", "e5"):
            metrics = report["comparison"][name]["retrieval_by_official_version"][v][str(k)]
            print(f"  {name}: Recall@{k}={metrics[f'recall_at_{k}']} | MRR@{k}={metrics[f'mrr_at_{k}']}")
    calibration = report["calibration"]
    print("Threshold status:", calibration["status"])
    print("Recommended candidate:", calibration["recommended_threshold"])
    print("Human review:", report["human_review_status"])
    print("Report:", output / "report.json")


if __name__ == "__main__":
    main()
