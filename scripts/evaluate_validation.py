"""Run deterministic RAG on validation questions only, with a pinned index."""

import argparse
import hashlib
import json
from pathlib import Path

from src.evaluation.generation import evaluate_generation
from src.evaluation.retrieval import evaluate_retrieval
from src.monitoring.health_metrics import compute_health_metrics


def run_validation(rag, annotations, official_documents, *, k=5):
    """Pass ONLY whitelisted request metadata to RAG, labels to evaluation."""
    labels = list(annotations)
    if not labels:
        raise ValueError("No validation annotations selected")
    if len({(r["query_id"], r["official_corpus_version"]) for r in labels}) != len(labels):
        raise ValueError("Duplicate validation annotation")
    interactions = []
    for label in labels:
        context = {key: label[key] for key in
                   ("query_id", "official_corpus_version", "timestamp", "week", "scenario")}
        result = rag.answer(label["query"], context=context, mode="deterministic")
        if (result.get("query_id") != context["query_id"]
                or result.get("official_corpus_version") != context["official_corpus_version"]):
            raise RuntimeError("RAG interaction does not match requested annotation key")
        interactions.append(result)
    return {
        "schema_version": 1,
        "retrieval": evaluate_retrieval(interactions, labels, k=k),
        "generation": evaluate_generation(interactions, labels),
        "health": compute_health_metrics(interactions, labels, official_documents=official_documents),
        "observed_index_versions": sorted({r["index_version"] for r in interactions
                                           if r.get("index_version") is not None}),
        "observed_indexed_corpus_versions": sorted({r["indexed_corpus_version"] for r in interactions
                                                    if r.get("indexed_corpus_version") is not None}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-version", required=True, choices=("v1", "v2", "v3"))
    parser.add_argument("--index-version", help="Existing immutable index; default: current index at start")
    parser.add_argument("--query-id", action="append", help="Repeat to select specific validation questions")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--full", action="store_true", help="Print all metrics with counts")
    args = parser.parse_args()

    from src.config import get_settings
    from src.rag.embeddings import EmbeddingService
    from src.rag.ingestion import load_documents
    from src.rag.pipeline import RAGPipeline
    from src.rag.retriever import Retriever

    settings = get_settings()
    validation_file = Path(settings.data_dir) / "evaluation" / "validation.jsonl"
    raw = validation_file.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    labels = [r for r in rows if r["official_corpus_version"] == args.official_version
              and (args.query_id is None or r["query_id"] in args.query_id)]
    if args.query_id is not None and {r["query_id"] for r in labels} != set(args.query_id):
        parser.error("One or more query IDs are absent from this validation snapshot")
    if not labels:
        parser.error("No validation annotations selected")

    index_version = args.index_version
    if index_version is None:
        pointer = Path(settings.storage_dir) / "indexes" / "CURRENT.json"
        index_version = json.loads(pointer.read_text(encoding="utf-8"))["index_version"]
    if not isinstance(index_version, str) or not index_version.strip():
        parser.error("Invalid index version")
    official = load_documents(Path(settings.data_dir) / "corpus" / args.official_version)
    embedder = EmbeddingService(settings, local_files_only=args.local_files_only)
    retriever = Retriever(embedder, storage_dir=settings.storage_dir, index_version=index_version)
    rag = RAGPipeline(retriever, settings=settings, official_corpus_version=args.official_version)
    report = run_validation(rag, labels, official)
    meta = dict(split="validation", official_corpus_version=args.official_version,
                requested_index_version=index_version, n_queries=len(labels),
                raw_top_k=settings.top_k, metric_k=5, retrieval_threshold=settings.retrieval_threshold,
                validation_sha256=hashlib.sha256(raw).hexdigest())
    report.update(meta)
    if args.full:
        output = report
    else:
        output = {**meta,
                  "observed_index_versions": report["observed_index_versions"],
                  "observed_indexed_corpus_versions": report["observed_indexed_corpus_versions"]}
        for key in ("recall_at_5", "hit_rate_at_5", "mrr_at_5", "precision_at_5",
                    "mean_retrieval_score", "stale_retrieval_rate", "stale_citation_rate",
                    "abstention_rate", "citation_precision", "error_rate"):
            output[key] = report["health"][key]
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
