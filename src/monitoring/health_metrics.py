"""RAG health aggregation, without models, FastAPI or persistence."""

from src.evaluation._common import Metrics, items, number, successful
from src.evaluation.generation import evaluate_generation
from src.evaluation.retrieval import evaluate_retrieval
from src.monitoring._freshness import evaluate_freshness


def _p95(values):
    """Linear interpolation, including singleton samples."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def compute_health_metrics(interactions: list[dict], ground_truth: list[dict] | None = None,
                           *, official_documents=None) -> dict:
    """Aggregate contract health KPI and observation counts.

    The two-argument public interface remains valid. Optionally supply full
    official snapshot(s) for stale metrics; without them those KPIs are null.
    Raw scores/hits/rejections and abstention are conditional on success;
    latency, technical error rate and available NLP predictions include all
    requests. Missing NLP predictions are never inferred from ground truth.
    """
    truth = [] if ground_truth is None else ground_truth
    rows = successful(interactions)
    retrieval = evaluate_retrieval(interactions, truth, k=5)
    generation = evaluate_generation(interactions, truth)
    freshness = evaluate_freshness(interactions, official_documents)
    metrics = Metrics()

    # Reuse each calculation instead of redefining denominators.
    for source, names in (
        (retrieval, ("no_relevant_document_rate", "recall_at_5", "precision_at_5",
                     "hit_rate_at_5", "mrr_at_5", "error_rate")),
        (generation, ("no_source_rate", "abstention_rate", "correct_abstention_rate",
                      "false_abstention_rate", "citation_precision", "accepted_citation_rate")),
        (freshness, ("stale_retrieval_rate", "stale_citation_rate", "stale_query_rate")),
    ):
        for key in names:
            metrics.values[key] = source[key]
            metrics.counts[key] = source["counts"][key]

    scores = []
    rejected = raw_count = 0
    for row in rows:
        hits = items(row, "retrieved_documents")
        raw_ids = [h["chunk_id"] for h in hits]
        accepted_list = items(row, "accepted_chunk_ids")
        accepted = set(accepted_list)
        if (len(raw_ids) != len(set(raw_ids)) or len(accepted_list) != len(accepted)
                or not accepted.issubset(raw_ids)):
            raise ValueError("Invalid accepted/raw chunk identities")
        raw_count += len(raw_ids)
        rejected += len(raw_ids) - len(accepted)
        score = row.get("retrieval_score")
        if hits and score is not None:
            scores.append(number(score, "retrieval_score"))
    metrics.mean("mean_retrieval_score", scores)
    metrics.rate("retrieval_reject_rate", rejected, raw_count)

    predictions, latency = [], []
    attempted_llm = fallbacks = 0
    for row in interactions:
        ood = row.get("is_ood")
        if ood is not None:
            if type(ood) is not bool:
                raise ValueError("is_ood must be bool or null")
            predictions.append(ood)
        if row.get("latency_ms") is not None:
            value = number(row["latency_ms"], "latency_ms")
            if value < 0:
                raise ValueError("Negative latency")
            latency.append(value)
        if row.get("requested_mode") in ("offline", "local_first", "cloud_first") and row.get("provider_attempts"):
            attempted_llm += 1
            fallbacks += int(row.get("fallback_used") is True)
    metrics.rate("ood_rate", sum(predictions), len(predictions))
    metrics.rate("fallback_rate", fallbacks, attempted_llm)
    metrics.values["latency_p95_ms"] = _p95(latency)
    metrics.counts["latency_p95_ms"] = {"n_observations": len(latency)}

    return metrics.finish(n_queries=len(interactions), n_successful=len(rows),
                          n_errors=len(interactions) - len(rows),
                          n_annotated_successful=retrieval["n_annotated_successful"],
                          n_unannotated_successful=retrieval["n_unannotated_successful"],
                          n_unannotated_errors=retrieval["n_unannotated_errors"],
                          n_answerable_successful=retrieval["n_answerable_successful"],
                          n_unanswerable_successful=retrieval["n_unanswerable_successful"],
                          freshness_available=freshness["freshness_available"])
