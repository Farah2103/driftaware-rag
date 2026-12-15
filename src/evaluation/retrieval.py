"""Document-version retrieval metrics over raw, pre-guard hits."""

from src.evaluation._common import Metrics, index_truth, join_key, status, top_documents


def evaluate_retrieval(interactions: list[dict], ground_truth: list[dict], *, k: int = 5) -> dict:
    """Macro retrieval evaluation on successful, annotated answerable requests.

    Ranks are compressed after deduplication by (document_id, version).
    Precision uses K even when fewer than K distinct documents are returned.
    The end-to-end variants additionally count annotated technical failures
    as misses. No annotation or score is used to change retrieval.
    """
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    truth = index_truth(ground_truth)
    recall, precision, hit_rate, mrr = [], [], [], []
    errors = success = annotated = unannotated = answerable_errors = 0
    unanswerable = unannotated_errors = 0
    for row in interactions:
        label = truth.get(join_key(row))
        if status(row) == "error":
            errors += 1
            if label is None:
                unannotated_errors += 1
            elif label[0]:
                answerable_errors += 1
            continue
        success += 1
        if label is None:
            unannotated += 1
            continue
        annotated += 1
        answerable, expected = label
        if not answerable:
            unanswerable += 1
            continue

        documents = top_documents(row, k)
        relevant = [j for j, d in enumerate(documents, 1) if d in expected]
        recall.append(len(relevant) / len(expected))
        precision.append(len(relevant) / k)
        hit_rate.append(int(bool(relevant)))
        mrr.append(1.0 / relevant[0] if relevant else 0.0)

    metrics = Metrics()
    n = len(recall)
    for name, values in (
        ("recall", recall), ("precision", precision),
        ("hit_rate", hit_rate), ("mrr", mrr),
    ):
        metrics.mean(f"{name}_at_{k}", values)
        metrics.mean(f"{name}_at_{k}_end_to_end", values + [0.0] * answerable_errors)
    metrics.rate("no_relevant_document_rate", n - sum(hit_rate), n)
    metrics.rate("error_rate", errors, len(interactions))
    return metrics.finish(k=k, n_queries=len(interactions), n_successful=success,
                          n_errors=errors, n_annotated_successful=annotated,
                          n_unannotated_successful=unannotated,
                          n_unannotated_errors=unannotated_errors,
                          n_answerable_successful=n,
                          n_unanswerable_successful=unanswerable,
                          n_answerable_errors=answerable_errors,
                          ranking_unit="unique_document_version",
                          retrieval_scope="raw_returned_chunks_only")
