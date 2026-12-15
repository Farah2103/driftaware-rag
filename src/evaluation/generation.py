"""Citation and abstention metrics; factual accuracy needs human review."""

from src.evaluation._common import (
    Metrics, index_truth, is_abstention, items, join_key, pair, successful,
)


def evaluate_generation(interactions: list[dict], ground_truth: list[dict]) -> dict:
    """Evaluate emitted citations and abstentions, not textual equivalence.

    Citation precision counts emitted citations in successful annotated
    interactions, including mistaken answers to unanswerable questions.
    Abstention recall = correct abstentions / annotated unanswerable requests.
    None denotes unavailable evidence or a zero denominator.
    """
    truth = index_truth(ground_truth)
    rows = successful(interactions)
    annotated = answerable = unanswerable = 0
    abstained = correct = false_abstention = annotated_abstentions = 0
    cited = relevant = linked = all_citations = answered = no_source = 0
    for row in rows:
        abstain = is_abstention(row)
        citations = items(row, "citations")
        if abstain:
            abstained += 1
        else:
            answered += 1
            no_source += int(not citations)

        # Check only provenance linkage, not semantic support of the answer.
        accepted_ids = set(items(row, "accepted_chunk_ids"))
        accepted = {(h["chunk_id"], pair(h)) for h in items(row, "retrieved_documents")
                    if h.get("chunk_id") in accepted_ids}
        for citation in citations:
            identity = pair(citation)
            linked += int((citation.get("chunk_id"), identity) in accepted)
            all_citations += 1

        label = truth.get(join_key(row))
        if label is None:
            continue
        annotated += 1
        can_answer, expected = label
        answerable += int(can_answer)
        unanswerable += int(not can_answer)
        annotated_abstentions += int(abstain)
        correct += int(abstain and not can_answer)
        false_abstention += int(abstain and can_answer)
        cited += len(citations)
        relevant += sum(pair(c) in expected for c in citations)

    metrics = Metrics()
    metrics.rate("citation_precision", relevant, cited)
    metrics.rate("accepted_citation_rate", linked, all_citations)
    metrics.rate("abstention_rate", abstained, len(rows))
    metrics.rate("correct_abstention_rate", correct, unanswerable)
    metrics.rate("abstention_precision", correct, annotated_abstentions)
    metrics.rate("false_abstention_rate", false_abstention, answerable)
    metrics.rate("no_source_rate", no_source, answered)
    metrics.rate("error_rate", len(interactions) - len(rows), len(interactions))
    metrics.unknown("factual_accuracy")
    return metrics.finish(n_queries=len(interactions), n_successful=len(rows),
                          n_errors=len(interactions) - len(rows),
                          n_annotated_successful=annotated,
                          n_unannotated_successful=len(rows) - annotated,
                          n_answerable_successful=answerable,
                          n_unanswerable_successful=unanswerable,
                          factual_review_required=True)
