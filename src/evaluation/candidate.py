"""Validation-only quality gates for an isolated immutable candidate index."""

from math import isfinite

from src.evaluation._common import index_truth, join_key, pair, ratio, top_documents
from src.evaluation.generation import evaluate_generation
from src.evaluation.retrieval import evaluate_retrieval
from src.monitoring.corpus_drift import compute_corpus_drift
from src.monitoring.health_metrics import compute_health_metrics

# Experimental policy: not a calibrated production SLO.
DEFAULT_QUALITY_POLICY = {
    "min_recall_at_5": 0.90, "min_source_precision": 0.90,
    "min_correct_source_coverage": 0.50, "min_correct_abstention_rate": 0.90,
    "min_answer_groups": 15, "max_latency_p95_ms": 500.0,
}


def collect_validation_interactions(rag, annotations, index_version):
    """Same queries for both isolated retrievers; no truth labels reach RAG."""
    result = []
    for a in annotations:
        context = {k: a[k] for k in ("query_id", "official_corpus_version", "timestamp", "week", "scenario")}
        row = rag.answer(a["query"], context=context, mode="deterministic")
        if join_key(row) != join_key(a):
            raise ValueError("Interaction/annotation key mismatch")
        if row["status"] == "ok" and row.get("index_version") != index_version:
            raise ValueError("Validation used the wrong index")
        result.append(row)
    return result


def _gate(passed, **details):
    return {"passed": bool(passed), **details}


def _ge(value, minimum):
    return value is not None and value >= minimum


def _le(value, maximum):
    return value is not None and value <= maximum


def calibration_valid(report, *, threshold, candidate_manifest, validation_sha256,
                      query_groups_sha256, official_version, human_review_status, raw_top_k):
    """Check evidence for the exact data/model/chunks/index and configured cutoff.

    The earlier report alone is not approval: its chosen threshold must be
    eligible, its data reviewed, and the config must use that exact threshold.
    Immutable rebuilds with identical content/index/chunk hashes are allowed.
    """
    if (not isinstance(report, dict) or type(threshold) not in (int, float)
            or not isfinite(threshold) or not -1 <= threshold <= 1):
        return False, "missing_calibrated_threshold_or_report"
    if human_review_status not in ("reviewed", "approved") or report.get("human_review_status") not in ("reviewed", "approved"):
        return False, "annotation_review_pending"
    try:
        c = report["calibration"]
        chosen = c["selected"]
        old = report["index_manifest"]
        fields = ("embedding_model", "embedding_revision", "dimension", "chunk_size", "overlap",
                  "corpus_version", "documents_sha256", "chunks_sha256", "index_sha256")
        if (report["split"] != "validation" or report["validation_sha256"] != validation_sha256
                or report["query_groups_sha256"] != query_groups_sha256
                or report["top_k"] != raw_top_k
                or report["official_documents_sha256"][official_version] != candidate_manifest["documents_sha256"]
                or any(old[k] != candidate_manifest[k] for k in fields)):
            return False, "calibration_scope_mismatch"
        if (c["status"] != "candidate_found" or c["recommended_threshold"] != threshold
                or chosen["threshold"] != threshold or chosen["eligible"] is not True
                or official_version not in c["selected_by_official_version"]
                or chosen["wrong_source_rate"] is None
                or chosen["wrong_source_rate"] > c["selection_policy"]["max_wrong_source_rate"]
                or chosen["n_answered_groups"] < c["selection_policy"]["min_answer_groups"]):
            return False, "no_eligible_matching_threshold"
    except (KeyError, TypeError, ValueError):
        return False, "invalid_calibration_evidence"
    return True, "matching_reviewed_validation_evidence"


def _policy(policy):
    if not isinstance(policy, dict) or set(policy) != set(DEFAULT_QUALITY_POLICY):
        raise ValueError("Complete quality policy required")
    for key, value in policy.items():
        if key == "min_answer_groups":
            if type(value) is not int or value < 1:
                raise ValueError("Invalid group support")
        elif key == "max_latency_p95_ms":
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("Invalid latency bound")
        elif type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid quality bound")
    return policy.copy()


def _summarize(rows, labels, official, indexed):
    return {"health": compute_health_metrics(rows, labels, official_documents=official),
            "retrieval": evaluate_retrieval(rows, labels, k=5),
            "generation": evaluate_generation(rows, labels),
            "corpus": compute_corpus_drift(rows, official, indexed_documents=indexed)}


def _by_key(rows, labels, expected_index):
    expected = {join_key(a) for a in labels}
    actual = {}
    for row in rows:
        key = join_key(row)
        if key in actual or key not in expected:
            raise ValueError("Unexpected or duplicate evaluation interaction")
        if row["status"] == "ok" and row.get("index_version") != expected_index:
            raise ValueError("Wrong index in evaluation")
        actual[key] = row
    if set(actual) != expected:
        raise ValueError("Incomplete validation evaluation")
    return actual


def evaluate_candidate(annotations, before_interactions, after_interactions, *,
                       official_documents, indexed_before, indexed_after, old_manifest,
                       candidate_manifest, group_by_query, threshold, validation_sha256,
                       query_groups_sha256, raw_top_k, human_review_status="pending",
                       calibration_report=None, quality_policy=None,
                       quality_policy_approved=False, activation_requested=False):
    """Compare exact same validation requests, exposing failures per quality gate.

    Source relevance is a proxy, not factual correctness. Defaults are
    experimental and never automatically qualify as approved production policy.
    No pointer or configuration changes occur here.
    """
    policy = _policy(DEFAULT_QUALITY_POLICY if quality_policy is None else quality_policy)
    labels = list(annotations)
    truth = index_truth(labels)
    version = candidate_manifest["corpus_version"]
    if not truth or any(label is None or key[1] != version for key, label in truth.items()):
        raise ValueError("Complete annotations for one official corpus required")
    if type(raw_top_k) is not int or raw_top_k < 1:
        raise ValueError("Invalid raw top_k")
    if not all(a["query_id"] in group_by_query for a in labels):
        raise ValueError("Missing validation question groups")
    old_id, new_id = old_manifest["index_version"], candidate_manifest["index_version"]
    if old_id == new_id:
        raise ValueError("Candidate must be isolated from deployed index")
    before = _by_key(before_interactions, labels, old_id)
    after = _by_key(after_interactions, labels, new_id)
    summaries = {"before": _summarize(before_interactions, labels, official_documents, indexed_before),
                 "after": _summarize(after_interactions, labels, official_documents, indexed_after)}
    b, a = summaries["before"], summaries["after"]
    bh, ah = b["health"], a["health"]
    corpus = a["corpus"]

    # Ordinary questions are those whose entire expected document-version set
    # was already present in the old index. Check aggregate and per-query loss.
    old_pairs = {pair(d) for d in indexed_before}
    stable_keys = {key for key, (answerable, expected) in truth.items()
                   if answerable and expected.issubset(old_pairs)}
    stable_labels = [r for r in labels if join_key(r) in stable_keys]
    stable_before = [before[key] for key in sorted(stable_keys)]
    stable_after = [after[key] for key in sorted(stable_keys)]
    regression_before = evaluate_retrieval(stable_before, stable_labels, k=5)
    regression_after = evaluate_retrieval(stable_after, stable_labels, k=5)
    lost = []
    for key in sorted(stable_keys):
        expected = truth[key][1]
        r1, r2 = before[key], after[key]
        first = set(top_documents(r1, 5)) & expected if r1["status"] == "ok" else set()
        second = set(top_documents(r2, 5)) & expected if r2["status"] == "ok" else set()
        if first and not second:
            lost.append(key[0])
    rb, ra = regression_before["recall_at_5"], regression_after["recall_at_5"]

    # Deterministic fallback emits one citation. Count answers with a relevant
    # source among all answerable annotations, including missed/failed requests.
    correct = 0
    groups = set()
    for key, row in after.items():
        if row["status"] != "ok" or row["generation_mode"] == "abstention":
            continue
        groups.add(group_by_query[key[0]])
        citations = row["citations"]
        if len(citations) == 1 and pair(citations[0]) in truth[key][1]:
            correct += 1
    answerable_count = sum(label[0] for label in truth.values())
    coverage = ratio(correct, answerable_count)
    a["source_coverage"] = {"value": coverage, "numerator": correct,
                            "denominator": answerable_count, "n_answered_groups": len(groups)}
    calibration_ok, calibration_reason = calibration_valid(
        calibration_report, threshold=threshold, candidate_manifest=candidate_manifest,
        validation_sha256=validation_sha256, query_groups_sha256=query_groups_sha256,
        official_version=version, human_review_status=human_review_status, raw_top_k=raw_top_k)

    gates = {
        "snapshot_integrity": _gate(corpus["version_mismatch"] is False
                                    and corpus["document_coverage"] == 1
                                    and corpus["verified_document_coverage"] == 1
                                    and corpus["obsolete_document_count"] == 0,
                                    coverage=corpus["document_coverage"],
                                    verified_coverage=corpus["verified_document_coverage"],
                                    obsolete_versions=corpus["obsolete_document_count"]),
        "technical_success": _gate(bh["error_rate"] == 0 and ah["error_rate"] == 0,
                                    before_error_rate=bh["error_rate"], after_error_rate=ah["error_rate"]),
        "recall": _gate(_ge(ah["recall_at_5"], policy["min_recall_at_5"])
                        and bh["recall_at_5"] is not None and ah["recall_at_5"] >= bh["recall_at_5"],
                        before=bh["recall_at_5"], after=ah["recall_at_5"], min_value=policy["min_recall_at_5"]),
        "regression": _gate(bool(stable_keys) and rb is not None and ra is not None
                            and ra >= rb and not lost, n_stable_queries=len(stable_keys),
                            before_recall=rb, after_recall=ra, lost_hit_query_ids=lost),
        "stale_retrieval": _gate(ah["stale_retrieval_rate"] == 0, value=ah["stale_retrieval_rate"]),
        "stale_citations": _gate(ah["stale_citation_rate"] == 0
                                 and ah["accepted_citation_rate"] == 1
                                 and ah["no_source_rate"] == 0,
                                 value=ah["stale_citation_rate"],
                                 n_citations=ah["counts"]["stale_citation_rate"]["denominator"]),
        "source_quality": _gate(_ge(ah["citation_precision"], policy["min_source_precision"])
                                 and _ge(coverage, policy["min_correct_source_coverage"])
                                 and len(groups) >= policy["min_answer_groups"],
                                 citation_precision=ah["citation_precision"], correct_source_coverage=coverage,
                                 n_answered_groups=len(groups)),
        "unanswerable": _gate(_ge(ah["correct_abstention_rate"], policy["min_correct_abstention_rate"]),
                                value=ah["correct_abstention_rate"], minimum=policy["min_correct_abstention_rate"]),
        "latency": _gate(_le(ah["latency_p95_ms"], policy["max_latency_p95_ms"]),
                         value=ah["latency_p95_ms"], max_ms=policy["max_latency_p95_ms"]),
        "threshold_calibrated": _gate(calibration_ok, configured_threshold=threshold, reason=calibration_reason),
        "quality_policy_approved": _gate(quality_policy_approved is True, policy=policy),
        "activation_requested": _gate(activation_requested is True),
    }
    return {"schema_version": 1, "official_corpus_version": version,
            "old_index_version": old_id, "candidate_index_version": new_id,
            **summaries, "gates": gates, "factual_accuracy_evaluated": False}
