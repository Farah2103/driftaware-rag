"""Validation-only hybrid reranking with fixed predeclared policy grid."""

from copy import deepcopy
from time import perf_counter

from src.evaluation._common import index_truth, join_key, pair
from src.evaluation.calibration import prepare_cases, calibrate_threshold
from src.evaluation.retrieval import evaluate_retrieval
from src.evaluation.tfidf_baseline import TfidfBaseline
from src.llm.fallback import generate_fallback
from src.rag.guard import validate_context
from src.rag.reranker import rerank_accepted, distinct_document_margin, select_reranked_source

# Fixed before seeing reranking validation outcomes. Modest grid avoids an
# unnecessarily large search on a small, correlated validation set.
LEXICAL_WEIGHTS = (0.05, 0.10, 0.20)
MIN_MARGINS = (0.0, 0.01, 0.02, 0.03, 0.05)


def _question_text(annotations):
    questions = {}
    for r in annotations:
        qid, text = r["query_id"], r["query"]
        if qid in questions and questions[qid] != text:
            raise ValueError("Query text must be identical across snapshots")
        questions[qid] = text
    return questions


def _guarded(annotations, hits_by_query, official_snapshots):
    """Only replay freshness and content at the minimum raw cutoff."""
    return {join_key(r): validate_context(hits_by_query[r["query_id"]],
                                        official_snapshots[r["official_corpus_version"]],
                                        -1.0, r["timestamp"])["accepted_hits"] for r in annotations}


def _cases(annotations, rankings, groups, margin):
    """Fixed chosen source; raw cutoff sweep matches experimental selection."""
    truth = index_truth(annotations)
    cases, details = [], []
    for row in annotations:
        key = join_key(row)
        label = truth[key]
        if label is None:
            raise ValueError("Complete validation annotations required")
        answerable, expected = label
        ranked = rankings[key]
        selected = select_reranked_source(ranked, raw_threshold=-1.0, min_margin=margin)
        response = generate_fallback(selected)
        first = selected[0] if selected else None
        if bool(first) != bool(response["citations"]):
            raise ValueError("Fallback must use the selected source")
        relevant = bool(first and pair(response["citations"][0]) in expected)
        cases.append({"query_id": row["query_id"], "group_id": groups[row["query_id"]],
                      "official_version": row["official_corpus_version"], "answerable": answerable,
                      "is_ood": row.get("is_ood") is True,
                      "first_valid_score": max(-1.0, min(1.0, float(first["score"]))) if first else None,
                      "first_source_relevant": relevant})
        details.append({"query_id": row["query_id"], "official_version": row["official_corpus_version"],
                        "top_chunk_id": ranked[0]["chunk_id"] if ranked else None,
                        "selected_chunk_id": first["chunk_id"] if first else None,
                        "margin": distinct_document_margin(ranked),
                        "selected_raw_e5_score": cases[-1]["first_valid_score"],
                        "relevant_source": relevant, "answerable": answerable})
    return cases, details


def _ranking_metrics(annotations, rankings, k):
    """Use re-ranked positions on copies; raw E5 logs remain unchanged."""
    rows = []
    for r in annotations:
        ranked = rankings[join_key(r)]
        reordered = [{**deepcopy(h), "rank": pos}
                     for pos, h in enumerate(ranked, 1)]
        rows.append({"query_id": r["query_id"], "official_corpus_version": r["official_corpus_version"],
                     "status": "ok", "retrieved_documents": reordered})
    result = {}
    for n in sorted({1, k}):
        prefix = [{**r, "retrieved_documents": r["retrieved_documents"][:n]} for r in rows]
        result[str(n)] = evaluate_retrieval(prefix, annotations, k=n)
        result[str(n)]["retrieval_scope"] = "post_freshness_guard_reranked_chunk_prefix"
    return result


def _summary(name, alpha, margin, calibration, ranking_metrics):
    # No-cutoff point has the same margin policy; use only descriptive proxy.
    unlimited = calibration["thresholds"][0]
    viable_support = [r for r in calibration["thresholds"]
                      if r["n_answered_groups"] >= calibration["selection_policy"]["min_answer_groups"]
                      and r["wrong_source_rate"] is not None]
    closest = min(viable_support, key=lambda r: (r["wrong_source_rate"], -r["n_relevant_source_answers"],
                                                -r["threshold"])) if viable_support else None
    return {"policy_id": name, "alpha": alpha, "min_margin": margin,
            "status": calibration["status"], "recommended_raw_threshold": calibration["recommended_threshold"],
            "eligible_threshold_count": calibration["eligible_threshold_count"], "selected": calibration["selected"],
            "best_error_with_support": closest, "without_raw_cutoff": unlimited,
            "ranking_metrics": ranking_metrics}


def run_reranking_experiment(annotations, chunks, hits_by_query, official_snapshots, groups, *,
                             top_k=5, max_wrong_source_rate=.10, min_answer_groups=15):
    """Compare E5 and hybrid configurations; never use held-out test or config writes."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Invalid top_k")
    annotations = list(annotations)
    truth = index_truth(annotations)
    if not truth or any(label is None for label in truth.values()):
        raise ValueError("Complete validation annotations required")
    questions = _question_text(annotations)
    if set(questions) != set(hits_by_query) or not set(questions).issubset(groups):
        raise ValueError("Incomplete replay queries or group mapping")
    baseline_cases = prepare_cases(annotations, hits_by_query, official_snapshots, groups)
    baseline = calibrate_threshold(baseline_cases, max_wrong_source_rate=max_wrong_source_rate,
                                   min_answer_groups=min_answer_groups)
    checked = _guarded(annotations, hits_by_query, official_snapshots)
    # Compute lexical similarities without labels, once per distinct question.
    lexical = TfidfBaseline(chunks)
    start = perf_counter()
    lexical_scores = {qid: {h["chunk_id"]: h["score"] for h in lexical.search(text, len(chunks))}
                      for qid, text in questions.items()}
    lexical_elapsed = (perf_counter() - start) * 1000
    summaries, grids, detail_by_policy = [], {}, {}
    name = "e5_baseline"
    summaries.append(_summary(name, 0, 0, baseline, _ranking_metrics(annotations, checked, top_k)))
    grids[name] = baseline["thresholds"]
    # Baseline detail rows are useful to audit changed decisions.
    baseline_ranked = {key: rerank_accepted(v, {}, alpha=0) for key, v in checked.items()}
    _, detail_by_policy[name] = _cases(annotations, baseline_ranked, groups, 0)
    for alpha in LEXICAL_WEIGHTS:
        rankings = {key: rerank_accepted(hits, lexical_scores[key[0]], alpha=alpha)
                    for key, hits in checked.items()}
        rank_metrics = _ranking_metrics(annotations, rankings, top_k)
        for margin in MIN_MARGINS:
            name = f"hybrid-a{alpha:.2f}-m{margin:.2f}"
            cases, details = _cases(annotations, rankings, groups, margin)
            result = calibrate_threshold(cases, max_wrong_source_rate=max_wrong_source_rate,
                                         min_answer_groups=min_answer_groups)
            summaries.append(_summary(name, alpha, margin, result, rank_metrics))
            grids[name] = result["thresholds"]
            detail_by_policy[name] = details
    candidates = [s for s in summaries if s["selected"] is not None]
    best = max(candidates, key=lambda p: (
        p["selected"]["n_relevant_source_answers"], -p["selected"]["wrong_source_rate"],
        -p["alpha"], -p["min_margin"], p["selected"]["threshold"])) if candidates else None
    report = {
        "schema_version": 1, "split": "validation", "n_unique_questions": len(questions),
        "n_annotations": len(annotations), "raw_top_k": top_k,
        "policy_search": {"lexical_weights": list(LEXICAL_WEIGHTS), "minimum_margins": list(MIN_MARGINS),
                          "raw_e5_threshold_grid": "[-1,1] step .01",
                          "max_wrong_source_rate": max_wrong_source_rate, "min_answer_groups": min_answer_groups,
                          "ranking": "freshness/content guard then hybrid fusion, same raw candidate pool",
                          "decision": "top hybrid source must pass raw E5 cutoff and distinct-source margin; no substitution",
                          "missing_competitor": "positive margin rule abstains if no second distinct document/version",
                          "objective": "maximize relevant-source answers, then minimize wrong-source rate, then simpler policy",
                          "limitations": "source relevance proxy; correlated validation questions; no factual accuracy or held-out test"},
        "status": "candidate_found" if best else "no_policy_met_constraints",
        "selected_policy": best, "policies": summaries,
        "n_policies": len(summaries), "lexical_replay_elapsed_ms": lexical_elapsed,
        "production_pipeline_modified": False, "production_config_modified": False,
    }
    return report, grids, detail_by_policy
