"""Fair TF-IDF/E5 comparison and threshold replay on identical validation input."""

from copy import deepcopy
from math import isfinite
from statistics import mean, median
from time import perf_counter

from src.evaluation._common import index_truth, pair
from src.evaluation.calibration import calibrate_threshold, prepare_cases
from src.evaluation.retrieval import evaluate_retrieval


def _questions(annotations):
    index_truth(annotations)
    questions = {}
    for row in annotations:
        qid, query = row["query_id"], row["query"]
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid validation question")
        if qid in questions and questions[qid] != query:
            raise ValueError("Question text changed across snapshots")
        questions[qid] = query
    if not questions:
        raise ValueError("No validation questions")
    return dict(sorted(questions.items()))


def _validate_hits(hits, chunks, top_k):
    if not isinstance(hits, list) or len(hits) > top_k:
        raise ValueError("Invalid raw result count")
    ids = set()
    previous = float("inf")
    for rank, hit in enumerate(hits, 1):
        cid, score = hit.get("chunk_id"), hit.get("score")
        if (cid not in chunks or cid in ids or pair(hit) != pair(chunks[cid])
                or hit.get("text") != chunks[cid]["text"] or hit.get("rank") != rank
                or type(score) not in (int, float) or not isfinite(score)
                or not -1.00001 <= score <= 1.00001 or score > previous):
            raise ValueError("Internal hit does not match ranked pinned chunks")
        ids.add(cid)
        previous = score


def _collect(questions, search, chunks, top_k):
    first = next(iter(questions.values()))
    _validate_hits(search(first, top_k), chunks, top_k)  # unmeasured warm-up
    hits_by_query, times = {}, {}
    for qid, query in questions.items():
        start = perf_counter()
        hits = search(query, top_k)  # only query text and K, never labels
        times[qid] = (perf_counter() - start) * 1000
        _validate_hits(hits, chunks, top_k)
        hits_by_query[qid] = deepcopy(hits)
    return hits_by_query, times


def _p95(values):
    sorted_values = sorted(values)
    pos = (len(sorted_values) - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _metrics(annotations, hits_by_query, top_k):
    # Prefix K raw chunks before deduplication: vary the actual raw budget.
    interactions = [{"query_id": r["query_id"],
                     "official_corpus_version": r["official_corpus_version"],
                     "status": "ok",
                     "retrieved_documents": hits_by_query[r["query_id"]][:top_k]}
                    for r in annotations]
    return evaluate_retrieval(interactions, annotations, k=top_k)


def run_experiment(annotations: list[dict], chunks: list[dict], searches: dict,
                   official_snapshots: dict, group_by_query: dict, *, top_k: int,
                   max_wrong_source_rate=0.10, min_answer_groups=15,
                   configured_threshold=None) -> tuple[dict, list[dict], list[dict]]:
    """Compare both searches on exact same chunk list and query IDs.

    Search callables return canonical raw hits. This function doesn't know
    index paths, cannot activate an index, and is dependency-injectable.
    It returns report, compact retrieval observations and calibration cases.
    """
    if set(searches) != {"tfidf", "e5"} or type(top_k) is not int or top_k < 1:
        raise ValueError("Expected TF-IDF and E5 searches and positive raw top_k")
    questions = _questions(annotations)
    by_chunk = {c["chunk_id"]: c for c in chunks}
    if not chunks or len(by_chunk) != len(chunks):
        raise ValueError("Empty or duplicate pinned chunks")
    versions = sorted({r["official_corpus_version"] for r in annotations})
    if not set(versions).issubset(official_snapshots):
        raise ValueError("Missing official snapshots")
    raw_budgets = sorted({1, min(3, top_k), top_k})
    results, all_hits, compact = {}, {}, []
    for name in ("tfidf", "e5"):
        hits, times = _collect(questions, searches[name], by_chunk, top_k)
        all_hits[name] = hits
        results[name] = {
            "latency_ms": {"n_unique_questions": len(times), "mean": mean(times.values()),
                           "median": median(times.values()), "p95": _p95(times.values())},
            "retrieval_by_official_version": {
                v: {str(k): _metrics([r for r in annotations if r["official_corpus_version"] == v],
                                     hits, k) for k in raw_budgets}
                for v in versions},
            "retrieval_pooled": {str(k): _metrics(annotations, hits, k) for k in raw_budgets},
        }
        for qid, ranked in hits.items():
            compact.append({"method": name, "query_id": qid, "latency_ms": times[qid],
                            "hits": [{key: h[key] for key in
                                      ("chunk_id", "document_id", "version", "rank", "score")}
                                     for h in ranked]})
    cases = prepare_cases(annotations, all_hits["e5"], official_snapshots, group_by_query)
    calibration = calibrate_threshold(
        cases, max_wrong_source_rate=max_wrong_source_rate,
        min_answer_groups=min_answer_groups, configured_threshold=configured_threshold)
    return {
        "schema_version": 1, "split": "validation",
        "n_unique_questions": len(questions), "n_annotations": len(annotations),
        "n_chunks": len(chunks), "official_versions": versions, "top_k": top_k,
        "raw_budgets": raw_budgets,
        "comparison_policy": {
            "same_pinned_chunks": True, "same_queries": True,
            "tfidf": "word unigrams, smoothed IDF, raw TF, L2 cosine; no zero-overlap hits",
            "e5": "actual pinned FAISS retriever, raw scores",
            "ranking": "prefix K raw chunks, then deduplicate document/version",
            "latency": "one warm-up query per method excluded; single-query retrieval only; model/index load excluded",
            "pooled_scope": "same queries repeated across official snapshots, not independent samples",
            "technical_failures": "abort experiment rather than publish a partial comparison",
        },
        "comparison": results, "calibration": calibration,
    }, compact, cases
