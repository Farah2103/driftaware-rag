"""Validation-only E5 threshold selection with version guard and fallback."""

from math import isfinite

from src.evaluation._common import index_truth, join_key, pair, ratio
from src.llm.fallback import generate_fallback
from src.rag.guard import validate_context


def _threshold(value):
    if type(value) not in (int, float) or not isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Threshold must be a finite number in [-1, 1]")
    return float(value)


def prepare_cases(annotations: list[dict], hits_by_query: dict,
                  official_snapshots: dict, group_by_query: dict) -> list[dict]:
    """Replay freshness/content guard once at -1.0. No ground truth enters guard.

    Scores are descending as in the Retriever. Therefore the first valid
    fallback passage is the same for any threshold accepting it, otherwise
    there is no passage that can pass that threshold. This saves re-encoding
    and rerunning the guard for each candidate threshold.
    """
    truth = index_truth(annotations)
    cases = []
    for row in annotations:
        qid, version = join_key(row)
        label = truth[qid, version]
        if label is None:
            raise ValueError("Calibration requires complete ground truth")
        if qid not in group_by_query or qid not in hits_by_query:
            raise ValueError(f"Missing query group or hits: {qid}")
        hits = hits_by_query[qid]
        scores = [h["score"] for h in hits]
        if any(type(s) not in (int, float) or not isfinite(s) for s in scores):
            raise ValueError("Nonfinite retrieval score")
        if any(a < b for a, b in zip(scores, scores[1:])):
            raise ValueError("Raw hits must be sorted by descending score")
        accepted = validate_context(hits, official_snapshots[version], -1.0,
                                    row["timestamp"])["accepted_hits"]
        response = generate_fallback(accepted)
        answerable, expected = label
        first = accepted[0] if accepted else None
        citations = response["citations"]
        if bool(citations) != bool(first) or len(citations) > 1:
            raise ValueError("Calibration assumes the deterministic single-source fallback")
        if first is not None and pair(citations[0]) != pair(first):
            raise ValueError("Fallback provenance does not match the first valid hit")
        cases.append({
            "query_id": qid, "group_id": group_by_query[qid], "official_version": version,
            "answerable": answerable, "is_ood": row.get("is_ood") is True,
            "first_valid_score": max(-1.0, min(1.0, float(first["score"]))) if first else None,
            "first_source_relevant": bool(first and pair(first) in expected),
        })
    return cases


def _measure(cases, threshold):
    n = len(cases)
    answerable = sum(c["answerable"] for c in cases)
    unanswerable = n - answerable
    ood = sum(c["is_ood"] for c in cases)
    n_answered = correct = wrong = correct_abstentions = false_abstentions = 0
    wrong_unanswerable = wrong_ood = 0
    groups = set()
    for case in cases:
        score = case["first_valid_score"]
        emit = threshold is not None and score is not None and score >= threshold
        if emit:
            n_answered += 1
            groups.add(case["group_id"])
            correct += int(case["first_source_relevant"])
            wrong += int(not case["first_source_relevant"])
            wrong_unanswerable += int(not case["answerable"])
            wrong_ood += int(case["is_ood"])
        else:
            correct_abstentions += int(not case["answerable"])
            false_abstentions += int(case["answerable"])
    return {
        "threshold": threshold, "n_annotations": n, "n_answerable": answerable,
        "n_unanswerable": unanswerable, "n_ood": ood, "n_emitted": n_answered,
        "n_answered_groups": len(groups), "n_relevant_source_answers": correct,
        "n_wrong_source_answers": wrong,
        "n_wrong_unanswerable_answers": wrong_unanswerable, "n_wrong_ood_answers": wrong_ood,
        "n_correct_abstentions": correct_abstentions, "n_false_abstentions": false_abstentions,
        "source_precision": ratio(correct, n_answered),
        "wrong_source_rate": ratio(wrong, n_answered),
        "correct_source_coverage": ratio(correct, answerable),
        "answer_rate": ratio(n_answered, n),
        "abstention_rate": ratio(n - n_answered, n),
        "correct_abstention_rate": ratio(correct_abstentions, unanswerable),
        "false_abstention_rate": ratio(false_abstentions, answerable),
        "unanswerable_answer_rate": ratio(wrong_unanswerable, unanswerable),
        "ood_answer_rate": ratio(wrong_ood, ood),
    }


def calibrate_threshold(cases: list[dict], *, max_wrong_source_rate: float = 0.10,
                        min_answer_groups: int = 15, configured_threshold=None,
                        thresholds=None) -> dict:
    """Select threshold maximizing correct-source coverage subject to constraints.

    The risk bound is empirical, not a statistical guarantee or a claim of
    factual accuracy. Distinct paraphrase groups determine minimum support.
    Metric rows pool repeated snapshots as scenario observations, not as
    independent statistical samples. A null recommendation indicates no
    setting passed the predeclared constraints; abstain-all is not selectable.
    """
    if (type(max_wrong_source_rate) not in (int, float)
            or not isfinite(max_wrong_source_rate) or not 0 <= max_wrong_source_rate <= 1
            or type(min_answer_groups) is not int or min_answer_groups < 1):
        raise ValueError("Invalid selection policy")
    if not cases or not any(c["answerable"] for c in cases):
        raise ValueError("Calibration needs answerable validation observations")
    grid = [i / 100 for i in range(-100, 101)] if thresholds is None else list(thresholds)
    if not grid:
        raise ValueError("Threshold candidate grid must not be empty")
    numeric = sorted({_threshold(x) for x in grid})
    if configured_threshold is not None:
        configured_threshold = _threshold(configured_threshold)
    rows = [_measure(cases, t) for t in numeric]
    for row in rows:
        row["eligible"] = (row["wrong_source_rate"] is not None
                           and row["wrong_source_rate"] <= max_wrong_source_rate
                           and row["n_answered_groups"] >= min_answer_groups)
    eligible = [r for r in rows if r["eligible"]]
    best = max(eligible, key=lambda r: (r["n_relevant_source_answers"],
               -r["wrong_source_rate"], r["threshold"])) if eligible else None

    # The configured threshold is diagnostic only, not added to the grid.
    configured = _measure(cases, configured_threshold)
    by_version = {}
    if best is not None:
        for version in sorted({c["official_version"] for c in cases}):
            selected = [c for c in cases if c["official_version"] == version]
            by_version[version] = _measure(selected, best["threshold"])
    return {
        "selection_policy": {
            "max_wrong_source_rate": max_wrong_source_rate,
            "min_answer_groups": min_answer_groups,
            "objective": "maximize relevant-source answers; then minimize wrong-source rate; then prefer higher threshold",
            "scope": "pooled annotation rows; repeated snapshots and paraphrases are correlated",
            "risk_definition": "emitted answers citing a document/version not in expected_documents / emitted answers",
            "factual_accuracy_evaluated": False,
        },
        "configured_threshold_result": configured,
        "abstain_all_baseline": _measure(cases, None),
        "threshold_count": len(rows), "eligible_threshold_count": len(eligible),
        "recommended_threshold": best["threshold"] if best else None,
        "selected": best,
        "selected_by_official_version": by_version,
        "status": "candidate_found" if best else "no_threshold_met_constraints",
        "thresholds": rows,
    }
