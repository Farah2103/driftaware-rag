"""Experimental lexical/dense reranking of guard-approved raw retrieval hits."""

from copy import deepcopy
from math import isfinite

from src.evaluation._common import pair


def _unit(value, field):
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be finite and between 0 and 1")
    return float(value)


def rerank_accepted(accepted_hits: list[dict], lexical_scores: dict, *, alpha: float) -> list[dict]:
    """Reorder only supplied valid hits; never create, append or modify raw hits.

    Each result is a copy with rerank_score/rerank_rank added. Original rank
    and cosine score remain unchanged for logging and guard checks. TF-IDF
    must have been fitted to the pinned index chunks, not questions/labels.
    """
    alpha = _unit(alpha, "alpha")
    ranked = []
    seen = set()
    for hit in accepted_hits:
        pair(hit)
        cid, score, rank = hit.get("chunk_id"), hit.get("score"), hit.get("rank")
        if (not isinstance(cid, str) or not cid or cid in seen
                or type(rank) is not int or rank < 1
                or type(score) not in (int, float) or not isfinite(score)
                or not -1.00001 <= score <= 1.00001):
            raise ValueError("Invalid/duplicate accepted hit")
        seen.add(cid)
        lexical = _unit(lexical_scores.get(cid, 0.0), "lexical score")
        dense = (1.0 + max(-1.0, min(1.0, float(score)))) / 2.0
        fused = (1.0 - alpha) * dense + alpha * lexical
        ranked.append({**deepcopy(hit), "rerank_score": fused, "lexical_score": lexical})
    ranked.sort(key=lambda h: (-h["rerank_score"], h["rank"], h["chunk_id"]))
    for new_rank, hit in enumerate(ranked, 1):
        hit["rerank_rank"] = new_rank
    return ranked


def distinct_document_margin(ranked_hits: list[dict]) -> float | None:
    """Difference between the best and runner-up distinct document/version.

    Multiple chunks of the first document do not count as alternatives.
    A missing alternative is unknown, not evidence of high confidence.
    """
    if not ranked_hits:
        return None
    first = ranked_hits[0]
    first_pair = pair(first)
    other = next((h for h in ranked_hits[1:] if pair(h) != first_pair), None)
    if other is None:
        return None
    return max(0.0, first["rerank_score"] - other["rerank_score"])


def select_reranked_source(ranked_hits: list[dict], *, raw_threshold: float | None,
                           min_margin: float = 0.0) -> list[dict]:
    """Experimental decision: select top fusion candidate, or abstain.

    The raw cosine cutoff is on the chosen source, not the fused score.
    If it fails, do NOT switch to a less preferred source. All ranked hits
    must already pass freshness/content validation. Null cutoff abstains.
    This is deliberately not wired into production RAGPipeline yet.
    """
    margin = _unit(min_margin, "min_margin")
    if raw_threshold is not None and (type(raw_threshold) not in (int, float)
            or not isfinite(raw_threshold) or not -1 <= raw_threshold <= 1):
        raise ValueError("raw_threshold must be finite in [-1, 1] or null")
    if not ranked_hits or raw_threshold is None:
        return []
    top = ranked_hits[0]
    separation = distinct_document_margin(ranked_hits)
    if margin > 0 and (separation is None or separation < margin):
        return []
    if max(-1.0, min(1.0, float(top["score"]))) < raw_threshold:
        return []
    return [deepcopy(top)]
