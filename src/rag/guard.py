"""Validate raw RAG hits against the official corpus at simulated time.

No model loading, network access, index changes, or ground-truth labels.
"""

from copy import deepcopy
from datetime import datetime, timedelta
from math import isfinite
from numbers import Real


class GuardValidationError(ValueError):
    """Invalid guard configuration or inconsistent official corpus."""


def _utc(value: str, field: str) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise GuardValidationError(f"{field}: expected ISO 8601 UTC timestamp")
    try:
        result = datetime.fromisoformat(
            value[:-1] + "+00:00" if value.endswith("Z") else value
        )
        if result.utcoffset() != timedelta(0):
            raise ValueError("UTC required")
    except ValueError as exc:
        raise GuardValidationError(f"{field}: invalid UTC timestamp") from exc
    return result


def _number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _official_lookup(documents: list[dict]) -> dict:
    """Reject ambiguous/malformed official data rather than silently trust it."""
    lookup = {}
    for doc in documents:
        if (not isinstance(doc, dict)
                or not _nonempty(doc.get("document_id"))
                or type(doc.get("version")) is not int or doc["version"] < 1
                or not _nonempty(doc.get("status"))
                or not _nonempty(doc.get("content"))
                or "valid_to" not in doc):
            raise GuardValidationError("Invalid official document metadata")
        doc_id = doc["document_id"]
        if doc_id in lookup:
            raise GuardValidationError(f"Duplicate official document_id: {doc_id}")
        start = _utc(doc.get("valid_from"), "valid_from")
        end = None if doc["valid_to"] is None else _utc(doc["valid_to"], "valid_to")
        if end is not None and end <= start:
            raise GuardValidationError(f"Invalid validity interval: {doc_id}")
        lookup[doc_id] = (doc, start, end)
    return lookup


def validate_context(hits: list[dict], official_documents: list[dict],
                     threshold: float, as_of: str) -> dict:
    """Return accepted_hits, rejected_hits and a summary reason.

    threshold is a calibrated cosine cutoff. None is supported as the
    project's uncalibrated config state: no hit is accepted. Dates use
    [valid_from, valid_to) at the simulated timestamp. Each rejected hit
    includes a primary 'reason' and all detected 'reasons'. Raw inputs
    and ranks are never mutated. The caller must pass the complete official
    snapshot, not a subset selected by retrieval.
    """
    if threshold is not None and (not _number(threshold) or not -1 <= threshold <= 1):
        raise GuardValidationError("threshold must be in [-1, 1] or None")
    if not isinstance(hits, list) or not isinstance(official_documents, list):
        raise GuardValidationError("hits and official_documents must be lists")
    when = _utc(as_of, "as_of")
    lookup = _official_lookup(official_documents)
    accepted, rejected = [], []

    for hit in hits:
        if not isinstance(hit, dict):
            raise GuardValidationError("Each hit must be a dict")
        reasons = []
        doc_id = hit.get("document_id")
        version = hit.get("version")
        valid_identity = (_nonempty(doc_id) and type(version) is int and version >= 1)
        if not valid_identity:
            reasons.append("invalid_hit_metadata")
        else:
            official = lookup.get(doc_id)
            if official is None:
                reasons.append("document_missing")
            else:
                doc, start, end = official
                if version != doc["version"]:
                    reasons.append("version_mismatch")
                if doc["status"] != "active":
                    reasons.append("document_inactive")
                if when < start:
                    reasons.append("not_yet_valid")
                if end is not None and when >= end:
                    reasons.append("document_expired")
                # Existing chunking preserves source-text slices. Exact
                # membership detects undeclared content changes at same version.
                if version == doc["version"] and _nonempty(hit.get("text")):
                    if hit["text"] not in doc["content"]:
                        reasons.append("content_mismatch")

        if not _nonempty(hit.get("chunk_id")) or not _nonempty(hit.get("text")):
            if "invalid_hit_metadata" not in reasons:
                reasons.append("invalid_hit_metadata")

        score = hit.get("score")
        # Allow tiny floating-point overshoot from normalized FAISS vectors.
        score_valid = _number(score) and -1.00001 <= score <= 1.00001
        if not score_valid:
            reasons.append("invalid_score")
        if threshold is None:
            reasons.append("threshold_not_calibrated")
        elif score_valid and max(-1.0, min(1.0, float(score))) < threshold:
            reasons.append("below_threshold")

        item = deepcopy(hit)
        if score_valid:
            item["score"] = float(score)
        else:
            item["score"] = None  # keep the rejected record JSON-compatible
        if reasons:
            item["reason"] = reasons[0]
            item["reasons"] = reasons
            rejected.append(item)
        else:
            accepted.append(item)

    if threshold is None:
        reason = "threshold_not_calibrated"
    elif not hits:
        reason = "no_hits"
    elif not accepted:
        reason = "no_acceptable_hits"
    else:
        reason = None

    return {"accepted_hits": accepted, "rejected_hits": rejected, "reason": reason}
