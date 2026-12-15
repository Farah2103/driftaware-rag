"""Version/date freshness metrics independent of relevance annotations."""

from datetime import datetime, timedelta

from src.evaluation._common import Metrics, items, pair, successful


def _utc(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected an ISO 8601 UTC timestamp")
    when = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if when.utcoffset() != timedelta(0):
        raise ValueError("UTC timestamp required")
    return when


def _snapshot(documents):
    if not isinstance(documents, list):
        raise ValueError("Each official snapshot must contain a list of documents")
    lookup = {}
    for doc in documents:
        identity = pair(doc)
        if identity[0] in lookup:
            raise ValueError("Duplicate document_id in official snapshot")
        if not isinstance(doc.get("status"), str) or "valid_to" not in doc:
            raise ValueError("Missing official document validity metadata")
        start = _utc(doc["valid_from"])
        end = None if doc["valid_to"] is None else _utc(doc["valid_to"])
        if end is not None and end <= start:
            raise ValueError("Invalid official validity interval")
        lookup[identity[0]] = (identity, doc["status"], start, end)
    return lookup


def evaluate_freshness(interactions: list[dict], official_documents=None) -> dict:
    """Measure stale raw hits and emitted citations for successful requests.

    official_documents can be a complete official snapshot (one official
    version in the input), or a dict {corpus_version: complete snapshot}.
    With no snapshot, freshness is unknown rather than zero. Version/deletion
    and temporal validity are checked, not content equivalence or relevance.
    """
    metrics = Metrics()
    names = ("stale_retrieval_rate", "stale_citation_rate", "stale_query_rate")
    if official_documents is None:
        for key in names:
            metrics.unknown(key)
        return metrics.finish(freshness_available=False)

    rows = successful(interactions)
    versions = {r.get("official_corpus_version") for r in rows}
    if None in versions:
        raise ValueError("Freshness requires official_corpus_version")
    if isinstance(official_documents, list):
        if len(versions) > 1:
            raise ValueError("Use a snapshot mapping for multiple official versions")
        lookup_by_version = {v: _snapshot(official_documents) for v in versions}
    elif isinstance(official_documents, dict):
        missing = versions - official_documents.keys()
        if missing:
            raise ValueError(f"Missing official snapshots: {sorted(missing)}")
        lookup_by_version = {v: _snapshot(official_documents[v]) for v in versions}
    else:
        raise ValueError("Expected a complete snapshot list or version mapping")

    n_hits = n_citations = stale_hits = stale_citations = stale_queries = 0
    for row in rows:
        lookup = lookup_by_version[row["official_corpus_version"]]
        when = _utc(row["timestamp"])

        def stale(reference):
            identity = pair(reference)
            found = lookup.get(identity[0])
            if found is None:
                return True
            official, state, start, end = found
            return (official != identity or state != "active"
                    or when < start or (end is not None and when >= end))

        hits = items(row, "retrieved_documents")
        citations = items(row, "citations")
        n_hits += len(hits)
        n_citations += len(citations)
        count = sum(stale(hit) for hit in hits)
        stale_hits += count
        stale_queries += int(count > 0)
        stale_citations += sum(stale(c) for c in citations)

    metrics.rate("stale_retrieval_rate", stale_hits, n_hits)
    metrics.rate("stale_citation_rate", stale_citations, n_citations)
    metrics.rate("stale_query_rate", stale_queries, len(rows))
    return metrics.finish(freshness_available=True)
