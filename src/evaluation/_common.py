"""Shared pure evaluation helpers. Never pass annotations to the RAG."""

from math import isfinite


def pair(item):
    """Identity of a document version, not a chunk."""
    if (not isinstance(item, dict) or not isinstance(item.get("document_id"), str)
            or not item["document_id"].strip() or type(item.get("version")) is not int
            or item["version"] < 1):
        raise ValueError("Invalid document/version identity")
    return item["document_id"], item["version"]


def items(row, field):
    value = row.get(field)
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def status(row):
    value = row.get("status")
    if value not in ("ok", "error"):
        raise ValueError("Interaction status must be ok or error")
    return value


def successful(rows):
    return [r for r in rows if status(r) == "ok"]


def is_abstention(row):
    mode = row.get("generation_mode")
    if mode not in ("llm", "fallback", "abstention"):
        raise ValueError("Successful interaction must have a valid generation_mode")
    return mode == "abstention"


def join_key(row):
    query_id, version = row.get("query_id"), row.get("official_corpus_version")
    if query_id is None or version is None:
        return None
    if not all(isinstance(v, str) and v.strip() for v in (query_id, version)):
        raise ValueError("Invalid annotation join key")
    return query_id, version


def index_truth(ground_truth):
    """Reject ambiguous labels, even if the duplicate is identical."""
    lookup = {}
    for row in ground_truth:
        key = join_key(row)
        if key is None:
            raise ValueError("Ground truth requires query_id and official_corpus_version")
        if key in lookup:
            raise ValueError(f"Duplicate annotation: {key}")
        answerable = row.get("answerable")
        documents = row.get("expected_documents")
        if answerable is None:
            if documents is not None or row.get("reference_answer") is not None:
                raise ValueError(f"Partial annotation: {key}")
            lookup[key] = None
            continue
        if type(answerable) is not bool or not isinstance(documents, list):
            raise ValueError(f"Invalid annotation: {key}")
        expected = {pair(d) for d in documents}
        if answerable != bool(expected):
            raise ValueError(f"Inconsistent answerability: {key}")
        if not answerable and row.get("reference_answer") is not None:
            raise ValueError(f"Unexpected answer for unanswerable row: {key}")
        lookup[key] = (answerable, expected)
    return lookup


def top_documents(row, k):
    """Sort raw chunks by rank, deduplicate pairs, then take K documents."""
    hits = items(row, "retrieved_documents")
    ranks = set()
    for hit in hits:
        rank = hit.get("rank")
        if type(rank) is not int or rank < 1 or rank in ranks:
            raise ValueError("Raw hit ranks must be unique positive integers")
        ranks.add(rank)
    ordered = dict.fromkeys(pair(hit) for hit in sorted(hits, key=lambda h: h["rank"]))
    return list(ordered)[:k]


def number(value, field):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number or null")
    return float(value)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class Metrics:
    """Flat JSON-ready values with explicit, metric-specific denominators."""

    def __init__(self):
        self.values = {"schema_version": 1}
        self.counts = {}

    def rate(self, key, numerator, denominator):
        self.values[key] = ratio(numerator, denominator)
        self.counts[key] = {"numerator": numerator, "denominator": denominator}

    def mean(self, key, values):
        total = sum(values)
        self.values[key] = ratio(total, len(values))
        self.counts[key] = {"sum": total, "n_observations": len(values)}

    def unknown(self, key):
        self.values[key] = None
        self.counts[key] = {"numerator": None, "denominator": None}

    def finish(self, **metadata):
        return {**self.values, **metadata, "counts": self.counts}
