"""Read-only corpus drift diagnostics, independent of FastAPI and NLP."""

import hashlib
import math
import unicodedata
from collections import defaultdict
from statistics import mean

from src.evaluation._common import Metrics, items, number, pair, successful
from src.monitoring._freshness import evaluate_freshness


def normalized_content_sha256(content: str) -> str:
    """NFC + whitespace normalization; retain case, punctuation and numbers."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Full nonempty document content required")
    normalized = " ".join(unicodedata.normalize("NFC", content).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _documents(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a full document snapshot list")
    result = {}
    versions = set()
    for doc in rows:
        identity = pair(doc)
        did, _ = identity
        if did in result:
            raise ValueError(f"Duplicate document_id in snapshot: {did}")
        if doc.get("status") != "active":
            raise ValueError("Compare complete active snapshots, not historical records")
        corpus_version = doc.get("corpus_version")
        if corpus_version is not None:
            if not isinstance(corpus_version, str) or not corpus_version.strip():
                raise ValueError("Invalid corpus_version")
            versions.add(corpus_version)
        result[did] = (doc, normalized_content_sha256(doc.get("content")))
    if len(versions) > 1:
        raise ValueError("Mixed corpus versions in document snapshot")
    return result, next(iter(versions), None)


def _one_version(snapshot_version, rows, field):
    versions = {r[field] for r in rows if r.get(field) is not None}
    if snapshot_version is not None:
        versions.add(snapshot_version)
    if len(versions) > 1:
        raise ValueError(f"Mixed or inconsistent {field}; aggregate one snapshot per report")
    return next(iter(versions), None)


def _score_rows(interactions):
    rows = []
    for row in successful(interactions):
        if items(row, "retrieved_documents") and row.get("retrieval_score") is not None:
            score = number(row["retrieval_score"], "retrieval_score")
            if not -1.00001 <= score <= 1.00001:
                raise ValueError("Retrieval score outside cosine range")
            rows.append((row, score))
    return rows


def _distance(a, b):
    """Exact empirical 1-D Wasserstein and two-sided KS statistic."""
    a, b = sorted(a), sorted(b)
    points = sorted(set(a) | set(b))
    i = j = 0
    distance = ks = 0.0
    for pos, point in enumerate(points):
        while i < len(a) and a[i] <= point:
            i += 1
        while j < len(b) and b[j] <= point:
            j += 1
        delta = abs(i / len(a) - j / len(b))
        ks = max(ks, delta)
        if pos + 1 < len(points):
            distance += delta * (points[pos + 1] - point)
    return distance, ks


def _score_shift(reference, current):
    a, b = [s for _, s in reference], [s for _, s in current]
    result = {
        "retrieval_score_wasserstein": None,
        "retrieval_score_ks_statistic": None,
        "retrieval_score_ks_pvalue": None,
    }
    if not a or not b:
        return result, "insufficient_scores"
    w, ks = _distance(a, b)
    result.update(retrieval_score_wasserstein=w, retrieval_score_ks_statistic=ks)
    try:
        from scipy.stats import ks_2samp
    except ImportError:
        return result, "scipy_unavailable"
    # Two-sample p-value assumes independent samples, often false in a RAG
    # campaign with repeated questions. Report it descriptively, not as an alert.
    p = float(ks_2samp(a, b, alternative="two-sided", method="asymp").pvalue)
    if math.isfinite(p):
        result["retrieval_score_ks_pvalue"] = p
        return result, "scipy_asymptotic_descriptive"
    return result, "pvalue_unavailable"


def _fixed_query_scores(rows):
    groups = defaultdict(list)
    for row, score in rows:
        qid = row.get("query_id")
        text = row.get("query")
        # Require both identity and identical original text, not intent label.
        if isinstance(qid, str) and qid and isinstance(text, str) and text:
            groups[qid, text].append(score)
    return {key: mean(values) for key, values in groups.items()}


def _semantic_details(changes, official, indexed, embedder):
    if embedder is None or not changes:
        return [], None
    texts = []
    for change in changes:
        did = change["document_id"]
        texts.extend([indexed[did][0]["content"], official[did][0]["content"]])
    vectors = list(embedder.encode_passages(texts))
    if len(vectors) != len(texts):
        raise ValueError("Unexpected number of semantic embeddings")
    distances = []
    for i, change in enumerate(changes):
        left = [float(x) for x in vectors[2 * i]]
        right = [float(x) for x in vectors[2 * i + 1]]
        if not left or len(left) != len(right) or not all(math.isfinite(x) for x in left + right):
            raise ValueError("Invalid semantic embeddings")
        denom = math.sqrt(sum(x*x for x in left)) * math.sqrt(sum(x*x for x in right))
        if not denom or not math.isfinite(denom):
            raise ValueError("Zero or invalid semantic vector norm")
        cosine = sum(x*y for x, y in zip(left, right)) / denom
        if not math.isfinite(cosine):
            raise ValueError("Invalid semantic cosine")
        distances.append({"document_id": change["document_id"],
                          "cosine_distance": 1.0 - max(-1.0, min(1.0, cosine))})
    return distances, mean(d["cosine_distance"] for d in distances)


def compute_corpus_drift(interactions: list[dict], official_documents: list[dict], *,
                         indexed_documents: list[dict] | None = None,
                         reference_interactions: list[dict] | None = None,
                         embedder=None) -> dict:
    """Compare complete official and deployed snapshots and observed raw hits.

    Missing/obsolete counts are PAIR differences; a changed version appears
    in both. Added/removed IDs and modified common IDs are separate. Pair
    coverage follows the contract; verified_document_coverage also requires
    normalized content hash equality. The latter is not factual validation.

    Supply one official/indexed snapshot per call. Corpus version names come
    from interaction metadata and/or optional corpus_version on documents.
    Unknown metadata and missing denominators stay null. No index mutations.
    """
    official, official_version = _documents(official_documents)
    official_version = _one_version(official_version, interactions, "official_corpus_version")
    indexed, indexed_version = (None, None) if indexed_documents is None else _documents(indexed_documents)
    indexed_version = _one_version(indexed_version, interactions, "indexed_corpus_version")
    mismatch = (official_version != indexed_version
                if official_version is not None and indexed_version is not None else None)
    freshness = evaluate_freshness(interactions, official_documents)
    metrics = Metrics()
    for name in ("stale_retrieval_rate", "stale_citation_rate", "stale_query_rate"):
        metrics.values[name] = freshness[name]
        metrics.counts[name] = freshness["counts"][name]
    metrics.values["version_mismatch"] = mismatch
    metrics.counts["version_mismatch"] = {"n_observations": int(mismatch is not None)}
    details = {
        "missing_document_versions": None, "obsolete_document_versions": None,
        "added_document_ids": None, "removed_document_ids": None,
        "modified_documents": None, "same_version_content_mismatches": None,
        "semantic_changes": [],
    }
    if indexed is None:
        for name in ("missing_document_count", "obsolete_document_count", "modified_document_count",
                     "added_document_count", "removed_document_count", "same_version_content_mismatch_count",
                     "document_coverage", "verified_document_coverage", "document_semantic_change"):
            metrics.unknown(name)
        metrics.values["document_pair_mismatch"] = None
    else:
        o = {pair(doc) for doc, _ in official.values()}
        i = {pair(doc) for doc, _ in indexed.values()}
        common = official.keys() & indexed.keys()
        missing, obsolete = sorted(o - i), sorted(i - o)
        added, removed = sorted(official.keys() - indexed.keys()), sorted(indexed.keys() - official.keys())
        changes, inconsistent = [], []
        verified = 0
        for did in sorted(common):
            new, new_hash = official[did]
            old, old_hash = indexed[did]
            version_changed = new["version"] != old["version"]
            content_changed = new_hash != old_hash
            if not version_changed and not content_changed:
                verified += 1
                continue
            entry = {"document_id": did, "indexed_version": old["version"],
                     "official_version": new["version"], "version_changed": version_changed,
                     "content_changed": content_changed, "indexed_content_sha256": old_hash,
                     "official_content_sha256": new_hash}
            changes.append(entry)
            if content_changed and not version_changed:
                inconsistent.append(did)
        details.update(
            missing_document_versions=[{"document_id": d, "version": v} for d, v in missing],
            obsolete_document_versions=[{"document_id": d, "version": v} for d, v in obsolete],
            added_document_ids=added, removed_document_ids=removed, modified_documents=changes,
            same_version_content_mismatches=inconsistent)
        for name, observed, total in (
            ("missing_document_count", len(missing), len(o)),
            ("obsolete_document_count", len(obsolete), len(i)),
            ("modified_document_count", len(changes), len(common)),
            ("added_document_count", len(added), len(o)),
            ("removed_document_count", len(removed), len(i)),
            ("same_version_content_mismatch_count", len(inconsistent), len(common)),
        ):
            metrics.values[name] = observed
            metrics.counts[name] = {"numerator": observed, "denominator": total}
        metrics.rate("document_coverage", len(o & i), len(o))
        metrics.rate("verified_document_coverage", verified, len(o))
        metrics.values["document_pair_mismatch"] = bool(missing or obsolete)
        semantic, value = _semantic_details(changes, official, indexed, embedder)
        details["semantic_changes"] = semantic
        metrics.values["document_semantic_change"] = value
        metrics.counts["document_semantic_change"] = {"n_observations": len(semantic)}

    metrics.counts["document_pair_mismatch"] = {"n_observations": int(indexed is not None)}
    current = _score_rows(interactions)
    reference = [] if reference_interactions is None else _score_rows(reference_interactions)
    shift, pvalue_method = _score_shift(reference, current)
    for key, value in shift.items():
        metrics.values[key] = value
        metrics.counts[key] = {"n_reference": len(reference), "n_current": len(current)}
    a, b = _fixed_query_scores(reference), _fixed_query_scores(current)
    overlap = sorted(a.keys() & b.keys())
    differences = [b[k] - a[k] for k in overlap]
    metrics.mean("fixed_query_mean_score_delta", differences)
    metrics.mean("fixed_query_mean_absolute_score_delta", [abs(x) for x in differences])
    if overlap:
        w, ks = _distance([a[k] for k in overlap], [b[k] for k in overlap])
    else:
        w = ks = None
    for key, value in (("fixed_query_score_wasserstein", w), ("fixed_query_score_ks_statistic", ks)):
        metrics.values[key] = value
        metrics.counts[key] = {"n_paired_queries": len(overlap)}
    return metrics.finish(
        official_corpus_version=official_version, indexed_corpus_version=indexed_version,
        n_official_documents=len(official), n_indexed_documents=None if indexed is None else len(indexed),
        n_queries=len(interactions), n_successful=len(successful(interactions)),
        indexed_snapshot_available=indexed is not None,
        score_ks_pvalue_method=pvalue_method,
        score_shift_warning="Repeated queries/snapshots are correlated; KS p-value is descriptive only.",
        content_hash_normalization="Unicode NFC, collapse whitespace, preserve case/punctuation/numbers",
        details=details)
