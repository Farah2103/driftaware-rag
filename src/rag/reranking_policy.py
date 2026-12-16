"""Explicit, validation-only injection of a frozen Step 18 hybrid policy."""

from copy import deepcopy
from math import isfinite

from src.evaluation.tfidf_baseline import TfidfBaseline
from src.rag.guard import validate_context
from src.rag.reranker import (
    distinct_document_margin, rerank_accepted, select_reranked_source,
)


def _number(value, minimum, maximum):
    return type(value) in (int, float) and isfinite(value) and minimum <= value <= maximum


class ExperimentalRerankingPolicy:
    """Fit lexical scores once on the exact trusted pinned index chunks.

    This is an experimental validation dependency, not a production setting.
    Construct with the verified chunks/manifest returned by load_index and
    a local Step 18 report. No label, annotation or query ID enters selection.
    Scope mismatch abstains rather than using an uncalibrated policy.
    """

    def __init__(self, report, chunks, manifest):
        if (report.get("schema_version") != 1 or report.get("split") != "validation"
                or report.get("status") != "candidate_found"
                or report.get("baseline_calibration_reproduced") is not True
                or report.get("deployment_approved") is not False
                or report["index_manifest"] != manifest):
            raise ValueError("A matching experimental reranking candidate is required")
        chosen = report["selected_policy"]
        if not isinstance(chosen, dict) or chosen not in report["policies"]:
            raise ValueError("Selected policy missing from experiment")
        p, selected = report["policy_search"], chosen["selected"]
        cutoff, alpha, margin = (chosen["recommended_raw_threshold"], chosen["alpha"],
                                 chosen["min_margin"])
        k = report["raw_top_k"]
        maximum, minimum = p["max_wrong_source_rate"], p["min_answer_groups"]
        if (chosen["status"] != "candidate_found" or not isinstance(selected, dict)
                or selected.get("eligible") is not True or selected.get("threshold") != cutoff
                or not _number(cutoff, -1, 1) or not _number(alpha, 0, 1)
                or not _number(margin, 0, 1) or alpha not in p["lexical_weights"]
                or margin not in p["minimum_margins"]
                or not _number(maximum, 0, 1) or type(minimum) is not int or minimum < 1
                or not _number(selected.get("wrong_source_rate"), 0, maximum)
                or type(selected.get("n_answered_groups")) is not int
                or selected["n_answered_groups"] < minimum
                or type(k) is not int or k < 1):
            raise ValueError("Selected hybrid policy is not eligible")
        # Step 19 explicitly validates a synchronized candidate, not drifted
        # or pooled-snapshot policies. A new index requires a new experiment.
        version = manifest["corpus_version"]
        if (report["official_versions"] != [version]
                or report["official_documents_sha256"] != {version: manifest["documents_sha256"]}
                or len(chunks) != manifest["chunk_count"]):
            raise ValueError("Expected a single synchronized official snapshot")
        self._manifest = deepcopy(manifest)
        self._chunks = {c["chunk_id"]: deepcopy(c) for c in chunks}
        if len(self._chunks) != len(chunks):
            raise ValueError("Duplicate chunk identity")
        self._lexical = TfidfBaseline(chunks)
        self._policy_id = chosen["policy_id"]
        self._alpha, self._margin, self._cutoff, self._k = alpha, margin, cutoff, k

    @property
    def policy_id(self):
        return self._policy_id

    def select(self, query, hits, *, index_manifest, official_manifest, official_documents,
               top_k, timestamp):
        """Return selected hit and ordinary abstention reason; never mutate hits."""
        if (index_manifest != self._manifest or top_k != self._k
                or official_manifest["corpus_version"] != self._manifest["corpus_version"]
                or official_manifest["documents_sha256"] != self._manifest["documents_sha256"]):
            return [], "reranking_scope_mismatch"
        if not isinstance(hits, list) or len(hits) > self._k:
            raise ValueError("Invalid raw retrieval count")
        seen = set()
        previous = float("inf")
        for rank, h in enumerate(hits, 1):
            cid = h["chunk_id"]
            chunk = self._chunks.get(cid)
            if (chunk is None or cid in seen or h.get("rank") != rank
                    or any(h.get(k) != v for k, v in chunk.items())
                    or not _number(h.get("score"), -1.00001, 1.00001)
                    or h["score"] > previous):
                raise ValueError("Raw retrieval differs from pinned index")
            seen.add(cid)
            previous = h["score"]
        # The preliminary guard checks identity, date, status and exact text.
        # -1 is only an internal prefilter; selected raw E5 cutoff follows.
        guarded = validate_context(hits, official_documents, -1.0, timestamp)
        if not guarded["accepted_hits"]:
            return [], guarded["reason"]
        lexical = {h["chunk_id"]: h["score"] for h in self._lexical.search(query, len(self._chunks))}
        ranked = rerank_accepted(guarded["accepted_hits"], lexical, alpha=self._alpha)
        selected = select_reranked_source(ranked, raw_threshold=self._cutoff, min_margin=self._margin)
        if not selected:
            margin = distinct_document_margin(ranked)
            if self._margin > 0 and (margin is None or margin < self._margin):
                return [], "reranking_margin_not_met"
            return [], "reranking_raw_threshold_not_met"
        # The final guard independently checks the actual selected source at
        # the frozen cutoff; no fallback to a lower-ranked source is allowed.
        final = validate_context(selected, official_documents, self._cutoff, timestamp)
        return final["accepted_hits"], final["reason"]
