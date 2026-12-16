"""Plan and execute gated remediation through injected callbacks."""

import re
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

REQUIRED_GATES = (
    "snapshot_integrity", "technical_success", "recall", "regression",
    "stale_retrieval", "stale_citations", "source_quality", "unanswerable",
    "latency", "threshold_calibrated", "quality_policy_approved",
)


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"v[1-9][0-9]*", value):
        raise ValueError("Invalid corpus version")
    return value


def _index_id(value):
    return isinstance(value, str) and bool(re.fullmatch(r"idx-[A-Za-z0-9_-]+", value))


def plan_remediation(alerts: list[dict], *, official_version: str, deployed_version: str) -> dict:
    """Select an action; never create documents or modify the active index."""
    official, deployed = _version(official_version), _version(deployed_version)
    active = []
    for alert in alerts:
        if alert.get("status", "open") not in ("open", "acknowledged", "resolved"):
            raise ValueError("Invalid alert status")
        if alert.get("status", "open") != "resolved":
            if not isinstance(alert.get("code"), str):
                raise ValueError("Invalid alert code")
            active.append(alert)
    codes = sorted({a["code"] for a in active})
    campaigns = {a["campaign_id"] for a in active if a.get("campaign_id") is not None}
    weeks = {a["week"] for a in active if a.get("week") is not None}
    if len(campaigns) > 1 or len(weeks) > 1:
        raise ValueError("Do not mix campaign/week alerts in a remediation plan")
    if official != deployed or "CORPUS_STALE" in codes:
        action, reason = "reindex", "official_index_version_mismatch_or_stale_alert"
    elif "KNOWLEDGE_GAP" in codes:
        action, reason = "review_corpus", "knowledge_gap_requires_official_document_review"
    elif "RETRIEVAL_DEGRADED" in codes:
        action, reason = "review_retrieval", "retrieval_quality_requires_diagnosis"
    elif "LLM_OUTAGE" in codes:
        action, reason = "fallback", "provider_outage_use_router_fallback"
    else:
        action, reason = "monitor", "no_corpus_reindex_trigger"
    return {"schema_version": 1, "action": action, "should_reindex": action == "reindex",
            "reason": reason, "alert_codes": codes,
            "official_corpus_version": official, "deployed_corpus_version": deployed,
            "old_index_version": None, "campaign_id": next(iter(campaigns), None),
            "week": next(iter(weeks), None)}


def apply_remediation(plan: dict, *, build_candidate, evaluate_candidate, activate_candidate) -> dict:
    """Build -> evaluate -> activate only if every required gate is explicitly true.

    Callback contracts:
    build_candidate(official_corpus_version) -> trusted immutable manifest;
    evaluate_candidate(manifest) -> dict with bound candidate ID, official
        version, before/after reports, and gates {name: {"passed": bool, ...}};
    activate_candidate(index_version) -> None, atomic publication or exception.
    The caller owns the common management lock and verifies the old pointer
    and official version in the activation callback. Never writes CURRENT.
    """
    official = _version(plan.get("official_corpus_version"))
    deployed = _version(plan.get("deployed_corpus_version"))
    old = plan.get("old_index_version")
    if old is not None and not _index_id(old):
        raise ValueError("Invalid planned old index version")
    if plan.get("action") not in ("reindex", "review_corpus", "review_retrieval", "fallback", "monitor"):
        raise ValueError("Invalid remediation action")
    if plan.get("should_reindex") is not (plan["action"] == "reindex"):
        raise ValueError("Inconsistent remediation plan")
    start = perf_counter()
    result = {
        "schema_version": 1, "remediation_id": f"REM-{uuid4().hex}",
        "campaign_id": plan.get("campaign_id"), "week": plan.get("week"),
        "old_index_version": old, "candidate_index_version": None,
        "official_corpus_version": official, "deployed_corpus_version_before": deployed,
        "status": "rejected", "before": None, "after": None, "gates": {},
        "reason": None, "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "build_duration_ms": None, "evaluation_duration_ms": None,
    }
    try:
        if not plan["should_reindex"]:
            result["reason"] = "no_reindex_requested"
            return result
        stage = "build_candidate"
        t = perf_counter()
        candidate = build_candidate(official)
        result["build_duration_ms"] = (perf_counter() - t) * 1000
        if not isinstance(candidate, dict):
            raise ValueError("Candidate manifest required")
        cid = candidate.get("index_version")
        if not _index_id(cid) or candidate.get("corpus_version") != official or cid == old:
            raise ValueError("Candidate must be a new index of the official snapshot")
        result["candidate_index_version"] = cid
        for field in ("documents_sha256", "chunks_sha256", "index_sha256"):
            if not isinstance(candidate.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", candidate[field]):
                raise ValueError("Missing or invalid candidate hash")
        stage = "evaluate_candidate"
        t = perf_counter()
        evaluation = evaluate_candidate(candidate)
        result["evaluation_duration_ms"] = (perf_counter() - t) * 1000
        if (not isinstance(evaluation, dict) or evaluation.get("candidate_index_version") != cid
                or evaluation.get("official_corpus_version") != official
                or (old is not None and evaluation.get("old_index_version") != old)
                or not isinstance(evaluation.get("before"), dict)
                or not isinstance(evaluation.get("after"), dict)
                or not isinstance(evaluation.get("gates"), dict)):
            raise ValueError("Evaluation must be bound to this candidate and plan")
        result.update(before=evaluation["before"], after=evaluation["after"], gates=evaluation["gates"])
        gates = evaluation["gates"]
        blocked = [name for name in REQUIRED_GATES
                   if not isinstance(gates.get(name), dict) or gates[name].get("passed") is not True]
        # Extra gates are also blocking unless explicitly true.
        blocked.extend(name for name, gate in gates.items()
                       if name not in REQUIRED_GATES and
                       (not isinstance(gate, dict) or gate.get("passed") is not True))
        if blocked:
            result["reason"] = "quality_gates_not_met"
            result["blocked_gates"] = sorted(blocked)
            return result
        stage = "activate_candidate"
        activate_candidate(cid)
        result.update(status="applied", reason="all_gates_passed")
        return result
    except Exception as exc:
        # Do not leak local paths or provider credentials in persisted records.
        result.update(status="failed", reason=f"{stage}_failed", error_type=type(exc).__name__)
        return result
    finally:
        result["duration_ms"] = (perf_counter() - start) * 1000
