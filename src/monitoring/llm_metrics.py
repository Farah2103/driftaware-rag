"""Mesures des tentatives LLM, indépendantes du corpus et du trafic annoté."""

from src.evaluation._common import Metrics, number

_LLM_MODES = {"offline", "local_first", "cloud_first"}


def _p95(values):
    """Percentile empirique avec interpolation linéaire."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _llm_requests(interactions):
    """Retient les requêtes où une génération LLM a été tentée."""
    requests = []
    for row in interactions:
        if row.get("requested_mode") not in _LLM_MODES:
            continue
        attempts = row.get("provider_attempts")
        if attempts is None:
            continue
        if not isinstance(attempts, list) or any(not isinstance(a, dict) for a in attempts):
            raise ValueError("provider_attempts doit être une liste de dictionnaires")
        if attempts:
            requests.append(row)
    return requests


def _fallback_rate(requests):
    """Taux par requête tentée. Une observation manquante rend le taux inconnu."""
    flags = [row.get("fallback_used") for row in requests]
    if any(flag is not None and type(flag) is not bool for flag in flags):
        raise ValueError("fallback_used doit être un booléen ou null")
    unknown = sum(flag is None for flag in flags)
    numerator = None if unknown else sum(flag is True for flag in flags)
    denominator = len(flags)
    value = numerator / denominator if denominator and numerator is not None else None
    return value, {"numerator": numerator, "denominator": denominator, "n_unknown": unknown}


def compute_llm_metrics(interactions: list[dict]) -> dict:
    """Agrège les tentatives réellement enregistrées.

    error_rate est la part des requêtes tentées ayant au moins un échec
    fournisseur. provider_error_rate porte sur les tentatives individuelles.
    La latence LLM est la somme des durées des tentatives par requête.
    """
    requests = _llm_requests(interactions)
    metrics = Metrics()
    fallback, fallback_counts = _fallback_rate(requests)
    metrics.values["fallback_rate"] = fallback
    metrics.counts["fallback_rate"] = fallback_counts

    failed_requests = failed_attempts = known_attempts = total_attempts = 0
    known_requests = 0
    latencies = []
    for row in requests:
        attempts = row["provider_attempts"]
        statuses = [a.get("status") for a in attempts]
        if any(s not in ("ok", "error", None) for s in statuses):
            raise ValueError("Statut de tentative LLM invalide")
        total_attempts += len(attempts)
        known_attempts += sum(s is not None for s in statuses)
        failed_attempts += sum(s == "error" for s in statuses)
        if all(s is not None for s in statuses):
            known_requests += 1
            failed_requests += int("error" in statuses)
        durations = []
        for attempt in attempts:
            value = attempt.get("latency_ms")
            if value is not None:
                value = number(value, "provider latency_ms")
                if value < 0:
                    raise ValueError("Latence fournisseur négative")
            durations.append(value)
        if all(value is not None for value in durations):
            latencies.append(sum(durations))

    metrics.rate("error_rate", failed_requests, known_requests)
    metrics.counts["error_rate"]["n_unknown"] = len(requests) - known_requests
    metrics.rate("provider_error_rate", failed_attempts, known_attempts)
    metrics.counts["provider_error_rate"]["n_unknown"] = total_attempts - known_attempts
    metrics.values["latency_p95_ms"] = _p95(latencies)
    metrics.counts["latency_p95_ms"] = {
        "n_observations": len(latencies), "n_unknown": len(requests) - len(latencies)
    }
    return metrics.finish(
        n_llm_requests=sum(r.get("requested_mode") in _LLM_MODES for r in interactions),
        n_attempted_requests=len(requests), n_provider_attempts=total_attempts,
        n_failed_attempts=failed_attempts,
    )
