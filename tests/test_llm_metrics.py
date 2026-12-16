"""Tests des métriques LLM sans réseau ni modèle."""
import json
import unittest

from src.monitoring.llm_metrics import compute_llm_metrics


def request(attempts, *, mode="offline", fallback=False):
    return {"requested_mode": mode, "provider_attempts": attempts,
            "fallback_used": fallback}


def attempt(status, latency):
    return {"status": status, "latency_ms": latency}


class LLMMetricsTests(unittest.TestCase):
    def test_no_llm_attempts_are_unknown(self):
        result = compute_llm_metrics([request([], mode="deterministic"), request([])])
        for name in ("fallback_rate", "error_rate", "provider_error_rate", "latency_p95_ms"):
            self.assertIsNone(result[name])
        self.assertEqual(result["n_attempted_requests"], 0)
        json.dumps(result, allow_nan=False)

    def test_attempts_and_requests_are_distinct(self):
        result = compute_llm_metrics([
            request([attempt("error", 10), attempt("ok", 20)]),
            request([attempt("error", 40)], fallback=True),
            request([attempt("ok", 50)]),
            request([attempt("error", 100)], mode="deterministic"),
        ])
        self.assertEqual(result["n_attempted_requests"], 3)
        self.assertEqual(result["n_provider_attempts"], 4)
        self.assertEqual(result["error_rate"], 2 / 3)
        self.assertEqual(result["provider_error_rate"], 2 / 4)
        self.assertEqual(result["fallback_rate"], 1 / 3)
        self.assertAlmostEqual(result["latency_p95_ms"], 49)
        self.assertEqual(result["counts"]["fallback_rate"]["denominator"], 3)

    def test_missing_observations_are_not_zero(self):
        result = compute_llm_metrics([request([attempt(None, None)], fallback=None)])
        for name in ("fallback_rate", "error_rate", "provider_error_rate", "latency_p95_ms"):
            self.assertIsNone(result[name])
        self.assertEqual(result["counts"]["error_rate"]["n_unknown"], 1)
        self.assertEqual(result["counts"]["latency_p95_ms"]["n_observations"], 0)

    def test_invalid_values_are_rejected(self):
        for bad in (-1, float("nan"), float("inf"), True):
            with self.subTest(latency=bad), self.assertRaises(ValueError):
                compute_llm_metrics([request([attempt("ok", bad)])])
        with self.assertRaises(ValueError):
            compute_llm_metrics([request([attempt("unknown", 1)])])
        with self.assertRaises(ValueError):
            compute_llm_metrics([request([attempt("ok", 1)], fallback="false")])
        with self.assertRaises(ValueError):
            compute_llm_metrics([request("invalid")])

    def test_single_observation_and_unknown_latency(self):
        result = compute_llm_metrics([
            request([attempt("ok", 12)]),
            request([attempt("error", None)], fallback=True),
        ])
        self.assertEqual(result["latency_p95_ms"], 12)
        self.assertEqual(result["counts"]["latency_p95_ms"]["n_unknown"], 1)
        self.assertEqual(result["fallback_rate"], 0.5)
