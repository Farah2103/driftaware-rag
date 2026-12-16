import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

from src.tracking.experiment_tracker import ExperimentTracker
from src.tracking.tracing import RAGTracer, TracedRAG, TracedRetriever, TracedRouter


class FakeMLflow:
    def __init__(self):
        self.spans = []

    @contextmanager
    def start_span(self, name):
        span = Mock(trace_id="tr-123")
        self.spans.append((name, span))
        yield span


class TrackingTests(unittest.TestCase):
    def test_trace_without_raw_text_and_one_call(self):
        sdk = FakeMLflow()
        tracer = RAGTracer(SimpleNamespace(trace_enabled=True), mlflow_module=sdk)
        retriever = Mock()
        retriever.search_with_manifest.return_value = ([{"text": "private passage"}], {"index_version": "idx-v3"})
        traced = TracedRetriever(retriever, tracer)
        hits, manifest = traced.search_with_manifest("private question", 5)
        rag = Mock()
        rag.answer.return_value = {"status": "ok", "generation_mode": "fallback", "citations": [],
                                   "index_version": "idx-v3", "latency_ms": 1.}
        result = TracedRAG(rag, tracer).answer("private question")
        self.assertEqual(result["trace_id"], "tr-123")
        self.assertNotIn("private", str([c for _, s in sdk.spans for c in s.set_outputs.call_args_list]))
        retriever.search_with_manifest.assert_called_once()
        rag.answer.assert_called_once()

    def test_tracking_failure_does_not_repeat_request(self):
        sdk = Mock()
        sdk.start_span.side_effect = RuntimeError("unavailable")
        tracer = RAGTracer(SimpleNamespace(trace_enabled=True), mlflow_module=sdk)
        rag = Mock()
        rag.answer.return_value = {"status": "ok", "citations": []}
        self.assertIsNone(TracedRAG(rag, tracer).answer("q")["trace_id"])
        rag.answer.assert_called_once()

    def test_disabled_and_application_error_propagation(self):
        sdk = FakeMLflow()
        tracer = RAGTracer(SimpleNamespace(trace_enabled=False), mlflow_module=sdk)
        rag = Mock()
        rag.answer.side_effect = ValueError("failure")
        with self.assertRaises(ValueError):
            TracedRAG(rag, tracer).answer("q")
        self.assertEqual(sdk.spans, [])

    def test_run_logs_finite_metrics_and_no_secret_keys(self):
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="1", lifecycle_stage="active")
        client.create_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="r1"))
        tracker = ExperimentTracker(SimpleNamespace(), client=client)
        result = tracker.log_run("rag-retrieval", "test", params={"seed": 42, "api_key": "secret"},
                                 metrics={"recall": .9, "unknown": None, "invalid": float("nan")},
                                 artifacts=[], tags={"phase": "before"})
        self.assertEqual(result, "r1")
        client.log_param.assert_called_once_with("r1", "seed", "42")
        self.assertEqual(client.log_metric.call_count, 1)
        client.set_terminated.assert_called_once_with("r1", status="FINISHED")

    def test_failed_run_returns_none(self):
        client = Mock()
        client.get_experiment_by_name.side_effect = RuntimeError("offline")
        tracker = ExperimentTracker(SimpleNamespace(), client=client)
        self.assertIsNone(tracker.log_run("e", "r", params={}, metrics={}, artifacts=[]))
