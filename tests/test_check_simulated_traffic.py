"""Tests du contrôle de trafic, indépendants du RAG et des services de Farah."""
import unittest
from unittest.mock import patch

from scripts.check_simulated_traffic import validate_traffic


def row(week, scenario):
    return dict(query_id="Q1", query="Question", week=week, scenario=scenario,
                timestamp="2026-01-01T00:00:00Z", official_corpus_version="v2",
                answerable=None, expected_documents=None, reference_answer=None)


class CheckTrafficTests(unittest.TestCase):
    def setUp(self):
        self.scenarios = [dict(week=4, code="before"),
                          dict(week=5, code="after", replay_of="before")]
        self.traffic = {"before": [row(4, "before")], "after": [row(5, "after")]}

    def test_replay_and_null_annotations(self):
        summaries = validate_traffic(self.scenarios, self.traffic)
        self.assertEqual(summaries[0], (4, "before", 1, 1, 1))

    def test_changed_replay_fails(self):
        self.traffic["after"][0]["query_id"] = "Q2"
        with self.assertRaisesRegex(ValueError, "rejeu"):
            validate_traffic(self.scenarios, self.traffic)

    def test_partial_annotation_fails(self):
        self.traffic["before"][0]["expected_documents"] = []
        with self.assertRaisesRegex(ValueError, "annotation"):
            validate_traffic(self.scenarios, self.traffic)

    def test_label_in_context_fails(self):
        with patch("scripts.check_simulated_traffic.build_rag_context",
                   return_value={"intent": "secret"}):
            with self.assertRaisesRegex(ValueError, "contexte"):
                validate_traffic(self.scenarios, self.traffic)
